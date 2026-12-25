"""Five strictly nested cross-asset market-making and cross-hedging policies.

Hierarchy (strictly nested capabilities):
1. ``naive-follower`` : Blind to leader; fixed symmetric spread around follower mid.
2. ``as-follower``    : Blind to leader; Avellaneda-Stoikov inventory skew + vol spread.
3. ``leader-fv``      : Strictly causal online Kalman lead-lag fair value + AS skew.
4. ``leader-xhedge``  : ``leader-fv`` + dynamic leader beta cross-hedge (paying leader fees).
5. ``full-xdesk``     : ``leader-xhedge`` + preemptive cancel-race latency shield,
                        basis-shock FV damping, correlation-gated Whalley-Wilmott
                        no-trade hedge band, and hard inventory cap.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from xasset_mm.kalman import KalmanSnapshot, OnlineCrossAssetKalman
from xasset_mm.types import Observation, PolicyConfig, Quote

POLICY_NAMES: tuple[str, ...] = (
    "naive-follower",
    "as-follower",
    "leader-fv",
    "leader-xhedge",
    "full-xdesk",
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class BasePolicy(ABC):
    """Abstract base class for strictly causal quoting & cross-hedging policies."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config
        self.kalman = OnlineCrossAssetKalman(
            beta_init=config.beta_init,
            q_alpha_per_s=config.q_alpha_per_s,
            q_beta_per_s=config.q_beta_per_s,
            obs_noise_var=config.obs_noise_var,
            p_alpha_init=config.p_alpha_init,
            p_beta_init=config.p_beta_init,
        )

    @abstractmethod
    def step(self, obs: Observation) -> Quote:
        """Compute strictly causal follower quotes and target leader hedge position."""

    def _clamp_half_spread_bps(self, half_spread_bps: float) -> float:
        return max(
            self.config.min_half_spread_bps,
            min(self.config.max_half_spread_bps, half_spread_bps),
        )

    def _as_vol_spread_bps(self, sigma_f_hat: float) -> float:
        """Base half-spread scaled by causal follower volatility around calibrated baseline."""
        baseline_sigma = 0.00024
        vol_ratio = max(0.5, min(3.0, sigma_f_hat / baseline_sigma))
        return self.config.base_half_spread_bps * (0.65 + 0.35 * vol_ratio)

    def _multi_asset_skew_bps(
        self,
        obs: Observation,
        snap: KalmanSnapshot,
        *,
        use_multi_asset_grad: bool,
    ) -> float:
        """Inventory skew in bps derived from exact marginal portfolio variance gradient.

        Portfolio instantaneous variance per second is
            V(x_F, x_L) = (beta * x_F + x_L)^2 * sigma_L^2 + x_F^2 * sigma_b^2
        where x_F = q_F * F and x_L = q_L * L.
        When x_L = 0 (unhedged), 0.5 * dV/dx_F = x_F * sigma_F^2 (standard AS).
        """
        lot_usd = obs.follower_lot_qty * obs.follower_mid
        x_f = obs.q_follower * obs.follower_mid
        if use_multi_asset_grad:
            x_l = obs.q_leader * obs.leader_mid
            net_beta_exp = snap.beta_hat * x_f + x_l
            marg_var_per_s = (
                snap.beta_hat * net_beta_exp * (snap.sigma_leader_hat**2)
                + x_f * (snap.sigma_basis_hat**2)
            )
        else:
            marg_var_per_s = x_f * (snap.sigma_follower_hat**2)

        # Convert marginal dollar variance gradient to bps skew via risk aversion gamma_inv
        skew_bps = (
            1.0e4
            * self.config.gamma_inv
            * self.config.inv_horizon_s
            * (marg_var_per_s / max(lot_usd, 1.0))
        )
        return max(-20.0, min(20.0, skew_bps))


class NaiveFollowerPolicy(BasePolicy):
    """Policy 1: Blind to leader, fixed symmetric half-spread, no inventory skew or hedge."""

    def step(self, obs: Observation) -> Quote:
        # Maintain passive Kalman stats for diagnostics only (never used in quoting)
        snap = self.kalman.update(obs.leader_mid, obs.follower_mid, obs.dt)
        half_bps = self._clamp_half_spread_bps(self.config.base_half_spread_bps)
        half_px = obs.follower_mid * half_bps * 1.0e-4
        return Quote(
            bid=obs.follower_mid - half_px,
            ask=obs.follower_mid + half_px,
            fair_value=obs.follower_mid,
            target_leader_qty=0.0,
            reacts_to_leader=False,
            beta_hat=snap.beta_hat,
            rho_hat=snap.rho_hat,
            basis_hat=snap.basis_residual_log,
        )


class ASFollowerPolicy(BasePolicy):
    """Policy 2: Blind to leader, single-asset Avellaneda-Stoikov skew & vol spread."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__(config)
        self._prev_log_f: float | None = None
        self._var_f_ewma = 0.00024**2

    def step(self, obs: Observation) -> Quote:
        snap = self.kalman.update(obs.leader_mid, obs.follower_mid, obs.dt)
        log_f = math.log(max(obs.follower_mid, 1e-12))
        if self._prev_log_f is not None:
            dt_eff = max(obs.dt, 1e-4)
            dy = log_f - self._prev_log_f
            w = 1.0 - math.exp(-math.log(2.0) * dt_eff / 30.0)
            self._var_f_ewma = (1.0 - w) * self._var_f_ewma + w * (dy * dy / dt_eff)
        self._prev_log_f = log_f

        sigma_f = math.sqrt(max(self._var_f_ewma, 1e-14))
        half_bps = self._clamp_half_spread_bps(self._as_vol_spread_bps(sigma_f))

        lot_usd = obs.follower_lot_qty * obs.follower_mid
        x_f = obs.q_follower * obs.follower_mid
        skew_bps = max(
            -20.0,
            min(
                20.0,
                1.0e4
                * self.config.gamma_inv
                * self.config.inv_horizon_s
                * (x_f * (sigma_f**2) / max(lot_usd, 1.0)),
            ),
        )
        res_px = obs.follower_mid * (1.0 - skew_bps * 1.0e-4)
        half_px = obs.follower_mid * half_bps * 1.0e-4
        return Quote(
            bid=res_px - half_px,
            ask=res_px + half_px,
            fair_value=obs.follower_mid,
            target_leader_qty=0.0,
            reacts_to_leader=False,
            beta_hat=snap.beta_hat,
            rho_hat=snap.rho_hat,
            basis_hat=snap.basis_residual_log,
        )


class LeaderFVPolicy(BasePolicy):
    """Policy 3: Causal Kalman lead-lag fair value + AS inventory skew, no cross-hedge."""

    def step(self, obs: Observation) -> Quote:
        snap = self.kalman.update(obs.leader_mid, obs.follower_mid, obs.dt)
        half_bps = self._clamp_half_spread_bps(self._as_vol_spread_bps(snap.sigma_follower_hat))
        skew_bps = self._multi_asset_skew_bps(obs, snap, use_multi_asset_grad=False)

        fv = snap.fair_value
        res_px = fv * (1.0 - skew_bps * 1.0e-4)
        half_px = obs.follower_mid * half_bps * 1.0e-4
        return Quote(
            bid=res_px - half_px,
            ask=res_px + half_px,
            fair_value=fv,
            target_leader_qty=0.0,
            reacts_to_leader=True,
            beta_hat=snap.beta_hat,
            rho_hat=snap.rho_hat,
            basis_hat=snap.basis_residual_log,
        )


class LeaderXHedgePolicy(BasePolicy):
    """Policy 4: Causal Kalman FV + dynamic full-beta leader cross-hedge."""

    def step(self, obs: Observation) -> Quote:
        snap = self.kalman.update(obs.leader_mid, obs.follower_mid, obs.dt)
        half_bps = self._clamp_half_spread_bps(self._as_vol_spread_bps(snap.sigma_follower_hat))

        # Target full beta-neutral leader hedge position: q_L* = -beta_hat * (q_F * F / L)
        ideal_leader_qty = -snap.beta_hat * (
            obs.q_follower * obs.follower_mid / max(obs.leader_mid, 1e-12)
        )
        delta_usd = abs(ideal_leader_qty - obs.q_leader) * obs.leader_mid
        target_leader_qty = (
            ideal_leader_qty if delta_usd >= self.config.min_hedge_trade_usd else obs.q_leader
        )

        # Multi-asset AS skew evaluated at post-hedge target exposure
        obs_hedged = Observation(
            step=obs.step,
            time_s=obs.time_s,
            dt=obs.dt,
            leader_mid=obs.leader_mid,
            follower_mid=obs.follower_mid,
            q_follower=obs.q_follower,
            q_leader=target_leader_qty,
            follower_lot_qty=obs.follower_lot_qty,
            leader_fee_bps=obs.leader_fee_bps,
            latency_gap_ms=obs.latency_gap_ms,
            latency_jitter_ms=obs.latency_jitter_ms,
        )
        skew_bps = self._multi_asset_skew_bps(obs_hedged, snap, use_multi_asset_grad=True)

        fv = snap.fair_value
        res_px = fv * (1.0 - skew_bps * 1.0e-4)
        half_px = obs.follower_mid * half_bps * 1.0e-4
        return Quote(
            bid=res_px - half_px,
            ask=res_px + half_px,
            fair_value=fv,
            target_leader_qty=target_leader_qty,
            reacts_to_leader=True,
            beta_hat=snap.beta_hat,
            rho_hat=snap.rho_hat,
            basis_hat=snap.basis_residual_log,
        )


class FullXDeskPolicy(BasePolicy):
    """Policy 5: Full cross-asset desk with latency shield, basis-shock damping,
    correlation-gated Whalley-Wilmott no-trade hedge band, and hard inventory cap."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__(config)
        self._jump_cooldown_bps = 0.0
        self._basis_alert = 0.0

    def step(self, obs: Observation) -> Quote:
        snap = self.kalman.update(obs.leader_mid, obs.follower_mid, obs.dt)
        dt_eff = max(obs.dt, 1e-4)

        # 1. Decay & update causal jump-hazard and basis-shock alerts
        decay_jump = math.exp(-dt_eff / 1.2)
        decay_basis = math.exp(-dt_eff / 4.0)
        jump_impulse = self.config.jump_shield_bps_per_z * max(snap.leader_jump_z - 1.8, 0.0)
        self._jump_cooldown_bps = max(self._jump_cooldown_bps * decay_jump, jump_impulse)

        basis_impulse = (
            max(snap.basis_shock_z - self.config.basis_shock_z_thresh, 0.0)
            if snap.leader_jump_z < 1.8
            else 0.0
        )
        self._basis_alert = max(self._basis_alert * decay_basis, basis_impulse)

        # 2. Basis-aware & correlation-weighted fair value
        rho_pos = max(snap.rho_hat, 0.0)
        rho_sq = rho_pos * rho_pos
        # Trust leader-implied FV in proportion to causal R^2 = rho^2, damped during basis shocks
        basis_damp = 1.0 / (1.0 + 1.5 * self._basis_alert)
        fv_weight = max(0.0, min(1.0, (rho_sq / max(rho_sq + 0.08, 1e-6)) * basis_damp))
        fv = obs.follower_mid + fv_weight * (snap.fair_value - obs.follower_mid)

        # 3. Cancel-race preemptive latency shield
        # Resting quotes face sniper win probability p_snipe = Phi(delta / sigma_jit).
        # Preemptively widen resting quotes smoothly with p_snipe and causal leader vol so
        # resting prices stay outside the sniper's strike zone even when cancels lose the race.
        jitter_ms = max(obs.latency_jitter_ms, 1e-6)
        p_snipe = _norm_cdf(obs.latency_gap_ms / jitter_ms)
        lat_sec = max(obs.latency_gap_ms, 0.0) / 1000.0
        fast_leader_drift_bps = 1.0e4 * snap.beta_hat * snap.sigma_leader_fast_hat * math.sqrt(
            lat_sec + 0.015
        )
        race_exposure_bps = (
            self.config.latency_shield_mult
            * p_snipe
            * (
                fast_leader_drift_bps
                + 2.2 * max(snap.beta_hat, 0.2) * (1.0 + 10.0 * lat_sec) ** 0.5
            )
            * (0.35 + 0.65 * rho_sq)
        )
        basis_widen_bps = 1.6 * self._basis_alert

        half_bps = self._clamp_half_spread_bps(
            self._as_vol_spread_bps(snap.sigma_follower_hat)
            + race_exposure_bps
            + self._jump_cooldown_bps
            + basis_widen_bps
        )

        # 4. Correlation-gated Whalley-Wilmott (1997) no-trade cross-hedge band
        # Optimal hedge ratio shrinks toward zero when R^2 = rho^2 is low, during
        # basis decoupling shocks, or when leader tx fees dominate variance savings.
        fee_frac = max(obs.leader_fee_bps, 0.0) * 1.0e-4
        lot_usd = obs.follower_lot_qty * obs.follower_mid

        if rho_sq < self.config.min_rho_sq_for_hedge or self._basis_alert > 1.2:
            # Cross-hedging adds noise or pays fees for unhedgeable basis risk -> target flat
            hedge_eff = 0.0
        else:
            # Smooth shrinkage from min_rho_sq_for_hedge -> 1.0
            rho_gate = min(
                1.0,
                (rho_sq - self.config.min_rho_sq_for_hedge)
                / max(0.75 - self.config.min_rho_sq_for_hedge, 0.1),
            )
            # Reduce hedge aggressiveness as leader fee rises relative to 1-horizon leader vol
            vol_horizon = snap.sigma_leader_hat * math.sqrt(self.config.inv_horizon_s)
            fee_ratio = fee_frac / max(vol_horizon, 1e-6)
            fee_gate = 1.0 / (1.0 + 0.35 * (fee_ratio**2))
            hedge_eff = rho_gate * fee_gate

        ideal_leader_qty = (
            -hedge_eff
            * snap.beta_hat
            * (obs.q_follower * obs.follower_mid / max(obs.leader_mid, 1e-12))
        )

        # Whalley-Wilmott cubic-root no-trade band half-width in leader USD exposure:
        # band_usd = scale * (3 * c_L * D_flow / (2 * gamma * sigma_L^2 * tau))^(1/3)
        # Calibrated to lot notional so band ~ 1.5 lots at 2 bps fee and scales as c_L^(1/3).
        if fee_frac <= 0.0:
            band_usd = self.config.min_hedge_trade_usd
        else:
            var_scale = max(
                self.config.gamma_inv * (snap.sigma_leader_hat**2) * self.config.inv_horizon_s,
                1e-10,
            )
            # Dimensional cubic-root band normalized to lot notional
            ww_raw = (
                (1.5 * fee_frac * (lot_usd**3) / max(var_scale * 3500.0, 1e-8)) ** (1.0 / 3.0)
            )
            # Widen band further when basis noise is high relative to systematic vol
            basis_ratio = snap.sigma_basis_hat / max(snap.sigma_follower_hat, 1e-8)
            band_usd = max(
                self.config.min_hedge_trade_usd,
                self.config.ww_band_scale * ww_raw * (1.0 + 0.5 * basis_ratio),
            )

        band_qty = band_usd / max(obs.leader_mid, 1e-12)
        diff_qty = obs.q_leader - ideal_leader_qty
        if diff_qty > band_qty:
            # Trade only to upper edge of Whalley-Wilmott band
            target_leader_qty = ideal_leader_qty + band_qty
        elif diff_qty < -band_qty:
            # Trade only to lower edge of Whalley-Wilmott band
            target_leader_qty = ideal_leader_qty - band_qty
        else:
            target_leader_qty = obs.q_leader

        # 5. Multi-asset AS skew evaluated at post-hedge target exposure
        obs_hedged = Observation(
            step=obs.step,
            time_s=obs.time_s,
            dt=obs.dt,
            leader_mid=obs.leader_mid,
            follower_mid=obs.follower_mid,
            q_follower=obs.q_follower,
            q_leader=target_leader_qty,
            follower_lot_qty=obs.follower_lot_qty,
            leader_fee_bps=obs.leader_fee_bps,
            latency_gap_ms=obs.latency_gap_ms,
            latency_jitter_ms=obs.latency_jitter_ms,
        )
        skew_bps = self._multi_asset_skew_bps(obs_hedged, snap, use_multi_asset_grad=True)

        # 6. Hard inventory cap (one-sided quoting when |q_follower| >= cap)
        max_qty = self.config.max_inventory_lots * obs.follower_lot_qty
        bid_active = obs.q_follower < max_qty - 1e-12
        ask_active = obs.q_follower > -max_qty + 1e-12

        res_px = fv * (1.0 - skew_bps * 1.0e-4)
        half_px = obs.follower_mid * half_bps * 1.0e-4
        return Quote(
            bid=res_px - half_px,
            ask=res_px + half_px,
            fair_value=fv,
            target_leader_qty=target_leader_qty,
            reacts_to_leader=True,
            beta_hat=snap.beta_hat,
            rho_hat=snap.rho_hat,
            basis_hat=snap.basis_residual_log,
            bid_active=bid_active,
            ask_active=ask_active,
        )


def make_policy(name: str, config: PolicyConfig | None = None) -> BasePolicy:
    """Instantiate one of the 5 strictly nested policies by name."""
    cfg = config if config is not None else PolicyConfig(name=name)
    if name == "naive-follower":
        return NaiveFollowerPolicy(cfg)
    if name == "as-follower":
        return ASFollowerPolicy(cfg)
    if name == "leader-fv":
        return LeaderFVPolicy(cfg)
    if name == "leader-xhedge":
        return LeaderXHedgePolicy(cfg)
    if name == "full-xdesk":
        return FullXDeskPolicy(cfg)
    raise ValueError(f"Unknown policy name: {name!r}. Expected one of {POLICY_NAMES}.")
