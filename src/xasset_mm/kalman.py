"""Strictly causal online Kalman filter for cross-asset beta and basis fair value.

Tracks the centered log-price cointegration / hedge-ratio state

    y_tilde_t = alpha_t + beta_t * x_tilde_t + eps_t

where x_tilde_t = log(L_t / L_0) and y_tilde_t = log(F_t / F_0), using exact
scalar 2x2 Joseph-form covariance updates for high-throughput simulation:

1. Per-step basis intercept update (H = [1, 0]) with microstructure noise plus
   decaying causal leader-staleness variance R_eff = R_micro + 2 * s_t^2.
   On quiet steps (s_t^2 ~ 0), posterior alpha absorbs follower basis moves
   immediately without lag; after a leader jump (s_t^2 >> P_00), the stale
   follower print is downweighted so fair value immediately tracks the leader.
2. Refresh-time Epps-resistant aggregated-return update (H = [0, agg_dx]) for
   beta_t and implied correlation rho_hat once both legs have updated over at
   least ``corr_agg_s`` seconds (preventing high-frequency stale-print Epps
   attenuation on sparse follower tapes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_LN2 = math.log(2.0)


@dataclass(frozen=True)
class KalmanSnapshot:
    """Causal filtered state emitted after processing public prints at step t."""

    alpha_hat: float
    beta_hat: float
    fair_value: float
    fair_value_post: float
    basis_residual_log: float
    sigma_leader_hat: float
    sigma_leader_fast_hat: float
    sigma_follower_hat: float
    sigma_basis_hat: float
    rho_hat: float
    basis_kappa_hat: float
    leader_jump_z: float
    basis_shock_z: float
    beta_std: float


class OnlineCrossAssetKalman:
    """2-state Joseph-form Kalman filter with causal volatility & basis diagnostics."""

    def __init__(
        self,
        *,
        beta_init: float = 1.0,
        q_alpha_per_s: float = 1.0e-7,
        q_beta_per_s: float = 1.0e-5,
        obs_noise_var: float = 2.0e-9,
        p_alpha_init: float = 1.0e-4,
        p_beta_init: float = 0.25,
        beta_min: float = 0.0,
        beta_max: float = 3.0,
        ewma_slow_half_life_s: float = 30.0,
        ewma_fast_half_life_s: float = 2.0,
        corr_agg_s: float = 3.0,
        max_refresh_s: float = 15.0,
        stale_tau_s: float = 0.45,
        q_alpha_max_per_s: float = 1.0e-3,
        init_sigma_leader: float = 0.00018,
        init_sigma_follower: float = 0.00024,
        init_rho: float = 0.80,
    ) -> None:
        for name, val in (
            ("beta_init", beta_init),
            ("q_alpha_per_s", q_alpha_per_s),
            ("q_beta_per_s", q_beta_per_s),
            ("obs_noise_var", obs_noise_var),
            ("p_alpha_init", p_alpha_init),
            ("p_beta_init", p_beta_init),
            ("beta_min", beta_min),
            ("beta_max", beta_max),
            ("ewma_slow_half_life_s", ewma_slow_half_life_s),
            ("ewma_fast_half_life_s", ewma_fast_half_life_s),
            ("corr_agg_s", corr_agg_s),
            ("max_refresh_s", max_refresh_s),
            ("stale_tau_s", stale_tau_s),
            ("q_alpha_max_per_s", q_alpha_max_per_s),
            ("init_sigma_leader", init_sigma_leader),
            ("init_sigma_follower", init_sigma_follower),
            ("init_rho", init_rho),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if (
            q_alpha_per_s < 0.0
            or q_beta_per_s < 0.0
            or obs_noise_var < 0.0
            or p_alpha_init < 0.0
            or p_beta_init < 0.0
        ):
            raise ValueError("Kalman variances (q_*, obs_noise_var, p_*_init) must be >= 0")
        if beta_min > beta_max:
            raise ValueError(f"beta_min ({beta_min}) must be <= beta_max ({beta_max})")
        if (
            ewma_slow_half_life_s <= 0.0
            or ewma_fast_half_life_s <= 0.0
            or corr_agg_s <= 0.0
            or max_refresh_s < corr_agg_s
            or stale_tau_s <= 0.0
            or q_alpha_max_per_s < q_alpha_per_s
            or init_sigma_leader <= 0.0
            or init_sigma_follower <= 0.0
        ):
            raise ValueError("Kalman timescale and initial volatility parameters must be positive")
        if not (-1.0 < init_rho < 1.0):
            raise ValueError(f"init_rho must be in (-1, 1), got {init_rho}")

        self.q_alpha_per_s = q_alpha_per_s
        self.q_beta_per_s = q_beta_per_s
        self.obs_noise_var = obs_noise_var
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.ewma_slow_half_life_s = ewma_slow_half_life_s
        self.ewma_fast_half_life_s = ewma_fast_half_life_s
        self.corr_agg_s = corr_agg_s
        self.max_refresh_s = max_refresh_s
        self.stale_tau_s = stale_tau_s
        self.q_alpha_max_per_s = q_alpha_max_per_s

        self._initialized = False
        self._log_l0 = 0.0
        self._log_f0 = 0.0
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._prev_alpha_dev = 0.0
        self._alpha_mean_ewma = 0.0
        self._dt_ar_ewma = 0.25
        self._dt_ar_init = False
        self._stale_var = 0.0

        # Scalar state theta = [alpha, beta] and symmetric 2x2 covariance P
        self._alpha = 0.0
        self._beta = float(max(beta_min, min(beta_max, beta_init)))
        self._p00 = float(p_alpha_init)
        self._p01 = 0.0
        self._p11 = float(p_beta_init)

        # Causal EWMA variance/covariance trackers (per-second variances)
        self._var_l_slow = init_sigma_leader * init_sigma_leader
        self._var_l_fast = init_sigma_leader * init_sigma_leader
        self._var_f_slow = init_sigma_follower * init_sigma_follower
        self._var_b_slow = max(1.0 - init_rho * init_rho, 0.05) * (
            init_sigma_follower * init_sigma_follower
        )

        # Refresh-time multi-step return aggregation buffer for lag-robust beta & rho_hat
        self._agg_dt = 0.0
        self._agg_dx = 0.0
        self._agg_dy = 0.0
        self._ewma_cov_xy = init_rho * init_sigma_leader * init_sigma_follower
        self._ewma_var_x_agg = init_sigma_leader * init_sigma_leader
        self._ewma_var_y_agg = init_sigma_follower * init_sigma_follower

        # Online basis AR(1) autocorrelation tracker
        self._basis_num = 0.0
        self._basis_den = 1.0e-10
        self._basis_kappa_hat = 0.015

    @property
    def P(self) -> np.ndarray:
        """Current 2x2 posterior state covariance matrix."""
        return np.array([[self._p00, self._p01], [self._p01, self._p11]], dtype=np.float64)

    @property
    def theta(self) -> np.ndarray:
        """Current 2-vector state [alpha_hat, beta_hat]."""
        return np.array([self._alpha, self._beta], dtype=np.float64)

    @property
    def beta_hat(self) -> float:
        return self._beta

    @property
    def alpha_hat(self) -> float:
        return self._alpha

    def _joseph_update(self, h0: float, h1: float, innov: float, r_eff: float) -> None:
        """Apply exact scalar 2x2 Joseph-form measurement update with H = [h0, h1]."""
        p00 = self._p00
        p01 = self._p01
        p11 = self._p11

        ph0 = p00 * h0 + p01 * h1
        ph1 = p01 * h0 + p11 * h1
        s_var = h0 * ph0 + h1 * ph1 + r_eff
        inv_s = 1.0 / (s_var if s_var > 1e-30 else 1e-30)
        k0 = ph0 * inv_s
        k1 = ph1 * inv_s

        alpha_post = self._alpha + k0 * innov
        beta_post = self._beta + k1 * innov
        if beta_post < self.beta_min:
            beta_post = self.beta_min
        elif beta_post > self.beta_max:
            beta_post = self.beta_max

        # M = I - K H
        m00 = 1.0 - k0 * h0
        m01 = -k0 * h1
        m10 = -k1 * h0
        m11 = 1.0 - k1 * h1

        # M P_pred M^T + r_eff * (K K^T)
        mp00 = m00 * p00 + m01 * p01
        mp01 = m00 * p01 + m01 * p11
        mp10 = m10 * p00 + m11 * p01
        mp11 = m10 * p01 + m11 * p11

        self._alpha = alpha_post
        self._beta = beta_post
        self._p00 = mp00 * m00 + mp01 * m01 + r_eff * k0 * k0
        self._p01 = (
            0.5 * ((mp00 * m10 + mp01 * m11) + (mp10 * m00 + mp11 * m01)) + r_eff * k0 * k1
        )
        self._p11 = mp10 * m10 + mp11 * m11 + r_eff * k1 * k1

    def update(self, leader_mid: float, follower_mid: float, dt: float) -> KalmanSnapshot:
        """Ingest public prints (leader_mid, follower_mid) causally and emit snapshot."""
        if not (math.isfinite(leader_mid) and leader_mid > 0.0):
            raise ValueError(f"leader_mid must be finite and > 0, got {leader_mid!r}")
        if not (math.isfinite(follower_mid) and follower_mid > 0.0):
            raise ValueError(f"follower_mid must be finite and > 0, got {follower_mid!r}")
        if not (math.isfinite(dt) and dt >= 0.0):
            raise ValueError(f"dt must be finite and >= 0, got {dt!r}")

        log_l = math.log(leader_mid)
        log_f = math.log(follower_mid)

        if not self._initialized:
            self._initialized = True
            self._log_l0 = log_l
            self._log_f0 = log_f
            self._prev_x = 0.0
            self._prev_y = 0.0
            self._prev_alpha_dev = 0.0
            self._alpha_mean_ewma = 0.0
            self._stale_var = 0.0
            return KalmanSnapshot(
                alpha_hat=self._alpha,
                beta_hat=self._beta,
                fair_value=follower_mid,
                fair_value_post=follower_mid,
                basis_residual_log=0.0,
                sigma_leader_hat=math.sqrt(self._var_l_slow),
                sigma_leader_fast_hat=math.sqrt(self._var_l_fast),
                sigma_follower_hat=math.sqrt(self._var_f_slow),
                sigma_basis_hat=math.sqrt(self._var_b_slow),
                rho_hat=self._current_rho(),
                basis_kappa_hat=self._basis_kappa_hat,
                leader_jump_z=0.0,
                basis_shock_z=0.0,
                beta_std=math.sqrt(self._p11 if self._p11 > 0.0 else 0.0),
            )

        x_t = log_l - self._log_l0
        y_t = log_f - self._log_f0

        # Simultaneous tick (dt == 0): evaluate fair value causally without inflating 1/dt rates
        if dt <= 0.0:
            y_post = self._alpha + self._beta * x_t
            fair_value = math.exp(self._log_f0 + y_post)
            return KalmanSnapshot(
                alpha_hat=self._alpha,
                beta_hat=self._beta,
                fair_value=fair_value,
                fair_value_post=fair_value,
                basis_residual_log=y_t - y_post,
                sigma_leader_hat=math.sqrt(self._var_l_slow if self._var_l_slow > 1e-14 else 1e-14),
                sigma_leader_fast_hat=math.sqrt(
                    self._var_l_fast if self._var_l_fast > 1e-14 else 1e-14
                ),
                sigma_follower_hat=math.sqrt(
                    self._var_f_slow if self._var_f_slow > 1e-14 else 1e-14
                ),
                sigma_basis_hat=math.sqrt(self._var_b_slow if self._var_b_slow > 1e-14 else 1e-14),
                rho_hat=self._current_rho(),
                basis_kappa_hat=self._basis_kappa_hat,
                leader_jump_z=0.0,
                basis_shock_z=0.0,
                beta_std=math.sqrt(self._p11 if self._p11 > 0.0 else 0.0),
            )

        dt_eff = dt if dt > 1e-4 else 1e-4
        dx = x_t - self._prev_x
        dy = y_t - self._prev_y

        # Strictly causal leader jump z-score BEFORE updating volatility estimates
        vl_step = self._var_l_slow * dt_eff
        vb_step = self._var_b_slow * dt_eff
        sigma_l_step = math.sqrt(vl_step if vl_step > 1e-14 else 1e-14)
        beta_prior = self._beta
        leader_jump_z = abs(dx) / sigma_l_step

        # Causal decaying expected leader-driven staleness variance
        stale_decay = math.exp(-2.0 * dt_eff / self.stale_tau_s)
        leader_imp = beta_prior * dx
        self._stale_var = stale_decay * self._stale_var + leader_imp * leader_imp

        # 1. Predict step: P_pred = P + Q (bounded adaptive basis process noise)
        q_alpha_eff = self._var_b_slow if self._var_b_slow > self.q_alpha_per_s else self.q_alpha_per_s
        if q_alpha_eff > self.q_alpha_max_per_s:
            q_alpha_eff = self.q_alpha_max_per_s
        self._p00 += q_alpha_eff * dt_eff
        self._p11 += self.q_beta_per_s * dt_eff

        # 2. Step-level Joseph-form update for basis intercept alpha (H = [1, 0])
        #    When leader is quiet (stale_var ~ 0), R_eff ~ obs_noise_var << P_00 so alpha
        #    immediately absorbs follower basis moves without lag. When leader just jumped,
        #    R_eff >> P_00 so the stale follower print is ignored and FV tracks the leader.
        y_pred = self._alpha + self._beta * x_t
        innov = y_t - y_pred
        r_eff = self.obs_noise_var + 2.0 * self._stale_var

        # Staleness-aware basis shock z-score: normal follower convergence toward y_pred
        # after a leader jump stays within sqrt(vb_step + 2 * stale_var) and never fires
        # a false basis alert, whereas an orthogonal follower basis jump fires cleanly.
        basis_shock_var = vb_step + 2.0 * self._stale_var + self.obs_noise_var
        basis_shock_z = abs(innov) / math.sqrt(basis_shock_var if basis_shock_var > 1e-14 else 1e-14)

        self._joseph_update(1.0, 0.0, innov, r_eff)

        y_post = self._alpha + self._beta * x_t
        fair_value = math.exp(self._log_f0 + y_post)
        basis_res = y_t - y_post

        # 3. Causal EWMA volatility updates
        w_slow = 1.0 - math.exp(-_LN2 * dt_eff / self.ewma_slow_half_life_s)
        w_fast = 1.0 - math.exp(-_LN2 * dt_eff / self.ewma_fast_half_life_s)

        cap = 5.0 * sigma_l_step
        dx_cap = cap if dx > cap else (-cap if dx < -cap else dx)
        inv_dt = 1.0 / dt_eff
        self._var_l_slow = (1.0 - w_slow) * self._var_l_slow + w_slow * (dx_cap * dx_cap * inv_dt)
        self._var_l_fast = (1.0 - w_fast) * self._var_l_fast + w_fast * (dx * dx * inv_dt)
        self._var_f_slow = (1.0 - w_slow) * self._var_f_slow + w_slow * (dy * dy * inv_dt)

        # 4. Refresh-time Epps-resistant aggregated-return update for beta_t and rho_hat
        self._agg_dt += dt_eff
        self._agg_dx += dx
        self._agg_dy += dy
        both_moved = (abs(self._agg_dx) > 1e-12) and (abs(self._agg_dy) > 1e-12)
        if (self._agg_dt >= self.corr_agg_s and both_moved) or (
            self._agg_dt >= self.max_refresh_s
        ):
            inv_agg = 1.0 / self._agg_dt
            agg_b_innov = self._agg_dy - self._beta * self._agg_dx
            w_agg = 1.0 - math.exp(-_LN2 * self._agg_dt / self.ewma_slow_half_life_s)
            one_m = 1.0 - w_agg
            self._ewma_cov_xy = one_m * self._ewma_cov_xy + w_agg * (
                self._agg_dx * self._agg_dy * inv_agg
            )
            self._ewma_var_x_agg = one_m * self._ewma_var_x_agg + w_agg * (
                self._agg_dx * self._agg_dx * inv_agg
            )
            self._ewma_var_y_agg = one_m * self._ewma_var_y_agg + w_agg * (
                self._agg_dy * self._agg_dy * inv_agg
            )
            self._var_b_slow = one_m * self._var_b_slow + w_agg * (
                agg_b_innov * agg_b_innov * inv_agg
            )

            # Exact Joseph-form measurement update on aggregated return: agg_dy = beta * agg_dx + eps
            r_ret = self._var_b_slow * self._agg_dt
            if r_ret < 1e-9:
                r_ret = 1e-9
            self._joseph_update(0.0, self._agg_dx, agg_b_innov, r_ret)
            # Re-anchor alpha locally at x_t so updating beta never causes a spurious level jump
            self._alpha = y_post - self._beta * x_t

            self._agg_dt = 0.0
            self._agg_dx = 0.0
            self._agg_dy = 0.0

        # Online basis AR(1) mean-reversion rate estimate on tracked log-basis state alpha_hat
        w_mean = 1.0 - math.exp(-_LN2 * dt_eff / 180.0)
        self._alpha_mean_ewma = (1.0 - w_mean) * self._alpha_mean_ewma + w_mean * self._alpha
        alpha_dev = self._alpha - self._alpha_mean_ewma

        decay_ar = math.exp(-_LN2 * dt_eff / 45.0)
        if not self._dt_ar_init:
            self._dt_ar_ewma = dt_eff
            self._dt_ar_init = True
        else:
            self._dt_ar_ewma = decay_ar * self._dt_ar_ewma + (1.0 - decay_ar) * dt_eff
        self._basis_num = decay_ar * self._basis_num + self._prev_alpha_dev * alpha_dev
        self._basis_den = decay_ar * self._basis_den + self._prev_alpha_dev * self._prev_alpha_dev
        if self._basis_den > 1e-12:
            phi_hat = self._basis_num / self._basis_den
            if phi_hat < 0.05:
                phi_hat = 0.05
            elif phi_hat > 0.9995:
                phi_hat = 0.9995
            self._basis_kappa_hat = -math.log(phi_hat) / max(self._dt_ar_ewma, 1e-4)

        self._prev_x = x_t
        self._prev_y = y_t
        self._prev_alpha_dev = alpha_dev

        return KalmanSnapshot(
            alpha_hat=self._alpha,
            beta_hat=self._beta,
            fair_value=fair_value,
            fair_value_post=fair_value,
            basis_residual_log=basis_res,
            sigma_leader_hat=math.sqrt(self._var_l_slow if self._var_l_slow > 1e-14 else 1e-14),
            sigma_leader_fast_hat=math.sqrt(
                self._var_l_fast if self._var_l_fast > 1e-14 else 1e-14
            ),
            sigma_follower_hat=math.sqrt(
                self._var_f_slow if self._var_f_slow > 1e-14 else 1e-14
            ),
            sigma_basis_hat=math.sqrt(self._var_b_slow if self._var_b_slow > 1e-14 else 1e-14),
            rho_hat=self._current_rho(),
            basis_kappa_hat=self._basis_kappa_hat,
            leader_jump_z=leader_jump_z,
            basis_shock_z=basis_shock_z,
            beta_std=math.sqrt(self._p11 if self._p11 > 0.0 else 0.0),
        )

    def _current_rho(self) -> float:
        prod = self._ewma_var_x_agg * self._ewma_var_y_agg
        if prod <= 0.0:
            return 0.0
        denom = math.sqrt(prod if prod > 1e-32 else 1e-32)
        raw = self._ewma_cov_xy / denom
        if raw > 0.995:
            return 0.995
        if raw < -0.995:
            return -0.995
        return raw
