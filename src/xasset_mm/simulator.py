"""Strictly causal correlated bivariate lead-lag market-making simulator.

Generates common-random-number (CRN) exogenous market trajectories with:
- Leader diffusion + compound-Poisson jump shocks
- Time-varying or static cross-asset beta_t
- Mean-reverting Ornstein-Uhlenbeck basis + optional orthogonal basis-shock jumps
- Delayed follower mid-price convergence with characteristic lag tau_lag_s
- Cross-venue informed snipers racing maker cancel/requotes with latency gap
  delta = delta_maker - delta_sniper and matching-engine jitter sigma_jit
- Exact multi-asset P&L conservation verified via MultiAssetLedger (<1e-12)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from xasset_mm.accounting import MultiAssetLedger
from xasset_mm.policies import BasePolicy, make_policy
from xasset_mm.types import FillEvent, MarketParams, Observation, PathSummary, PolicyConfig, Quote


@dataclass(frozen=True)
class MarketTrajectory:
    """Pre-generated exogenous CRN market path shared across policies."""

    leader_mid: np.ndarray  # shape (n_steps + 1,)
    follower_mid: np.ndarray  # shape (n_steps + 1,)
    follower_fundamental: np.ndarray  # shape (n_steps + 1,)
    beta_true: np.ndarray  # shape (n_steps + 1,)
    u_noise_bid: np.ndarray  # shape (n_steps,)
    u_noise_ask: np.ndarray  # shape (n_steps,)
    u_sniper_active: np.ndarray  # shape (n_steps,)
    z_sniper_race: np.ndarray  # shape (n_steps,)


def generate_market_trajectory(params: MarketParams, seed: int) -> MarketTrajectory:
    """Generate one exogenous CRN bivariate lead-lag market trajectory."""
    rng = np.random.default_rng(seed)
    n = params.n_steps
    dt = params.dt
    sqrt_dt = math.sqrt(dt)

    # Pre-draw all fixed-size random innovations first so sweeping jump intensities
    # never shifts noise/sniper CRN streams.
    z_l = rng.standard_normal(n)
    z_b = rng.standard_normal(n)
    z_m = rng.standard_normal(n)
    z_beta = rng.standard_normal(n)

    u_noise_bid = rng.random(n)
    u_noise_ask = rng.random(n)
    u_sniper_active = rng.random(n)
    z_sniper_race = rng.standard_normal(n)

    # Leader compound-Poisson jumps
    j_l = np.zeros(n, dtype=np.float64)
    if params.jump_intensity > 0.0:
        n_jumps_l = rng.poisson(params.jump_intensity * dt, size=n)
        nz_l = np.nonzero(n_jumps_l)[0]
        for idx in nz_l:
            j_l[idx] = float(rng.normal(0.0, params.jump_std, size=int(n_jumps_l[idx])).sum())

    # Orthogonal basis-shock jumps drawn last so zero-jump and shock regimes share exact CRN streams
    j_b = np.zeros(n, dtype=np.float64)
    if params.basis_jump_intensity > 0.0:
        n_jumps_b = rng.poisson(params.basis_jump_intensity * dt, size=n)
        nz_b = np.nonzero(n_jumps_b)[0]
        for idx in nz_b:
            j_b[idx] = float(
                rng.normal(0.0, params.basis_jump_std, size=int(n_jumps_b[idx])).sum()
            )

    x = np.empty(n + 1, dtype=np.float64)
    b = np.empty(n + 1, dtype=np.float64)
    y_star = np.empty(n + 1, dtype=np.float64)
    y_mkt = np.empty(n + 1, dtype=np.float64)
    beta_arr = np.empty(n + 1, dtype=np.float64)

    x[0] = math.log(params.leader_p0)
    b[0] = 0.0
    y_star[0] = math.log(params.follower_p0)
    y_mkt[0] = y_star[0]
    beta0 = params.true_beta
    beta_arr[0] = beta0

    kappa_b = max(params.kappa_basis, 1e-6)
    phi_b = math.exp(-kappa_b * dt)
    sigma_b_step = params.sigma_basis * math.sqrt((1.0 - phi_b * phi_b) / (2.0 * kappa_b))

    conv_frac = 1.0 - math.exp(-dt / max(params.tau_lag_s, 1e-4))
    phi_beta = math.exp(-params.beta_reversion * dt) if params.beta_drift_vol > 0.0 else 1.0

    for t in range(n):
        if params.beta_drift_vol > 0.0:
            beta_next = (
                beta0
                + phi_beta * (beta_arr[t] - beta0)
                + params.beta_drift_vol * sqrt_dt * z_beta[t]
            )
            beta_arr[t + 1] = float(max(0.05, min(2.5, beta_next)))
        else:
            beta_arr[t + 1] = beta0

        dx = params.sigma_leader * sqrt_dt * z_l[t] + j_l[t]
        x[t + 1] = x[t] + dx

        b[t + 1] = phi_b * b[t] + sigma_b_step * z_b[t] + j_b[t]
        db = b[t + 1] - b[t]

        # True fundamental follower log-price updates immediately with leader & basis
        y_star[t + 1] = y_star[t] + beta_arr[t] * dx + db

        # Observed follower mid absorbs idiosyncratic follower-venue basis moves (db)
        # immediately, while converging with finite lag tau_lag_s toward leader-driven
        # fundamental moves. Thus cross-venue staleness (y_star - y_mkt) is driven
        # strictly by leader moves beta * dx, not unobservable follower basis noise.
        y_mkt[t + 1] = (
            y_mkt[t]
            + db
            + conv_frac * (y_star[t] - y_mkt[t])
            + params.sigma_micro * sqrt_dt * z_m[t]
        )

    return MarketTrajectory(
        leader_mid=np.exp(x),
        follower_mid=np.exp(y_mkt),
        follower_fundamental=np.exp(y_star),
        beta_true=beta_arr,
        u_noise_bid=u_noise_bid,
        u_noise_ask=u_noise_ask,
        u_sniper_active=u_sniper_active,
        z_sniper_race=z_sniper_race,
    )


def simulate_on_trajectory(
    params: MarketParams,
    trajectory: MarketTrajectory,
    policy: BasePolicy,
    *,
    seed: int,
    record_quotes: bool = False,
) -> tuple[PathSummary, list[Quote]]:
    """Run one strictly causal policy over a pre-generated CRN MarketTrajectory."""
    n = params.n_steps
    dt = params.dt
    lot_qty = params.follower_lot_qty
    sniper_qty = lot_qty * params.sniper_lot_mult
    sniper_edge = params.sniper_cost_bps * 1.0e-4
    leader_fee_frac = params.leader_fee_bps * 1.0e-4
    follower_fee_frac = params.follower_maker_fee_bps * 1.0e-4
    jitter = max(params.latency_jitter_ms, 1e-6)

    ledger = MultiAssetLedger()
    quotes_log: list[Quote] = []
    half_spread_sum = 0.0
    beta_sq_err_sum = 0.0
    prev_quote: Quote | None = None
    last_beta_hat = policy.config.beta_init

    for t in range(n):
        l_t = float(trajectory.leader_mid[t])
        f_t = float(trajectory.follower_mid[t])
        f_star_t = float(trajectory.follower_fundamental[t])
        l_next = float(trajectory.leader_mid[t + 1])
        f_next = float(trajectory.follower_mid[t + 1])
        beta_true_t = float(trajectory.beta_true[t])

        # Strictly causal public observation (zero access to f_star_t, beta_true_t, or future)
        obs = Observation(
            step=t,
            time_s=t * dt,
            dt=dt,
            leader_mid=l_t,
            follower_mid=f_t,
            q_follower=ledger.q_follower,
            q_leader=ledger.q_leader,
            follower_lot_qty=lot_qty,
            leader_fee_bps=params.leader_fee_bps,
            latency_gap_ms=params.latency_gap_ms,
            latency_jitter_ms=params.latency_jitter_ms,
        )
        new_quote = policy.step(obs)
        if not (
            math.isfinite(new_quote.bid)
            and math.isfinite(new_quote.ask)
            and math.isfinite(new_quote.target_leader_qty)
        ):
            raise ValueError(f"Non-finite quote emitted at step {t}: {new_quote!r}")
        if new_quote.bid_active and new_quote.bid <= 0.0:
            raise ValueError(f"Non-positive active bid at step {t}: {new_quote.bid!r}")
        if new_quote.ask_active and new_quote.ask <= 0.0:
            raise ValueError(f"Non-positive active ask at step {t}: {new_quote.ask!r}")
        if new_quote.bid_active and new_quote.ask_active and new_quote.bid >= new_quote.ask:
            raise ValueError(
                f"Crossed or locked active quote at step {t}: bid={new_quote.bid}, ask={new_quote.ask}"
            )
        if record_quotes:
            quotes_log.append(new_quote)

        last_beta_hat = new_quote.beta_hat
        half_spread_sum += 1.0e4 * (0.5 * (new_quote.ask - new_quote.bid) / max(f_t, 1e-12))
        beta_sq_err_sum += (new_quote.beta_hat - beta_true_t) ** 2

        fills: list[FillEvent] = []
        sniped_ask = False
        sniped_bid = False

        # 1. Cross-venue sniper race against resting quote (prev_quote) and new_quote.
        #    Requires genuine cross-venue staleness (|F* - F|/F > sniper_edge), so pure
        #    follower-venue basis moves (where F_mkt absorbs db immediately and F* == F)
        #    never trigger false cross-venue sniping against blind policies.
        sniper_present = float(trajectory.u_sniper_active[t]) < params.sniper_arrival_prob
        sniper_wins_race = (
            float(trajectory.z_sniper_race[t]) < (params.latency_gap_ms / jitter)
        )
        leader_stale_up = f_star_t > f_t * (1.0 + sniper_edge)
        leader_stale_down = f_star_t < f_t * (1.0 - sniper_edge)

        if sniper_present:
            # Check stale resting ask (leader jumped UP -> F* > F + cost and F* > ask + cost)
            if (
                leader_stale_up
                and prev_quote is not None
                and prev_quote.ask_active
                and f_star_t > prev_quote.ask * (1.0 + sniper_edge)
            ):
                new_ask_still_stale = new_quote.ask_active and (
                    f_star_t > new_quote.ask * (1.0 + sniper_edge)
                )
                if (not new_quote.reacts_to_leader) or sniper_wins_race:
                    exec_px = prev_quote.ask
                    fills.append(
                        FillEvent(
                            step=t,
                            side=-1,
                            qty=sniper_qty,
                            exec_price=exec_px,
                            follower_mid_at_fill=f_t,
                            fundamental_at_fill=f_star_t,
                            fee=sniper_qty * exec_px * follower_fee_frac,
                            is_sniper=True,
                        )
                    )
                    sniped_ask = True
                elif new_ask_still_stale:
                    # Maker replaced quote in time, but new quote is STILL mispriced!
                    exec_px = new_quote.ask
                    fills.append(
                        FillEvent(
                            step=t,
                            side=-1,
                            qty=sniper_qty,
                            exec_price=exec_px,
                            follower_mid_at_fill=f_t,
                            fundamental_at_fill=f_star_t,
                            fee=sniper_qty * exec_px * follower_fee_frac,
                            is_sniper=True,
                        )
                    )
                    sniped_ask = True
            elif (
                leader_stale_up
                and new_quote.ask_active
                and f_star_t > new_quote.ask * (1.0 + sniper_edge)
            ):
                # Freshly posted or re-activated ask inside sniper strike zone
                exec_px = new_quote.ask
                fills.append(
                    FillEvent(
                        step=t,
                        side=-1,
                        qty=sniper_qty,
                        exec_price=exec_px,
                        follower_mid_at_fill=f_t,
                        fundamental_at_fill=f_star_t,
                        fee=sniper_qty * exec_px * follower_fee_frac,
                        is_sniper=True,
                    )
                )
                sniped_ask = True

            # Check stale resting bid (leader jumped DOWN -> F* < F - cost and F* < bid - cost)
            if (
                leader_stale_down
                and prev_quote is not None
                and prev_quote.bid_active
                and f_star_t < prev_quote.bid * (1.0 - sniper_edge)
            ):
                new_bid_still_stale = new_quote.bid_active and (
                    f_star_t < new_quote.bid * (1.0 - sniper_edge)
                )
                if (not new_quote.reacts_to_leader) or sniper_wins_race:
                    exec_px = prev_quote.bid
                    fills.append(
                        FillEvent(
                            step=t,
                            side=+1,
                            qty=sniper_qty,
                            exec_price=exec_px,
                            follower_mid_at_fill=f_t,
                            fundamental_at_fill=f_star_t,
                            fee=sniper_qty * exec_px * follower_fee_frac,
                            is_sniper=True,
                        )
                    )
                    sniped_bid = True
                elif new_bid_still_stale:
                    exec_px = new_quote.bid
                    fills.append(
                        FillEvent(
                            step=t,
                            side=+1,
                            qty=sniper_qty,
                            exec_price=exec_px,
                            follower_mid_at_fill=f_t,
                            fundamental_at_fill=f_star_t,
                            fee=sniper_qty * exec_px * follower_fee_frac,
                            is_sniper=True,
                        )
                    )
                    sniped_bid = True
            elif (
                leader_stale_down
                and new_quote.bid_active
                and f_star_t < new_quote.bid * (1.0 - sniper_edge)
            ):
                # Freshly posted or re-activated bid inside sniper strike zone
                exec_px = new_quote.bid
                fills.append(
                    FillEvent(
                        step=t,
                        side=+1,
                        qty=sniper_qty,
                        exec_price=exec_px,
                        follower_mid_at_fill=f_t,
                        fundamental_at_fill=f_star_t,
                        fee=sniper_qty * exec_px * follower_fee_frac,
                        is_sniper=True,
                    )
                )
                sniped_bid = True

        # 2. Uninformed (noise) follower order flow against active new_quote
        if new_quote.bid_active and not sniped_bid:
            delta_bid_bps = 1.0e4 * (f_t - new_quote.bid) / max(f_t, 1e-12)
            # Aggressive bid above mid fills faster, clamped smoothly
            eff_dist = max(-3.0, delta_bid_bps)
            lam_bid = params.noise_arrival_rate * math.exp(-eff_dist / params.fill_decay_bps)
            p_bid = 1.0 - math.exp(-lam_bid * dt)
            if float(trajectory.u_noise_bid[t]) < p_bid:
                exec_px = new_quote.bid
                fills.append(
                    FillEvent(
                        step=t,
                        side=+1,
                        qty=lot_qty,
                        exec_price=exec_px,
                        follower_mid_at_fill=f_t,
                        fundamental_at_fill=f_star_t,
                        fee=lot_qty * exec_px * follower_fee_frac,
                        is_sniper=False,
                    )
                )

        if new_quote.ask_active and not sniped_ask:
            delta_ask_bps = 1.0e4 * (new_quote.ask - f_t) / max(f_t, 1e-12)
            eff_dist = max(-3.0, delta_ask_bps)
            lam_ask = params.noise_arrival_rate * math.exp(-eff_dist / params.fill_decay_bps)
            p_ask = 1.0 - math.exp(-lam_ask * dt)
            if float(trajectory.u_noise_ask[t]) < p_ask:
                exec_px = new_quote.ask
                fills.append(
                    FillEvent(
                        step=t,
                        side=-1,
                        qty=lot_qty,
                        exec_price=exec_px,
                        follower_mid_at_fill=f_t,
                        fundamental_at_fill=f_star_t,
                        fee=lot_qty * exec_px * follower_fee_frac,
                        is_sniper=False,
                    )
                )

        # 3. Leader cross-hedge execution at leader_mid_t paying leader_fee_bps
        delta_q_leader = new_quote.target_leader_qty - ledger.q_leader
        leader_tx_cost = abs(delta_q_leader) * l_t * leader_fee_frac

        # 4. Exact multi-asset accounting update
        ledger.record_step(
            follower_mid_t=f_t,
            leader_mid_t=l_t,
            follower_mid_next=f_next,
            leader_mid_next=l_next,
            fills=fills,
            delta_q_leader=delta_q_leader,
            leader_tx_cost=leader_tx_cost,
            beta_ref=beta_true_t,
        )
        prev_quote = new_quote

    summary = ledger.summarize(
        policy=policy.config.name,
        seed=seed,
        final_follower_mid=float(trajectory.follower_mid[-1]),
        final_leader_mid=float(trajectory.leader_mid[-1]),
        mean_half_spread_bps=half_spread_sum / max(n, 1),
        final_beta_hat=last_beta_hat,
        beta_rmse=math.sqrt(beta_sq_err_sum / max(n, 1)),
    )
    return summary, quotes_log


def simulate_path(
    params: MarketParams,
    policy_name: str,
    seed: int,
    policy_config: PolicyConfig | None = None,
) -> PathSummary:
    """Convenience helper to generate a path and run a named policy on it."""
    traj = generate_market_trajectory(params, seed)
    policy = make_policy(policy_name, policy_config)
    summary, _ = simulate_on_trajectory(params, traj, policy, seed=seed)
    return summary
