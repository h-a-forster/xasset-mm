"""Reproducible 5-experiment Monte Carlo (CRN) and real-tape benchmark suite.

Experiments:
1. ``exp1_ladder``          : Blind vs Leader-Informed vs Cross-Hedged Ladder (N>=400 CRN)
2. ``exp2_latency_cliff``   : Cross-Venue Sniping Latency Cliff delta in {-5,0,5,15,40,100} ms
3. ``exp3_basis_breakdown`` : Correlation rho in {0.3,0.6,0.85,0.95} + Basis-Shock Stress
4. ``exp4_tx_cost_frontier``: Cross-Hedge Transaction-Cost Frontier (leader fee 0..8 bps)
5. ``exp5_deribit_replay``  : Real Deribit BTC-PERPETUAL -> ETH-PERPETUAL Calibration & Replay
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from xasset_mm.calibrate import (
    calibrate_from_snapshot,
    calibrated_market_params,
    calibration_to_dict,
    replay_real_tape,
)
from xasset_mm.policies import POLICY_NAMES, make_policy
from xasset_mm.simulator import generate_market_trajectory, simulate_on_trajectory
from xasset_mm.types import CalibrationResult, MarketParams, PathSummary, PolicyConfig


def aggregate_summaries(summaries: list[PathSummary]) -> dict[str, Any]:
    """Aggregate per-path metrics into Sharpe, 5% CVaR, attribution means, and max conservation error."""
    if not summaries:
        raise ValueError("Cannot aggregate empty summaries.")

    pnls = np.array([s.total_pnl for s in summaries], dtype=np.float64)
    n = len(pnls)
    mean_pnl = float(np.mean(pnls))
    std_pnl = float(np.std(pnls, ddof=1)) if n > 1 else 0.0
    sharpe = mean_pnl / std_pnl if std_pnl > 1e-12 else 0.0

    # 5% CVaR (Expected Shortfall): mean of the worst max(1, floor(0.05 * n)) paths
    k_tail = max(1, int(math.floor(0.05 * n)))
    sorted_pnls = np.sort(pnls)
    cvar_5 = float(np.mean(sorted_pnls[:k_tail]))
    var_5 = float(sorted_pnls[k_tail - 1])

    mean_spread = float(np.mean([s.spread_capture for s in summaries]))
    mean_adv = float(np.mean([s.adverse_selection for s in summaries]))
    mean_foll_mtm = float(np.mean([s.follower_mtm for s in summaries]))
    mean_lead_pnl = float(np.mean([s.leader_hedge_pnl for s in summaries]))
    mean_tx = float(np.mean([s.leader_tx_costs for s in summaries]))
    mean_basis = float(np.mean([s.basis_residual for s in summaries]))
    sniping_share = max(-mean_adv, 0.0) / max(mean_spread, 1e-9)

    max_cons_err = float(max(s.conservation_error for s in summaries))
    pct_conserved = float(
        100.0 * sum(1 for s in summaries if s.conservation_error < 1.0e-12) / n
    )

    return {
        "n_paths": n,
        "mean_pnl": mean_pnl,
        "std_pnl": std_pnl,
        "sharpe": sharpe,
        "var_5": var_5,
        "cvar_5": cvar_5,
        "mean_spread_capture": mean_spread,
        "mean_adverse_selection": mean_adv,
        "sniping_loss_share": sniping_share,
        "mean_follower_mtm": mean_foll_mtm,
        "mean_leader_hedge_pnl": mean_lead_pnl,
        "mean_leader_tx_costs": mean_tx,
        "mean_basis_residual": mean_basis,
        "mean_noise_fills": float(np.mean([s.n_noise_fills for s in summaries])),
        "mean_sniper_fills": float(np.mean([s.n_sniper_fills for s in summaries])),
        "mean_hedge_trades": float(np.mean([s.n_hedge_trades for s in summaries])),
        "mean_leader_turnover_usd": float(np.mean([s.leader_turnover_usd for s in summaries])),
        "mean_follower_turnover_usd": float(np.mean([s.follower_turnover_usd for s in summaries])),
        "mean_max_abs_follower_usd": float(np.mean([s.max_abs_follower_usd for s in summaries])),
        "mean_half_spread_bps": float(np.mean([s.mean_half_spread_bps for s in summaries])),
        "mean_beta_rmse": float(np.mean([s.beta_rmse for s in summaries])),
        "max_conservation_error": max_cons_err,
        "pct_paths_conserved_1e12": pct_conserved,
    }


def _policy_config_for(name: str, params: MarketParams) -> PolicyConfig:
    """Build PolicyConfig cleanly without leaking true beta (starts at neutral 1.0)."""
    return PolicyConfig(
        name=name,
        beta_init=1.0,
        leader_fee_bps=params.leader_fee_bps,
        known_latency_gap_ms=params.latency_gap_ms,
    )


def _run_seed_chunk(
    args: tuple[MarketParams, tuple[str, ...], list[int]],
) -> dict[str, list[PathSummary]]:
    """Worker helper for deterministic parallel CRN path evaluation."""
    params, policies, seeds = args
    chunk_out: dict[str, list[PathSummary]] = {p: [] for p in policies}
    for seed in seeds:
        traj = generate_market_trajectory(params, seed)
        for pname in policies:
            cfg = _policy_config_for(pname, params)
            policy = make_policy(pname, cfg)
            summary, _ = simulate_on_trajectory(params, traj, policy, seed=seed)
            chunk_out[pname].append(summary)
    return chunk_out


def run_crn_panel(
    params: MarketParams,
    policies: tuple[str, ...],
    *,
    n_paths: int,
    base_seed: int,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, dict[str, Any]]:
    """Run paired CRN Monte Carlo panel across ``policies`` for a given MarketParams."""
    seeds = [base_seed + i for i in range(n_paths)]
    if executor is None or n_paths < 16:
        per_policy = _run_seed_chunk((params, policies, seeds))
    else:
        n_chunks = min(16, max(1, n_paths // 10))
        chunks = [seeds[i::n_chunks] for i in range(n_chunks) if seeds[i::n_chunks]]
        tasks = [(params, policies, ch) for ch in chunks]
        per_policy = {p: [] for p in policies}
        for res in executor.map(_run_seed_chunk, tasks):
            for p in policies:
                per_policy[p].extend(res[p])
        # Sort by seed to guarantee bit-for-bit identical aggregation order
        for p in policies:
            per_policy[p].sort(key=lambda s: s.seed)

    return {pname: aggregate_summaries(per_policy[pname]) for pname in policies}


def run_exp1_ladder(
    base_params: MarketParams,
    *,
    n_paths: int = 400,
    base_seed: int = 10000,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Exp 1: Blind vs Leader-Informed vs Cross-Hedged Ladder (all 5 policies, N>=400 CRN)."""
    # Include mild time-varying beta drift so online Kalman tracking is actively stressed
    params = replace(base_params, beta_drift_vol=0.008)
    metrics = run_crn_panel(
        params, POLICY_NAMES, n_paths=n_paths, base_seed=base_seed, executor=executor
    )
    return {
        "name": "exp1_ladder",
        "n_paths": n_paths,
        "base_seed": base_seed,
        "params": asdict(params),
        "policies": metrics,
    }


def run_exp2_latency_cliff(
    base_params: MarketParams,
    *,
    n_paths: int = 400,
    base_seed: int = 20000,
    latency_grid_ms: tuple[float, ...] = (-5.0, 0.0, 5.0, 15.0, 40.0, 100.0),
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Exp 2: Cross-Venue Sniping Latency Cliff across delta in {-5, 0, 5, 15, 40, 100} ms."""
    rows: list[dict[str, Any]] = []
    for lat_ms in latency_grid_ms:
        params = replace(base_params, latency_gap_ms=lat_ms)
        panel = run_crn_panel(
            params, POLICY_NAMES, n_paths=n_paths, base_seed=base_seed, executor=executor
        )
        rows.append({"latency_gap_ms": lat_ms, "policies": panel})
    return {
        "name": "exp2_latency_cliff",
        "n_paths": n_paths,
        "base_seed": base_seed,
        "latency_grid_ms": list(latency_grid_ms),
        "sweep": rows,
    }


def run_exp3_basis_breakdown(
    base_params: MarketParams,
    *,
    n_paths: int = 400,
    base_seed: int = 30000,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Exp 3: Correlation rho in {0.3, 0.6, 0.85, 0.95} + Basis-Shock Stress."""
    regimes: list[tuple[str, MarketParams]] = [
        ("rho_0.30", replace(base_params, rho=0.30, basis_jump_intensity=0.0)),
        ("rho_0.60", replace(base_params, rho=0.60, basis_jump_intensity=0.0)),
        ("rho_0.85", replace(base_params, rho=0.85, basis_jump_intensity=0.0)),
        ("rho_0.95", replace(base_params, rho=0.95, basis_jump_intensity=0.0)),
        (
            "basis_shock",
            replace(
                base_params,
                rho=0.85,
                basis_jump_intensity=0.035,
                basis_jump_std=0.0035,
            ),
        ),
    ]
    results: list[dict[str, Any]] = []
    for label, p in regimes:
        panel = run_crn_panel(
            p, POLICY_NAMES, n_paths=n_paths, base_seed=base_seed, executor=executor
        )
        results.append(
            {
                "regime": label,
                "rho": p.rho,
                "true_beta": p.true_beta,
                "basis_jump_intensity": p.basis_jump_intensity,
                "policies": panel,
            }
        )
    return {
        "name": "exp3_basis_breakdown",
        "n_paths": n_paths,
        "base_seed": base_seed,
        "regimes": results,
    }


def run_exp4_tx_cost_frontier(
    base_params: MarketParams,
    *,
    n_paths: int = 400,
    base_seed: int = 40000,
    fee_grid_bps: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0),
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Exp 4: Cross-Hedge Transaction-Cost Frontier (leader hedge fee 0..8 bps)."""
    policies_exp4 = ("leader-fv", "leader-xhedge", "full-xdesk")
    rows: list[dict[str, Any]] = []
    for fee_bps in fee_grid_bps:
        params = replace(base_params, leader_fee_bps=fee_bps)
        panel = run_crn_panel(
            params, policies_exp4, n_paths=n_paths, base_seed=base_seed, executor=executor
        )
        rows.append({"leader_fee_bps": fee_bps, "policies": panel})
    return {
        "name": "exp4_tx_cost_frontier",
        "n_paths": n_paths,
        "base_seed": base_seed,
        "fee_grid_bps": list(fee_grid_bps),
        "sweep": rows,
    }


def run_exp5_deribit_replay(
    snapshot: dict[str, Any],
    cal: CalibrationResult | None = None,
    *,
    latency_gap_ms: float = 5.0,
    leader_fee_bps: float = 2.0,
    seed: int = 50000,
) -> dict[str, Any]:
    """Exp 5: Real Deribit BTC->ETH Lead-Lag Calibration & Strictly Causal Replay."""
    cal_res = cal if cal is not None else calibrate_from_snapshot(snapshot)
    replay_full = replay_real_tape(
        snapshot,
        cal_res,
        dt=0.5,
        latency_gap_ms=latency_gap_ms,
        leader_fee_bps=leader_fee_bps,
        seed=seed,
    )
    return {
        "name": "exp5_deribit_replay",
        "latency_gap_ms": latency_gap_ms,
        "leader_fee_bps": leader_fee_bps,
        "calibration": calibration_to_dict(cal_res),
        "replay_policies": {k: asdict(v) for k, v in replay_full.items()},
    }


def run_all_experiments(
    snapshot: dict[str, Any],
    *,
    n_paths: int = 400,
    workers: int = 1,
) -> dict[str, Any]:
    """Run calibration and all 5 experiments end-to-end and return unified summary dict."""
    cal = calibrate_from_snapshot(snapshot)
    base_params = calibrated_market_params(cal)

    if workers > 1 and n_paths >= 16:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            exp1 = run_exp1_ladder(base_params, n_paths=n_paths, executor=ex)
            exp2 = run_exp2_latency_cliff(base_params, n_paths=n_paths, executor=ex)
            exp3 = run_exp3_basis_breakdown(base_params, n_paths=n_paths, executor=ex)
            exp4 = run_exp4_tx_cost_frontier(base_params, n_paths=n_paths, executor=ex)
    else:
        exp1 = run_exp1_ladder(base_params, n_paths=n_paths)
        exp2 = run_exp2_latency_cliff(base_params, n_paths=n_paths)
        exp3 = run_exp3_basis_breakdown(base_params, n_paths=n_paths)
        exp4 = run_exp4_tx_cost_frontier(base_params, n_paths=n_paths)
    exp5 = run_exp5_deribit_replay(snapshot, cal)

    # Global P&L conservation invariant check across 100% of paths in all 5 experiments
    all_errs: list[float] = []
    for pdata in exp1["policies"].values():
        all_errs.append(pdata["max_conservation_error"])
    for row in exp2["sweep"]:
        for pdata in row["policies"].values():
            all_errs.append(pdata["max_conservation_error"])
    for reg in exp3["regimes"]:
        for pdata in reg["policies"].values():
            all_errs.append(pdata["max_conservation_error"])
    for row in exp4["sweep"]:
        for pdata in row["policies"].values():
            all_errs.append(pdata["max_conservation_error"])
    for pdata in exp5["replay_policies"].values():
        all_errs.append(pdata["conservation_error"])

    return {
        "n_paths_per_mc_cell": n_paths,
        "global_max_conservation_error": float(max(all_errs)),
        "base_market_params": asdict(base_params),
        "exp1_ladder": exp1,
        "exp2_latency_cliff": exp2,
        "exp3_basis_breakdown": exp3,
        "exp4_tx_cost_frontier": exp4,
        "exp5_deribit_replay": exp5,
    }
