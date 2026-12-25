"""Integration tests for all 5 CRN experiments and P&L conservation across 100% of paths."""

from __future__ import annotations

from pathlib import Path

from xasset_mm.calibrate import load_deribit_snapshot
from xasset_mm.experiments import run_all_experiments
from xasset_mm.policies import POLICY_NAMES


def test_all_five_experiments_smoke_and_conservation() -> None:
    """Run all 5 experiments with small N=8 and verify structure & <1e-12 conservation."""
    snap = load_deribit_snapshot(Path("data/deribit_btc_eth_trades.json"))
    res = run_all_experiments(snap, n_paths=8)

    assert res["global_max_conservation_error"] < 1e-12
    assert set(res["exp1_ladder"]["policies"].keys()) == set(POLICY_NAMES)
    assert len(res["exp2_latency_cliff"]["sweep"]) == 6
    assert len(res["exp3_basis_breakdown"]["regimes"]) == 5
    assert len(res["exp4_tx_cost_frontier"]["sweep"]) == 6
    assert set(res["exp5_deribit_replay"]["replay_policies"].keys()) == set(POLICY_NAMES)

    for pdata in res["exp1_ladder"]["policies"].values():
        assert pdata["pct_paths_conserved_1e12"] == 100.0


def test_run_crn_panel_parallel_matches_sequential_bit_for_bit() -> None:
    """Parallel ProcessPoolExecutor aggregation matches sequential execution identically."""
    from concurrent.futures import ProcessPoolExecutor

    from xasset_mm.experiments import run_crn_panel
    from xasset_mm.types import MarketParams

    params = MarketParams(horizon_s=15.0, dt=0.25)
    seq = run_crn_panel(params, POLICY_NAMES, n_paths=16, base_seed=777, executor=None)
    with ProcessPoolExecutor(max_workers=2) as ex:
        par = run_crn_panel(params, POLICY_NAMES, n_paths=16, base_seed=777, executor=ex)
    assert seq == par


def test_sniping_loss_share_non_negative_under_favorable_selection() -> None:
    """Positive adverse_selection (favorable markout) must yield 0.0 sniping loss share."""
    from xasset_mm.experiments import aggregate_summaries
    from xasset_mm.types import PathSummary

    s = PathSummary(
        policy="test",
        seed=0,
        total_pnl=15.0,
        spread_capture=10.0,
        adverse_selection=+5.0,
        follower_mtm=0.0,
        leader_hedge_pnl=0.0,
        leader_tx_costs=0.0,
        basis_residual=0.0,
        conservation_error=0.0,
        n_noise_fills=10,
        n_sniper_fills=0,
        n_hedge_trades=0,
        follower_turnover_usd=10000.0,
        leader_turnover_usd=0.0,
        max_abs_follower_usd=1000.0,
        final_follower_usd=0.0,
        final_leader_usd=0.0,
        mean_half_spread_bps=3.0,
        final_beta_hat=1.0,
        beta_rmse=0.0,
    )
    agg = aggregate_summaries([s])
    assert agg["sniping_loss_share"] == 0.0
