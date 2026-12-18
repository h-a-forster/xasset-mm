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
