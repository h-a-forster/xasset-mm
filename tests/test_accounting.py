"""Unit tests for exact multi-asset P&L conservation (<1e-12 via math.fsum)."""

from __future__ import annotations

import numpy as np
import pytest

from xasset_mm.accounting import MultiAssetLedger
from xasset_mm.policies import POLICY_NAMES
from xasset_mm.simulator import simulate_path
from xasset_mm.types import FillEvent, MarketParams


def test_ledger_single_sniper_fill_and_convergence() -> None:
    """Verify sniper markout cancels out of basis residual when follower converges to F*."""
    ledger = MultiAssetLedger()
    # At t=0: F0=100, F0*=102 (leader already jumped), sniper lifts ask at 100.10 (side=-1)
    fills = [
        FillEvent(
            step=0,
            side=-1,
            qty=1.0,
            exec_price=100.10,
            follower_mid_at_fill=100.0,
            fundamental_at_fill=102.0,
            fee=0.0,
            is_sniper=True,
        )
    ]
    ledger.record_step(
        follower_mid_t=100.0,
        leader_mid_t=1000.0,
        follower_mid_next=102.0,
        leader_mid_next=1000.0,
        fills=fills,
        delta_q_leader=0.0,
        leader_tx_cost=0.0,
        beta_ref=1.0,
    )
    summary = ledger.summarize(
        policy="test",
        seed=0,
        final_follower_mid=102.0,
        final_leader_mid=1000.0,
        mean_half_spread_bps=10.0,
        final_beta_hat=1.0,
        beta_rmse=0.0,
    )
    assert summary.total_pnl == pytest.approx(-1.90, abs=1e-12)
    assert summary.spread_capture == pytest.approx(0.10, abs=1e-12)
    assert summary.adverse_selection == pytest.approx(-2.00, abs=1e-12)
    assert summary.follower_mtm == pytest.approx(0.0, abs=1e-12)
    assert summary.basis_residual == pytest.approx(0.0, abs=1e-12)
    assert summary.conservation_error < 1e-12


def test_ledger_perfect_beta_hedge_cancels_systematic_mtm() -> None:
    """When q_L * L = -beta * q_F * F, follower systematic MTM + leader hedge P&L == 0."""
    ledger = MultiAssetLedger()
    # Buy 10 follower at 100 ($1000 long), cross-hedge with -0.025 leader at 40000 (-$1000 short)
    fills = [
        FillEvent(
            step=0,
            side=+1,
            qty=10.0,
            exec_price=100.0,
            follower_mid_at_fill=100.0,
            fundamental_at_fill=100.0,
            fee=0.0,
            is_sniper=False,
        )
    ]
    ledger.record_step(
        follower_mid_t=100.0,
        leader_mid_t=40000.0,
        follower_mid_next=101.0,  # +1% systematic move
        leader_mid_next=40400.0,  # +1% leader move
        fills=fills,
        delta_q_leader=-0.025,
        leader_tx_cost=0.20,
        beta_ref=1.0,
    )
    summary = ledger.summarize(
        policy="test",
        seed=0,
        final_follower_mid=101.0,
        final_leader_mid=40400.0,
        mean_half_spread_bps=0.0,
        final_beta_hat=1.0,
        beta_rmse=0.0,
    )
    assert summary.follower_mtm == pytest.approx(10.0, abs=1e-12)
    assert summary.leader_hedge_pnl == pytest.approx(-10.0, abs=1e-12)
    assert summary.basis_residual == pytest.approx(0.0, abs=1e-12)
    assert summary.leader_tx_costs == pytest.approx(-0.20, abs=1e-12)
    assert summary.total_pnl == pytest.approx(-0.20, abs=1e-12)
    assert summary.conservation_error < 1e-12


def test_ledger_randomized_stress_conservation() -> None:
    """Randomized 500-step multi-asset fills, sniper events, hedges, and fees conserve <1e-12."""
    rng = np.random.default_rng(12345)
    ledger = MultiAssetLedger()
    f_px = 1500.0
    l_px = 45000.0

    for t in range(500):
        f_next = f_px * float(np.exp(rng.normal(0.0, 0.001)))
        l_next = l_px * float(np.exp(rng.normal(0.0, 0.0008)))
        f_star = f_px * float(np.exp(rng.normal(0.0, 0.0015)))
        fills: list[FillEvent] = []
        if rng.random() < 0.35:
            side = 1 if rng.random() < 0.5 else -1
            px = f_px * (1.0 - side * rng.uniform(0.0001, 0.0008))
            fills.append(
                FillEvent(
                    step=t,
                    side=side,
                    qty=float(rng.uniform(0.2, 2.0)),
                    exec_price=px,
                    follower_mid_at_fill=f_px,
                    fundamental_at_fill=f_star,
                    fee=float(rng.uniform(0.0, 0.15)),
                    is_sniper=bool(rng.random() < 0.25),
                )
            )
        dq_l = float(rng.normal(0.0, 0.05)) if rng.random() < 0.4 else 0.0
        tx = abs(dq_l) * l_px * 2.5e-4
        ledger.record_step(
            follower_mid_t=f_px,
            leader_mid_t=l_px,
            follower_mid_next=f_next,
            leader_mid_next=l_next,
            fills=fills,
            delta_q_leader=dq_l,
            leader_tx_cost=tx,
            beta_ref=float(rng.uniform(0.6, 1.4)),
        )
        f_px, l_px = f_next, l_next

    summary = ledger.summarize(
        policy="stress",
        seed=12345,
        final_follower_mid=f_px,
        final_leader_mid=l_px,
        mean_half_spread_bps=3.0,
        final_beta_hat=1.0,
        beta_rmse=0.0,
    )
    assert summary.conservation_error < 1e-12


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_simulated_paths_conserve_pnl_exact(policy_name: str) -> None:
    """Every policy satisfies <1e-12 exact P&L conservation across simulated paths."""
    params = MarketParams(horizon_s=120.0, dt=0.25)
    for seed in range(5):
        summary = simulate_path(params, policy_name, seed=900 + seed)
        assert summary.conservation_error < 1e-12


@pytest.mark.parametrize(
    "label,params",
    [
        ("zero_fills", MarketParams(horizon_s=30.0, noise_arrival_rate=0.0, sniper_arrival_prob=0.0)),
        ("large_basis_jump", MarketParams(horizon_s=60.0, basis_jump_intensity=0.2, basis_jump_std=0.02)),
        ("rho_zero", MarketParams(horizon_s=60.0, rho=0.0)),
        ("rho_099", MarketParams(horizon_s=60.0, rho=0.99)),
        ("high_tx_20bps", MarketParams(horizon_s=60.0, leader_fee_bps=20.0)),
        ("maker_fee_2bps", MarketParams(horizon_s=60.0, follower_maker_fee_bps=2.0)),
    ],
)
def test_adversarial_edge_cases_conserve_pnl_exact(label: str, params: MarketParams) -> None:
    """Exact 6-bucket conservation (<1e-12) holds across extreme adversarial market regimes."""
    for policy_name in POLICY_NAMES:
        summary = simulate_path(params, policy_name, seed=31415)
        assert summary.conservation_error < 1e-12, f"{label}/{policy_name} violated conservation"
        if label == "zero_fills":
            assert summary.total_pnl == 0.0
            assert summary.n_noise_fills == 0
            assert summary.n_sniper_fills == 0


def test_ledger_edge_cases_rebates_zero_final_price_and_guards() -> None:
    """Negative maker rebates, zero final prices, and standalone fees conserve; invalid inputs raise."""
    ledger = MultiAssetLedger()
    fills = [
        FillEvent(
            step=0,
            side=+1,
            qty=2.0,
            exec_price=100.0,
            follower_mid_at_fill=100.5,
            fundamental_at_fill=100.5,
            fee=-0.05,  # maker rebate
            is_sniper=False,
        )
    ]
    ledger.record_step(
        follower_mid_t=100.5,
        leader_mid_t=1000.0,
        follower_mid_next=0.0,
        leader_mid_next=0.0,
        fills=fills,
        delta_q_leader=0.0,
        leader_tx_cost=0.10,  # fee with zero qty must still be accounted
        beta_ref=1.0,
    )
    summary = ledger.summarize(
        policy="rebate_zero_px",
        seed=0,
        final_follower_mid=0.0,
        final_leader_mid=0.0,
        mean_half_spread_bps=5.0,
        final_beta_hat=1.0,
        beta_rmse=0.0,
    )
    assert summary.leader_tx_costs == pytest.approx(-0.10, abs=1e-12)
    assert summary.conservation_error < 1e-12

    with pytest.raises(ValueError, match="zero inventory"):
        MultiAssetLedger(q_follower=1.0)
    with pytest.raises(ValueError, match="Non-finite"):
        ledger.record_step(
            follower_mid_t=float("nan"),
            leader_mid_t=1000.0,
            follower_mid_next=100.0,
            leader_mid_next=1000.0,
            fills=[],
            delta_q_leader=0.0,
            leader_tx_cost=0.0,
            beta_ref=1.0,
        )
