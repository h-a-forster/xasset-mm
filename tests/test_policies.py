"""Unit tests for the 5 strictly nested cross-asset policies."""

from __future__ import annotations

import pytest

from xasset_mm.policies import POLICY_NAMES, make_policy
from xasset_mm.types import Observation, PolicyConfig


def _obs(
    step: int = 1,
    leader_mid: float = 45000.0,
    follower_mid: float = 1500.0,
    q_follower: float = 0.0,
    q_leader: float = 0.0,
    leader_fee_bps: float = 2.0,
    latency_gap_ms: float = 5.0,
) -> Observation:
    return Observation(
        step=step,
        time_s=step * 0.25,
        dt=0.25,
        leader_mid=leader_mid,
        follower_mid=follower_mid,
        q_follower=q_follower,
        q_leader=q_leader,
        follower_lot_qty=1000.0 / 1500.0,
        leader_fee_bps=leader_fee_bps,
        latency_gap_ms=latency_gap_ms,
    )


def test_policy_factory_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown policy name"):
        make_policy("unknown-policy")


def test_naive_vs_as_inventory_skew_direction() -> None:
    """Long follower inventory shifts AS quotes downward; naive remains symmetric."""
    naive = make_policy("naive-follower")
    as_pol = make_policy("as-follower")
    naive.step(_obs(step=0))
    as_pol.step(_obs(step=0))

    q_naive = naive.step(_obs(step=1, q_follower=2.0))
    q_as = as_pol.step(_obs(step=1, q_follower=2.0))

    assert 0.5 * (q_naive.bid + q_naive.ask) == pytest.approx(1500.0, rel=1e-12)
    assert 0.5 * (q_as.bid + q_as.ask) < 1500.0
    assert not q_naive.reacts_to_leader
    assert not q_as.reacts_to_leader


def test_leader_fv_reacts_to_leader_jump_while_blind_does_not() -> None:
    """When leader jumps +40 bps while follower is flat, leader-fv shifts fair value up."""
    as_pol = make_policy("as-follower")
    lfv = make_policy("leader-fv")
    for s in range(5):
        as_pol.step(_obs(step=s))
        lfv.step(_obs(step=s))

    q_as = as_pol.step(_obs(step=5, leader_mid=45000.0 * 1.0040, follower_mid=1500.0))
    q_lfv = lfv.step(_obs(step=5, leader_mid=45000.0 * 1.0040, follower_mid=1500.0))

    assert q_as.fair_value == pytest.approx(1500.0)
    assert q_lfv.fair_value > 1503.0
    assert q_lfv.reacts_to_leader
    assert q_lfv.target_leader_qty == 0.0


def test_leader_xhedge_shorts_leader_when_long_follower() -> None:
    """Cross-hedging policy sets negative target leader qty when long follower."""
    xh = make_policy("leader-xhedge")
    xh.step(_obs(step=0))
    q = xh.step(_obs(step=1, q_follower=2.0))
    assert q.target_leader_qty < 0.0


def test_full_xdesk_latency_shield_and_inventory_cap() -> None:
    """full-xdesk widens spread as latency_gap_ms rises and enforces hard inventory cap."""
    desk_fast = make_policy("full-xdesk")
    desk_slow = make_policy("full-xdesk")
    desk_fast.step(_obs(step=0, latency_gap_ms=-5.0))
    desk_slow.step(_obs(step=0, latency_gap_ms=40.0))

    q_fast = desk_fast.step(_obs(step=1, latency_gap_ms=-5.0))
    q_slow = desk_slow.step(_obs(step=1, latency_gap_ms=40.0))
    assert (q_slow.ask - q_slow.bid) > (q_fast.ask - q_fast.bid)

    # Hard inventory cap disables bid when at +max_inventory_lots
    cfg = PolicyConfig(name="full-xdesk", max_inventory_lots=4.0)
    desk_cap = make_policy("full-xdesk", cfg)
    desk_cap.step(_obs(step=0))
    lot = 1000.0 / 1500.0
    q_long_cap = desk_cap.step(_obs(step=1, q_follower=4.0 * lot))
    assert not q_long_cap.bid_active
    assert q_long_cap.ask_active

    q_short_cap = desk_cap.step(_obs(step=2, q_follower=-4.0 * lot))
    assert q_short_cap.bid_active
    assert not q_short_cap.ask_active


def test_all_five_policy_names_valid() -> None:
    assert len(POLICY_NAMES) == 5
    for name in POLICY_NAMES:
        pol = make_policy(name)
        q = pol.step(_obs(step=0))
        assert q.ask > q.bid


def test_crn_alignment_preserved_with_basis_jumps() -> None:
    """Enabling basis jumps must not shift CRN noise/sniper streams relative to zero-jump paths."""
    import numpy as np

    from xasset_mm.simulator import generate_market_trajectory
    from xasset_mm.types import MarketParams

    p_clean = MarketParams(horizon_s=60.0, rho=0.85, basis_jump_intensity=0.0)
    p_shock = MarketParams(horizon_s=60.0, rho=0.85, basis_jump_intensity=0.035, basis_jump_std=0.0035)
    t_clean = generate_market_trajectory(p_clean, seed=30000)
    t_shock = generate_market_trajectory(p_shock, seed=30000)

    assert np.array_equal(t_clean.leader_mid, t_shock.leader_mid)
    assert np.array_equal(t_clean.u_noise_bid, t_shock.u_noise_bid)
    assert np.array_equal(t_clean.u_noise_ask, t_shock.u_noise_ask)
    assert np.array_equal(t_clean.u_sniper_active, t_shock.u_sniper_active)
    assert np.array_equal(t_clean.z_sniper_race, t_shock.z_sniper_race)


def test_sniper_catches_freshly_activated_stale_quote() -> None:
    """A policy cannot dodge snipers by toggling ask_active off then on inside the strike zone."""
    import numpy as np

    from xasset_mm.policies import BasePolicy
    from xasset_mm.simulator import MarketTrajectory, simulate_on_trajectory
    from xasset_mm.types import MarketParams, Quote

    class _TogglePolicy(BasePolicy):
        def step(self, obs: Observation) -> Quote:
            # Inactive at step 0, posts stale ask below fundamental at step 1
            return Quote(
                bid=99.0,
                ask=100.0,
                fair_value=100.0,
                target_leader_qty=0.0,
                reacts_to_leader=True,
                beta_hat=1.0,
                rho_hat=0.9,
                basis_hat=0.0,
                bid_active=False,
                ask_active=(obs.step == 1),
            )

    params = MarketParams(
        horizon_s=0.5,
        dt=0.25,
        sniper_arrival_prob=1.0,
        noise_arrival_rate=0.0,
        latency_gap_ms=-50.0,
    )
    traj = MarketTrajectory(
        leader_mid=np.array([1000.0, 1020.0, 1020.0]),
        follower_mid=np.array([100.0, 100.0, 102.0]),
        follower_fundamental=np.array([100.0, 102.0, 102.0]),
        beta_true=np.array([1.0, 1.0, 1.0]),
        u_noise_bid=np.array([0.99, 0.99]),
        u_noise_ask=np.array([0.99, 0.99]),
        u_sniper_active=np.array([0.0, 0.0]),
        z_sniper_race=np.array([10.0, 10.0]),
    )
    summary, _ = simulate_on_trajectory(
        params, traj, _TogglePolicy(PolicyConfig(name="toggle")), seed=0
    )
    assert summary.n_sniper_fills == 1


def test_pure_follower_basis_jump_no_false_cross_venue_sniping() -> None:
    """Pure follower-venue basis jumps (F* == F, no leader move) must NOT trigger cross-venue sniping."""
    from xasset_mm.simulator import simulate_path
    from xasset_mm.types import MarketParams

    params = MarketParams(
        horizon_s=60.0,
        dt=0.25,
        rho=0.0,
        sigma_leader=1e-12,
        jump_intensity=0.0,
        basis_jump_intensity=0.5,
        basis_jump_std=0.005,
        noise_arrival_rate=0.0,
        sniper_arrival_prob=1.0,
        latency_gap_ms=-50.0,
    )
    for pname in POLICY_NAMES:
        summary = simulate_path(params, pname, seed=42)
        assert summary.n_sniper_fills == 0, f"{pname} falsely sniped on pure follower basis jump"


def test_full_xdesk_uses_observation_latency_jitter() -> None:
    """FullXDeskPolicy latency shield responds to Observation.latency_jitter_ms instead of hardcoded 8ms."""
    desk_tight = make_policy("full-xdesk")
    desk_wide = make_policy("full-xdesk")
    o0_tight = Observation(0, 0.0, 0.25, 45000.0, 1500.0, 0.0, 0.0, 1000.0 / 1500.0, 2.0, 5.0, 1.0)
    o0_wide = Observation(0, 0.0, 0.25, 45000.0, 1500.0, 0.0, 0.0, 1000.0 / 1500.0, 2.0, 5.0, 20.0)
    desk_tight.step(o0_tight)
    desk_wide.step(o0_wide)

    q_tight = desk_tight.step(
        Observation(1, 0.25, 0.25, 45000.0, 1500.0, 0.0, 0.0, 1000.0 / 1500.0, 2.0, 5.0, 1.0)
    )
    q_wide = desk_wide.step(
        Observation(1, 0.25, 0.25, 45000.0, 1500.0, 0.0, 0.0, 1000.0 / 1500.0, 2.0, 5.0, 20.0)
    )
    # At delta=+5ms, Phi(5/1) ~ 1.0 > Phi(5/20) ~ 0.60 -> tighter jitter widens spread more
    assert (q_tight.ask - q_tight.bid) > (q_wide.ask - q_wide.bid)


def test_simulator_and_config_reject_invalid_quotes_and_params() -> None:
    """Invalid MarketParams, PolicyConfig, and crossed/NaN quotes fail loudly with ValueError."""
    from xasset_mm.policies import BasePolicy
    from xasset_mm.simulator import generate_market_trajectory, simulate_on_trajectory
    from xasset_mm.types import MarketParams, Quote

    with pytest.raises(ValueError):
        MarketParams(sigma_leader=0.0)
    with pytest.raises(ValueError):
        MarketParams(rho=1.5)
    with pytest.raises(ValueError):
        MarketParams(dt=-0.1)
    with pytest.raises(ValueError):
        PolicyConfig(name="full-xdesk", inv_horizon_s=-1.0)
    with pytest.raises(ValueError):
        PolicyConfig(name="full-xdesk", gamma_inv=0.0)

    class _CrossedPolicy(BasePolicy):
        def step(self, obs: Observation) -> Quote:
            return Quote(
                bid=obs.follower_mid * 1.01,
                ask=obs.follower_mid * 0.99,
                fair_value=obs.follower_mid,
                target_leader_qty=0.0,
                reacts_to_leader=False,
                beta_hat=1.0,
                rho_hat=0.8,
                basis_hat=0.0,
            )

    class _NanPolicy(BasePolicy):
        def step(self, obs: Observation) -> Quote:
            return Quote(
                bid=float("nan"),
                ask=obs.follower_mid * 1.01,
                fair_value=obs.follower_mid,
                target_leader_qty=0.0,
                reacts_to_leader=False,
                beta_hat=1.0,
                rho_hat=0.8,
                basis_hat=0.0,
            )

    params = MarketParams(horizon_s=2.0, dt=0.25)
    traj = generate_market_trajectory(params, seed=1)
    with pytest.raises(ValueError, match="Crossed or locked"):
        simulate_on_trajectory(params, traj, _CrossedPolicy(PolicyConfig(name="crossed")), seed=1)
    with pytest.raises(ValueError, match="Non-finite quote"):
        simulate_on_trajectory(params, traj, _NanPolicy(PolicyConfig(name="nan")), seed=1)


def test_crn_alignment_preserved_when_sweeping_jump_intensity() -> None:
    """Sweeping leader jump_intensity must not desynchronize noise/sniper CRN streams."""
    import numpy as np

    from xasset_mm.simulator import generate_market_trajectory
    from xasset_mm.types import MarketParams

    t0 = generate_market_trajectory(MarketParams(horizon_s=30.0, jump_intensity=0.0), seed=55)
    t1 = generate_market_trajectory(MarketParams(horizon_s=30.0, jump_intensity=0.2), seed=55)
    assert np.array_equal(t0.u_noise_bid, t1.u_noise_bid)
    assert np.array_equal(t0.u_noise_ask, t1.u_noise_ask)
    assert np.array_equal(t0.u_sniper_active, t1.u_sniper_active)
    assert np.array_equal(t0.z_sniper_race, t1.z_sniper_race)
