"""Strict causality tests: future price/jump perturbations must have ZERO effect on past quotes."""

from __future__ import annotations

import pytest

from xasset_mm.policies import POLICY_NAMES, make_policy
from xasset_mm.simulator import MarketTrajectory, generate_market_trajectory, simulate_on_trajectory
from xasset_mm.types import MarketParams, PolicyConfig


@pytest.mark.parametrize("policy_name", POLICY_NAMES)
def test_strict_causality_prefix_invariance(policy_name: str) -> None:
    """Perturbing all prices, fundamentals, and random draws after t0 leaves t <= t0 bit-identical."""
    params = MarketParams(horizon_s=60.0, dt=0.25)
    t0 = 100
    base_traj = generate_market_trajectory(params, seed=2026)

    # Construct a perturbed trajectory identical for all t <= t0 and wildly altered for t > t0
    l_pert = base_traj.leader_mid.copy()
    f_pert = base_traj.follower_mid.copy()
    f_star_pert = base_traj.follower_fundamental.copy()
    beta_pert = base_traj.beta_true.copy()
    l_pert[t0 + 1 :] *= 1.35
    f_pert[t0 + 1 :] *= 0.65
    f_star_pert[t0 + 1 :] *= 1.50
    beta_pert[t0 + 1 :] = 2.4

    u_bid_pert = base_traj.u_noise_bid.copy()
    u_ask_pert = base_traj.u_noise_ask.copy()
    u_snipe_pert = base_traj.u_sniper_active.copy()
    z_race_pert = base_traj.z_sniper_race.copy()
    u_bid_pert[t0 + 1 :] = 0.999
    u_ask_pert[t0 + 1 :] = 0.001
    u_snipe_pert[t0 + 1 :] = 0.0
    z_race_pert[t0 + 1 :] = -9.0

    pert_traj = MarketTrajectory(
        leader_mid=l_pert,
        follower_mid=f_pert,
        follower_fundamental=f_star_pert,
        beta_true=beta_pert,
        u_noise_bid=u_bid_pert,
        u_noise_ask=u_ask_pert,
        u_sniper_active=u_snipe_pert,
        z_sniper_race=z_race_pert,
    )

    _, quotes_base = simulate_on_trajectory(
        params,
        base_traj,
        make_policy(policy_name, PolicyConfig(name=policy_name)),
        seed=2026,
        record_quotes=True,
    )
    _, quotes_pert = simulate_on_trajectory(
        params,
        pert_traj,
        make_policy(policy_name, PolicyConfig(name=policy_name)),
        seed=2026,
        record_quotes=True,
    )

    # Bit-for-bit identity for every step t <= t0
    for t in range(t0 + 1):
        assert quotes_base[t] == quotes_pert[t], f"Causality violation at step {t} for {policy_name}"
