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
