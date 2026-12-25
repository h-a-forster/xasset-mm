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


def test_replay_real_tape_ignores_future_calibration() -> None:
    """Real-tape replay policy actions must be bit-identical regardless of full-window cal."""
    from pathlib import Path

    from xasset_mm.calibrate import calibrate_from_snapshot, load_deribit_snapshot, replay_real_tape

    snap = load_deribit_snapshot(Path("data/deribit_btc_eth_trades.json"))
    # Take first 10 minutes as prefix tape
    cutoff_ms = snap["start_ts_ms"] + 600_000
    prefix_snap = {
        **snap,
        "end_ts_ms": cutoff_ms,
        "duration_s": 600.0,
        "leader_trades": [tr for tr in snap["leader_trades"] if tr["ts"] <= cutoff_ms],
        "follower_trades": [tr for tr in snap["follower_trades"] if tr["ts"] <= cutoff_ms],
    }

    # Build two wildly different full-window calibrations from future perturbations
    cal_orig = calibrate_from_snapshot(snap)
    half_ts = int(0.5 * (snap["start_ts_ms"] + snap["end_ts_ms"]))
    snap_future_pert = {
        **snap,
        "leader_trades": [
            {**tr, "p": tr["p"] * (1.25 if tr["ts"] > half_ts else 1.0)}
            for tr in snap["leader_trades"]
        ],
        "follower_trades": [
            {**tr, "p": tr["p"] * (0.75 if tr["ts"] > half_ts else 1.0)}
            for tr in snap["follower_trades"]
        ],
    }
    cal_pert = calibrate_from_snapshot(snap_future_pert)
    assert abs(cal_orig.hy_beta - cal_pert.hy_beta) > 0.5

    res_a = replay_real_tape(prefix_snap, cal_orig, dt=0.5, seed=99)
    res_b = replay_real_tape(prefix_snap, cal_pert, dt=0.5, seed=99)

    for pname in POLICY_NAMES:
        a, b = res_a[pname], res_b[pname]
        assert a.total_pnl == b.total_pnl, f"Future calibration leaked into {pname} total_pnl"
        assert a.spread_capture == b.spread_capture
        assert a.adverse_selection == b.adverse_selection
        assert a.n_noise_fills == b.n_noise_fills
        assert a.n_sniper_fills == b.n_sniper_fills
        assert a.n_hedge_trades == b.n_hedge_trades
        assert a.final_beta_hat == b.final_beta_hat


def test_replay_real_tape_sniper_requires_matching_leader_direction() -> None:
    """A downward BTC move must NOT trigger an ETH ask snipe on real-tape replay."""
    from xasset_mm.calibrate import calibrate_from_snapshot, replay_real_tape

    # Construct 30s synthetic tape at 0.5s steps: BTC drops -2 bps at t=10s (passes |ret| >= 1bp,
    # too small to cross bid) while ETH jumps +30 bps at t=11s (must NOT trigger an ask snipe).
    base_ms = 1_700_000_000_000
    btc_trades = []
    eth_trades = []
    for i in range(61):
        ts = base_ms + i * 500
        btc_p = 45000.0 * (0.9998 if i >= 20 else 1.0)
        eth_p = 1500.0 * (1.0030 if i >= 22 else 1.0)
        btc_trades.append({"ts": ts, "p": btc_p, "a": 1.0, "d": "s"})
        eth_trades.append({"ts": ts, "p": eth_p, "a": 1.0, "d": "b"})

    snap = {
        "leader_instrument": "BTC-PERPETUAL",
        "follower_instrument": "ETH-PERPETUAL",
        "start_ts_ms": base_ms,
        "end_ts_ms": base_ms + 30_000,
        "duration_s": 30.0,
        "leader_trades": btc_trades,
        "follower_trades": eth_trades,
    }
    cal = calibrate_from_snapshot(snap)
    res = replay_real_tape(snap, cal, dt=0.5, latency_gap_ms=40.0, seed=1)
    assert res["naive-follower"].n_sniper_fills == 0


def test_replay_real_tape_future_shock_cannot_trigger_past_snipes() -> None:
    """Perturbing ETH prices strictly after t0 must NEVER retroactively trigger snipes at t < t0."""
    from xasset_mm.calibrate import calibrate_from_snapshot, replay_real_tape

    base_ms = 1_700_000_000_000
    btc_a, eth_a = [], []
    btc_b, eth_b = [], []
    for i in range(61):
        ts = base_ms + i * 500
        # Mild +1.5 bps BTC tick at step 38 (t = 19.0s) — too small to clear 3 bps half-spread + 1.5 bps cost
        btc_p = 45000.0 * (1.00015 if i >= 38 else 1.0)
        eth_p_a = 1500.0
        # Tape B has a massive +5% ETH shock strictly in the future at step 42 (t = 21.0s)
        eth_p_b = 1500.0 * (1.05 if i >= 42 else 1.0)
        btc_a.append({"ts": ts, "p": btc_p, "a": 1.0, "d": "b"})
        eth_a.append({"ts": ts, "p": eth_p_a, "a": 1.0, "d": "b"})
        btc_b.append({"ts": ts, "p": btc_p, "a": 1.0, "d": "b"})
        eth_b.append({"ts": ts, "p": eth_p_b, "a": 1.0, "d": "b"})

    snap_a = {
        "leader_instrument": "BTC-PERPETUAL",
        "follower_instrument": "ETH-PERPETUAL",
        "start_ts_ms": base_ms,
        "end_ts_ms": base_ms + 30_000,
        "duration_s": 30.0,
        "leader_trades": btc_a,
        "follower_trades": eth_a,
    }
    snap_b = {**snap_a, "leader_trades": btc_b, "follower_trades": eth_b}
    cal = calibrate_from_snapshot(snap_a)
    res_a = replay_real_tape(snap_a, cal, dt=0.5, latency_gap_ms=40.0, seed=7)
    res_b = replay_real_tape(snap_b, cal, dt=0.5, latency_gap_ms=40.0, seed=7)

    for pname in POLICY_NAMES:
        assert res_a[pname].n_sniper_fills == 0
        assert res_b[pname].n_sniper_fills == 0, f"Future ETH shock leaked into past snipe for {pname}"
