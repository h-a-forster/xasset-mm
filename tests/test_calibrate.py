"""Unit tests for Hayashi-Yoshida estimator, lead-lag CCF, and Deribit tape replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xasset_mm.calibrate import (
    calibrate_from_snapshot,
    compute_ccf,
    hayashi_yoshida_correlation,
    hayashi_yoshida_covariance,
    load_deribit_snapshot,
    replay_real_tape,
)


def _brute_force_hy(
    t_l: np.ndarray,
    log_l: np.ndarray,
    t_f: np.ndarray,
    log_f: np.ndarray,
    theta_s: float = 0.0,
) -> float:
    rl = np.diff(log_l)
    rf = np.diff(log_f)
    total = 0.0
    for i in range(len(rl)):
        a, b = t_l[i] + theta_s, t_l[i + 1] + theta_s
        for j in range(len(rf)):
            c, d = t_f[j], t_f[j + 1]
            if max(a, c) < min(b, d):
                total += rl[i] * rf[j]
    return float(total)


def test_hayashi_yoshida_matches_bruteforce_asynchronous() -> None:
    """Vectorized O((M+K) log K) HY matches exact O(MK) double-sum definition to 1e-14."""
    rng = np.random.default_rng(101)
    t_l = np.cumsum(rng.exponential(0.3, size=80))
    t_f = np.cumsum(rng.exponential(0.7, size=45))
    log_l = np.cumsum(rng.normal(0.0, 0.001, size=80))
    log_f = np.cumsum(rng.normal(0.0, 0.001, size=45))

    for theta in (-1.5, -0.25, 0.0, 0.5, 2.0):
        fast = hayashi_yoshida_covariance(t_l, log_l, t_f, log_f, theta_s=theta)
        ref = _brute_force_hy(t_l, log_l, t_f, log_f, theta_s=theta)
        assert fast == pytest.approx(ref, abs=1e-14, rel=1e-12)


def test_hayashi_yoshida_handles_duplicate_timestamps_and_boundary_ties() -> None:
    """HY matches brute-force overlap sum on identical grids, boundary ties, and duplicates."""
    # Boundary-touching identical grids
    t_same = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ll = np.array([0.0, 0.01, -0.02, 0.03, 0.01])
    lf = np.array([0.0, 0.02, -0.01, 0.04, 0.02])
    for th in (-1.0, 0.0, 1.0):
        assert hayashi_yoshida_covariance(t_same, ll, t_same, lf, theta_s=th) == pytest.approx(
            _brute_force_hy(t_same, ll, t_same, lf, theta_s=th), abs=1e-15
        )

    # Duplicate timestamps producing zero-length intervals (1.0, 1.0]
    t_dup = np.array([0.0, 1.0, 1.0, 2.0])
    log_dup = np.array([0.0, 0.01, 0.05, 0.06])
    t_wide = np.array([0.0, 2.0])
    log_wide = np.array([0.0, 0.02])
    assert hayashi_yoshida_covariance(t_dup, log_dup, t_wide, log_wide, 0.0) == pytest.approx(
        _brute_force_hy(t_dup, log_dup, t_wide, log_wide, 0.0), abs=1e-15
    )
    assert hayashi_yoshida_covariance(t_wide, log_wide, t_dup, log_dup, 0.0) == pytest.approx(
        _brute_force_hy(t_wide, log_wide, t_dup, log_dup, 0.0), abs=1e-15
    )

    # Decreasing timestamps must raise ValueError instead of silently corrupting searchsorted
    with pytest.raises(ValueError, match="non-decreasing"):
        hayashi_yoshida_covariance(np.array([0.0, 2.0, 1.0]), np.zeros(3), t_wide, log_wide, 0.0)


def test_collapse_same_timestamp_trades_sorts_unsorted_input() -> None:
    """collapse_same_timestamp_trades returns strictly increasing timestamps and exact VWAP."""
    from xasset_mm.calibrate import collapse_same_timestamp_trades

    trades = [
        {"ts": 2000, "p": 100.0, "a": 1.0},
        {"ts": 1000, "p": 99.0, "a": 2.0},
        {"ts": 2000, "p": 103.0, "a": 3.0},
    ]
    ts, px = collapse_same_timestamp_trades(trades)
    assert np.all(np.diff(ts) > 0)
    assert ts.tolist() == pytest.approx([1.0, 2.0])
    assert px.tolist() == pytest.approx([99.0, (100.0 * 1.0 + 103.0 * 3.0) / 4.0])


def test_dimson_beta_matches_multivariate_ols() -> None:
    """dimson_beta_5s equals the exact multivariate OLS sum of lag-0..5 coefficients."""
    from xasset_mm.calibrate import build_causal_grid, collapse_same_timestamp_trades

    snap = load_deribit_snapshot(Path("data/deribit_btc_eth_trades.json"))
    cal = calibrate_from_snapshot(snap)
    t_l, p_l = collapse_same_timestamp_trades(snap["leader_trades"])
    t_f, p_f = collapse_same_timestamp_trades(snap["follower_trades"])
    _, gl, gf = build_causal_grid(t_l, p_l, t_f, p_f, 1.0)
    rl = np.diff(np.log(gl))
    rf = np.diff(np.log(gf))

    k_max = 5
    y = rf[k_max:]
    x = np.column_stack([np.ones(len(y))] + [rl[k_max - k : len(rl) - k] for k in range(k_max + 1)])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    assert cal.dimson_beta_5s == pytest.approx(float(coef[1:].sum()), abs=1e-12)


def test_lead_lag_hy_and_ccf_recover_true_positive_lag() -> None:
    """When follower lags leader by +1.0s, both CCF(tau) and HY U(theta) peak at +1.0s."""
    rng = np.random.default_rng(7)
    dt = 0.25
    n = 2000
    r_l = rng.normal(0.0, 0.001, size=n)
    # Shift follower by +4 steps (+1.0s)
    r_f = np.zeros(n)
    r_f[4:] = 0.9 * r_l[:-4] + rng.normal(0.0, 0.0003, size=n - 4)

    lags, vals = compute_ccf(r_l, r_f, dt, max_lag_s=3.0)
    peak_lag = lags[int(np.argmax(vals))]
    assert peak_lag == pytest.approx(1.0, abs=1e-9)

    t = np.arange(n + 1, dtype=np.float64) * dt
    log_l = np.concatenate([[0.0], np.cumsum(r_l)])
    log_f = np.concatenate([[0.0], np.cumsum(r_f)])
    thetas = [0.0, 0.5, 1.0, 1.5, 2.0]
    corrs = [hayashi_yoshida_correlation(t, log_l, t, log_f, theta_s=th)[1] for th in thetas]
    assert thetas[int(np.argmax(corrs))] == 1.0


def test_saved_deribit_snapshot_calibration_and_replay_conservation() -> None:
    """Real Deribit BTC/ETH snapshot calibrates cleanly and replays with <1e-12 conservation."""
    snap_path = Path("data/deribit_btc_eth_trades.json")
    assert snap_path.exists(), "Real Deribit snapshot must exist in data/"
    snap = load_deribit_snapshot(snap_path)
    cal = calibrate_from_snapshot(snap)

    assert cal.n_leader_trades > 100
    assert cal.n_follower_trades > 50
    assert 0.2 < cal.hy_correlation < 1.0
    assert 0.2 < cal.hy_beta < 2.5
    assert cal.ccf_asymmetry_pos_minus_neg > 0.0

    replay = replay_real_tape(snap, cal, dt=0.5, latency_gap_ms=5.0, leader_fee_bps=2.0)
    assert len(replay) == 5
    for pname, summary in replay.items():
        assert summary.conservation_error < 1e-12, f"{pname} conservation violated on real tape"
