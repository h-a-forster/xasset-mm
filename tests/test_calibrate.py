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


def test_hayashi_yoshida_correlation_duplicates_and_edge_cases() -> None:
    """HY correlation yields 1.0 on self with duplicate timestamps and guards NaN/short/constant inputs."""
    t_dup = np.array([0.0, 1.0, 1.0, 2.0])
    log_dup = np.array([0.0, 0.01, 0.05, 0.06])
    _, corr, var_l, var_f = hayashi_yoshida_correlation(t_dup, log_dup, t_dup, log_dup, 0.0)
    assert corr == pytest.approx(1.0, abs=1e-12)
    assert var_l == pytest.approx(var_f, abs=1e-15)

    # Constant prices and 1-element arrays yield 0.0 cleanly
    assert hayashi_yoshida_correlation(
        np.array([0.0, 1.0, 2.0]), np.zeros(3), np.array([0.0, 1.0, 2.0]), np.zeros(3)
    )[1] == 0.0
    assert hayashi_yoshida_correlation(
        np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([1.0])
    ) == (0.0, 0.0, 0.0, 0.0)

    # NaN timestamps/log-prices and mismatched lengths raise ValueError
    with pytest.raises(ValueError):
        hayashi_yoshida_covariance(np.array([0.0, np.nan, 2.0]), np.zeros(3), t_dup, log_dup)
    with pytest.raises(ValueError):
        hayashi_yoshida_correlation(t_dup, np.array([0.0, np.nan, 0.05, 0.06]), t_dup, log_dup)
    with pytest.raises(ValueError):
        hayashi_yoshida_covariance(t_dup[:3], log_dup, t_dup, log_dup)


def test_hayashi_yoshida_and_causal_grid_epoch_precision() -> None:
    """Unix-epoch float64 timestamps match exact zero-based HY and build_causal_grid on non-dyadic steps."""
    from xasset_mm.calibrate import build_causal_grid

    t0_ms = 1_770_000_000_000
    rng = np.random.default_rng(7)
    t_int = np.arange(300) * 100
    t_zero = t_int / 1000.0
    t_epoch = (t0_ms + t_int) / 1000.0
    ll = np.cumsum(rng.normal(0.0, 0.001, 300))
    lf = np.cumsum(rng.normal(0.0, 0.001, 300))
    for th in (-0.3, -0.1, 0.0, 0.1, 0.2, 0.3):
        c_zero = hayashi_yoshida_covariance(t_zero, ll, t_zero, lf, theta_s=th)
        c_epoch = hayashi_yoshida_covariance(t_epoch, ll, t_epoch, lf, theta_s=th)
        assert c_epoch == pytest.approx(c_zero, abs=1e-15)

    for off in range(25):
        ts = (t0_ms + off + np.arange(50) * 100) / 1000.0
        px = np.arange(50, dtype=np.float64) + 100.0
        gt, gl, gf = build_causal_grid(ts, px, ts, px, 0.1)
        assert len(gt) == 50
        assert np.array_equal(gl, px)
        assert np.array_equal(gf, px)


def test_compute_ccf_short_series_and_nan_guards() -> None:
    """compute_ccf never fabricates +1.0 on short series and rejects NaN inputs."""
    r = np.array([0.001, -0.002, 0.0015, -0.0005, 0.002, -0.001])
    lags, vals = compute_ccf(r, r, dt=0.25, max_lag_s=5.0)
    # Out-of-range lags (|k| >= len(r)) must be 0.0, never +1.0 from min(1.0, nan)
    for lag, val in zip(lags, vals, strict=True):
        if abs(lag) >= len(r) * 0.25 - 1e-9:
            assert val == 0.0

    with pytest.raises(ValueError):
        compute_ccf(np.array([0.0, np.nan, 0.1]), np.array([0.0, 0.1, 0.2]), dt=0.25)


def test_malformed_tape_and_disjoint_window_guards() -> None:
    """Malformed prices/sizes, empty tapes, disjoint windows, and invalid dt raise ValueError."""
    from xasset_mm.calibrate import build_causal_grid, collapse_same_timestamp_trades

    with pytest.raises(ValueError):
        collapse_same_timestamp_trades([{"ts": 1000, "p": float("nan"), "a": 1.0}])
    with pytest.raises(ValueError):
        collapse_same_timestamp_trades([{"ts": 1000, "p": 100.0, "a": float("nan")}])
    with pytest.raises(ValueError):
        collapse_same_timestamp_trades([{"ts": 1000, "p": -5.0, "a": 1.0}])
    with pytest.raises(ValueError):
        collapse_same_timestamp_trades([{"ts": 1000, "p": 100.0, "a": 0.0}])

    # Disjoint windows
    t1 = np.linspace(0.0, 10.0, 30)
    t2 = np.linspace(20.0, 30.0, 30)
    p = np.full(30, 100.0)
    with pytest.raises(ValueError, match="no positive overlap"):
        build_causal_grid(t1, p, t2, p, 0.5)
    with pytest.raises(ValueError, match="dt must be finite"):
        build_causal_grid(t1, p, t1, p, 0.0)

    disjoint_snap = {
        "start_ts_ms": 0,
        "end_ts_ms": 30_000,
        "leader_trades": [{"ts": int(t * 1000), "p": 45000.0, "a": 1.0, "d": "b"} for t in t1],
        "follower_trades": [{"ts": int(t * 1000), "p": 1500.0, "a": 1.0, "d": "b"} for t in t2],
    }
    with pytest.raises(ValueError, match="no positive overlap"):
        calibrate_from_snapshot(disjoint_snap)


def test_replay_real_tape_flow_intensity_dt_invariance() -> None:
    """Uninformed fill count on a steady tape remains consistent across dt=0.25s vs dt=0.5s."""
    base_ms = 1_700_000_000_000
    btc_trades = [{"ts": base_ms + i * 250, "p": 45000.0, "a": 1.0, "d": "b"} for i in range(241)]
    eth_trades = [
        {"ts": base_ms + i * 250, "p": 1500.0, "a": 1.0, "d": "b" if i % 2 == 0 else "s"}
        for i in range(241)
    ]
    snap = {
        "leader_instrument": "BTC-PERPETUAL",
        "follower_instrument": "ETH-PERPETUAL",
        "start_ts_ms": base_ms,
        "end_ts_ms": base_ms + 60_000,
        "duration_s": 60.0,
        "leader_trades": btc_trades,
        "follower_trades": eth_trades,
    }
    cal = calibrate_from_snapshot(snap)
    res_250 = replay_real_tape(snap, cal, dt=0.25, seed=42)["naive-follower"]
    res_500 = replay_real_tape(snap, cal, dt=0.50, seed=42)["naive-follower"]
    ratio = res_500.n_noise_fills / max(res_250.n_noise_fills, 1)
    assert 0.65 < ratio < 1.45, f"dt-invariance broken: dt=0.25 -> {res_250.n_noise_fills}, dt=0.50 -> {res_500.n_noise_fills}"


def test_fetch_instrument_trades_boundary_pagination_and_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pagination retains trades sharing oldest_ts across pages and raises on API error payloads."""
    import json

    from xasset_mm.calibrate import fetch_instrument_trades

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    pages = [
        {
            "result": {
                "has_more": True,
                "trades": [
                    {"trade_id": "t3", "timestamp": 2000, "price": 102.0, "amount": 1.0, "direction": "buy"},
                    {"trade_id": "t2", "timestamp": 1500, "price": 101.0, "amount": 1.0, "direction": "sell"},
                ],
            }
        },
        {
            "result": {
                "has_more": False,
                "trades": [
                    {"trade_id": "t2", "timestamp": 1500, "price": 101.0, "amount": 1.0, "direction": "sell"},
                    {"trade_id": "t1", "timestamp": 1500, "price": 100.5, "amount": 2.0, "direction": "buy"},
                ],
            }
        },
    ]
    cursors: list[str] = []

    def _fake_urlopen(req: object, timeout: float = 15.0) -> _FakeResp:
        cursors.append(getattr(req, "full_url", ""))
        return _FakeResp(pages.pop(0))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = fetch_instrument_trades("BTC-PERPETUAL", 1000, 3000, pause_s=0.0)
    assert len(out) == 3
    assert "end_timestamp=1500" in cursors[1]

    def _fake_err(req: object, timeout: float = 15.0) -> _FakeResp:
        return _FakeResp({"error": {"code": 10028, "message": "too_many_requests"}})

    monkeypatch.setattr("urllib.request.urlopen", _fake_err)
    with pytest.raises(RuntimeError, match="Deribit API error"):
        fetch_instrument_trades("BTC-PERPETUAL", 1000, 3000, pause_s=0.0)
