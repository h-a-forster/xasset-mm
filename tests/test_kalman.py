"""Unit tests for the strictly causal Joseph-form online cross-asset Kalman filter."""

from __future__ import annotations

import math

import numpy as np

from xasset_mm.kalman import OnlineCrossAssetKalman


def test_kalman_converges_to_true_static_beta() -> None:
    """Kalman filter recovers true beta from noisy cointegrated log-prices."""
    rng = np.random.default_rng(42)
    true_beta = 1.35
    dt = 0.25
    n = 1500
    x = np.cumsum(rng.normal(0.0, 0.0004, size=n))
    b = np.zeros(n)
    for t in range(1, n):
        b[t] = 0.995 * b[t - 1] + rng.normal(0.0, 0.0001)
    y = true_beta * x + b
    l_px = 45000.0 * np.exp(x)
    f_px = 1500.0 * np.exp(y)

    kf = OnlineCrossAssetKalman(beta_init=0.7)
    betas = []
    for t in range(n):
        snap = kf.update(float(l_px[t]), float(f_px[t]), dt)
        betas.append(snap.beta_hat)
        # Joseph-form covariance must remain symmetric positive semidefinite
        eigvals = np.linalg.eigvalsh(kf.P)
        assert np.all(eigvals >= -1e-14)
        assert np.allclose(kf.P, kf.P.T, atol=1e-14)

    assert abs(betas[-1] - true_beta) < 0.08


def test_kalman_tracks_time_varying_beta_shift() -> None:
    """Kalman filter adapts when true cross-asset beta shifts mid-session."""
    rng = np.random.default_rng(77)
    dt = 0.25
    n = 2000
    dx = rng.normal(0.0, 0.0005, size=n)
    x = np.cumsum(dx)
    beta_true = np.where(np.arange(n) < n // 2, 0.75, 1.45)
    dy = beta_true * dx + rng.normal(0.0, 0.00008, size=n)
    y = np.cumsum(dy)
    l_px = 40000.0 * np.exp(x)
    f_px = 1500.0 * np.exp(y)

    kf = OnlineCrossAssetKalman(beta_init=1.0, q_beta_per_s=2.0e-4)
    beta_first_half = []
    beta_second_half = []
    for t in range(n):
        snap = kf.update(float(l_px[t]), float(f_px[t]), dt)
        if t == n // 2 - 1:
            beta_first_half.append(snap.beta_hat)
        if t == n - 1:
            beta_second_half.append(snap.beta_hat)

    assert beta_second_half[0] > beta_first_half[0] + 0.35


def test_kalman_instantaneous_leader_jump_fair_value_response() -> None:
    """When leader jumps +30 bps while follower is stale, fair value immediately shifts."""
    kf = OnlineCrossAssetKalman(beta_init=1.0)
    l0, f0 = 50000.0, 2000.0
    for _ in range(10):
        kf.update(l0, f0, 0.25)

    # Leader jumps +30 bps while follower print has not moved yet
    snap = kf.update(l0 * math.exp(0.0030), f0, 0.25)
    fv_shift_bps = 1e4 * math.log(snap.fair_value / f0)
    assert fv_shift_bps > 25.0
    assert snap.leader_jump_z > 5.0


def test_kalman_absorbs_pure_basis_move_without_lag() -> None:
    """When follower moves +20 bps on its own (leader flat), fair value tracks immediately."""
    kf = OnlineCrossAssetKalman(beta_init=1.0)
    l0, f0 = 45000.0, 1500.0
    for _ in range(10):
        kf.update(l0, f0, 0.25)

    snap = kf.update(l0, f0 * math.exp(0.0020), 0.25)
    fv_shift_bps = 1e4 * math.log(snap.fair_value / f0)
    assert fv_shift_bps > 15.0, f"Kalman FV lagged pure +20bp basis move (shifted only {fv_shift_bps:.2f}bp)"


def test_kalman_fair_value_beats_blind_mid_on_lead_lag_trajectory() -> None:
    """Causal Kalman fair value must achieve strictly lower RMSE vs F* than blind F_mkt."""
    from xasset_mm.simulator import generate_market_trajectory
    from xasset_mm.types import MarketParams

    for rho in (0.30, 0.85):
        params = MarketParams(horizon_s=300.0, dt=0.25, rho=rho, beta_drift_vol=0.008)
        traj = generate_market_trajectory(params, seed=10000)
        kf = OnlineCrossAssetKalman(beta_init=1.0)
        fvs = np.array(
            [
                kf.update(float(traj.leader_mid[t]), float(traj.follower_mid[t]), params.dt).fair_value
                for t in range(params.n_steps)
            ],
            dtype=np.float64,
        )
        fstar = traj.follower_fundamental[:-1]
        fmkt = traj.follower_mid[:-1]
        rms_fv = float(np.sqrt(np.mean((1e4 * (fvs - fstar) / fstar) ** 2)))
        rms_mkt = float(np.sqrt(np.mean((1e4 * (fmkt - fstar) / fstar) ** 2)))
        assert rms_fv < rms_mkt, f"rho={rho}: Kalman FV RMSE {rms_fv:.2f}bp >= blind {rms_mkt:.2f}bp"


def test_kalman_q_alpha_bounded_and_psd_under_extreme_shock() -> None:
    """Covariance stays finite, symmetric PSD, and bounded under an extreme 20% crash."""
    kf = OnlineCrossAssetKalman(beta_init=1.0)
    l0, f0 = 45000.0, 1500.0
    for _ in range(10):
        kf.update(l0, f0, 0.25)
    # Extreme 20% crash in both leader and follower with 10% decoupling shock
    for step in range(40):
        l_px = l0 * (0.80 if step >= 1 else 1.0)
        f_px = f0 * (0.72 if step >= 2 else 1.0)
        snap = kf.update(l_px, f_px, 0.25)
        eigvals = np.linalg.eigvalsh(kf.P)
        assert np.all(np.isfinite(kf.P))
        assert np.all(eigvals >= -1e-14)
        assert np.allclose(kf.P, kf.P.T, atol=1e-14)
        assert kf.P[0, 0] < 1.0
        assert math.isfinite(snap.fair_value)


def test_kalman_real_deribit_beta_not_epps_collapsed() -> None:
    """Online Kalman beta on real Deribit 0.5s grid avoids severe Epps collapse."""
    from pathlib import Path

    from xasset_mm.calibrate import (
        build_causal_grid,
        collapse_same_timestamp_trades,
        load_deribit_snapshot,
    )

    snap = load_deribit_snapshot(Path("data/deribit_btc_eth_trades.json"))
    t_l, p_l = collapse_same_timestamp_trades(snap["leader_trades"])
    t_f, p_f = collapse_same_timestamp_trades(snap["follower_trades"])
    _, g_l, g_f = build_causal_grid(t_l, p_l, t_f, p_f, 0.5)

    kf = OnlineCrossAssetKalman(beta_init=1.0)
    last_beta = 1.0
    for t in range(len(g_l)):
        last_beta = kf.update(float(g_l[t]), float(g_f[t]), 0.5).beta_hat
    assert 0.55 < last_beta < 1.35, f"Real-tape online beta collapsed to {last_beta:.4f}"
