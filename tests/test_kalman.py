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
