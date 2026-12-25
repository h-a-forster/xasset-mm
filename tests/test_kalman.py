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
    """Post-warmup causal Kalman fair value achieves strictly lower RMSE vs F* than blind F_mkt."""
    from xasset_mm.simulator import generate_market_trajectory
    from xasset_mm.types import MarketParams

    warmup = 200  # allow beta_hat to converge from neutral beta_init=1.0
    for rho in (0.30, 0.85):
        params = MarketParams(horizon_s=300.0, dt=0.25, rho=rho, beta_drift_vol=0.008)
        sq_fv_list: list[float] = []
        sq_mkt_list: list[float] = []
        for seed in range(10000, 10005):
            traj = generate_market_trajectory(params, seed=seed)
            kf = OnlineCrossAssetKalman(beta_init=1.0)
            fvs = np.array(
                [
                    kf.update(
                        float(traj.leader_mid[t]), float(traj.follower_mid[t]), params.dt
                    ).fair_value
                    for t in range(params.n_steps)
                ],
                dtype=np.float64,
            )
            fstar = traj.follower_fundamental[warmup:-1]
            fmkt = traj.follower_mid[warmup:-1]
            sq_fv_list.append(float(np.mean((1e4 * (fvs[warmup:] - fstar) / fstar) ** 2)))
            sq_mkt_list.append(float(np.mean((1e4 * (fmkt - fstar) / fstar) ** 2)))
        rms_fv = math.sqrt(float(np.mean(sq_fv_list)))
        rms_mkt = math.sqrt(float(np.mean(sq_mkt_list)))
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


def test_kalman_follower_catchup_no_false_basis_shock() -> None:
    """Normal follower catch-up after a pure leader jump must NOT trip basis_shock_z or unwind hedges."""
    from xasset_mm.policies import make_policy
    from xasset_mm.types import Observation

    desk = make_policy("full-xdesk")
    l0, f0 = 45000.0, 1500.0
    lot = 1000.0 / f0
    for s in range(10):
        desk.step(Observation(s, s * 0.25, 0.25, l0, f0, 2.0, -0.06, lot, 2.0, 5.0))

    # Pure +30 bps leader jump while follower is momentarily stale
    l1 = l0 * math.exp(0.0030)
    q10 = desk.step(Observation(10, 2.50, 0.25, l1, f0, 2.0, -0.06, lot, 2.0, 5.0))
    assert desk._basis_alert == 0.0
    assert q10.fair_value > f0 * 1.0020

    # Next step: leader flat, follower legitimately converges halfway toward leader
    f1 = f0 * math.exp(0.0030 * (1.0 - math.exp(-0.25 / 0.40)))
    q11 = desk.step(Observation(11, 2.75, 0.25, l1, f1, 2.0, -0.06, lot, 2.0, 5.0))
    assert desk._basis_alert < 0.5, f"False basis alert on normal catch-up: {desk._basis_alert}"
    assert q11.fair_value > f1 + 1.0
    assert q11.target_leader_qty <= -0.04, f"Cross-hedge wrongly unwound: {q11.target_leader_qty}"

    # Genuine orthogonal +35 bps follower basis shock (leader quiet, no staleness) MUST trigger
    kf_shock = OnlineCrossAssetKalman(beta_init=1.0)
    for _ in range(10):
        kf_shock.update(l0, f0, 0.25)
    snap_shock = kf_shock.update(l0, f0 * math.exp(0.0035), 0.25)
    assert snap_shock.basis_shock_z > 5.0


def test_kalman_basis_kappa_hat_tracks_reversion_and_handles_dt_zero() -> None:
    """basis_kappa_hat tracks OU mean-reversion scale and never explodes on dt == 0."""
    from xasset_mm.simulator import generate_market_trajectory
    from xasset_mm.types import MarketParams

    params = MarketParams(horizon_s=300.0, dt=0.25, rho=0.85, kappa_basis=0.015)
    traj = generate_market_trajectory(params, seed=10000)
    kf = OnlineCrossAssetKalman(beta_init=1.0)
    kappas = [
        kf.update(float(traj.leader_mid[t]), float(traj.follower_mid[t]), 0.25).basis_kappa_hat
        for t in range(params.n_steps)
    ]
    med_kappa = float(np.median(kappas[200:]))
    assert 0.002 < med_kappa < 0.20, f"Miscalibrated basis_kappa_hat median={med_kappa}"

    # Simultaneous tick (dt == 0.0) must not explode basis_kappa_hat or variances
    snap_zero = kf.update(float(traj.leader_mid[-1]), float(traj.follower_mid[-1]), 0.0)
    assert snap_zero.basis_kappa_hat == kappas[-1]
    assert math.isfinite(snap_zero.fair_value)


def test_kalman_low_vol_rho_hat_no_floor_collapse() -> None:
    """Low-vol regime (sigma ~ 2.5e-5) must not suffer O(sigma^4) floor attenuation in rho_hat."""
    rng = np.random.default_rng(7)
    kf = OnlineCrossAssetKalman(init_sigma_leader=2.5e-5, init_sigma_follower=2.5e-5)
    xl = yf = 0.0
    snap = kf.update(45000.0, 1500.0, 0.25)
    for _ in range(1200):
        z1, z2 = rng.standard_normal(2)
        dx = 2.5e-5 * 0.5 * z1
        dy = 2.5e-5 * 0.5 * (0.9 * z1 + math.sqrt(1.0 - 0.81) * z2)
        xl += dx
        yf += dy
        snap = kf.update(45000.0 * math.exp(xl), 1500.0 * math.exp(yf), 0.25)
    assert snap.rho_hat > 0.80, f"Low-vol rho_hat collapsed to {snap.rho_hat:.4f}"


def test_kalman_input_validation_guards() -> None:
    """Kalman rejects NaN/Inf/non-positive prices, negative dt/variances, and clamps beta_init."""
    import pytest

    kf_clamped = OnlineCrossAssetKalman(beta_init=5.0, beta_min=0.0, beta_max=3.0)
    snap0 = kf_clamped.update(45000.0, 1500.0, 0.25)
    assert snap0.beta_hat == 3.0

    with pytest.raises(ValueError):
        OnlineCrossAssetKalman(obs_noise_var=-1e-4)
    with pytest.raises(ValueError):
        kf_clamped.update(float("nan"), 1500.0, 0.25)
    with pytest.raises(ValueError):
        kf_clamped.update(45000.0, float("inf"), 0.25)
    with pytest.raises(ValueError):
        kf_clamped.update(45000.0, -50.0, 0.25)
    with pytest.raises(ValueError):
        kf_clamped.update(45000.0, 1500.0, -0.1)
