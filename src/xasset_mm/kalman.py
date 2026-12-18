"""Strictly causal online Kalman filter for cross-asset beta and basis fair value.

Tracks the centered log-price cointegration / hedge-ratio state

    y_tilde_t = alpha_t + beta_t * x_tilde_t + eps_t

where x_tilde_t = log(L_t / L_0) and y_tilde_t = log(F_t / F_0), using the
numerically stable Joseph-form 2x2 covariance update implemented in exact scalar
arithmetic for high-throughput Monte Carlo simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_LN2 = math.log(2.0)


@dataclass(frozen=True)
class KalmanSnapshot:
    """Causal filtered state emitted after processing public prints at step t."""

    alpha_hat: float
    beta_hat: float
    fair_value: float
    fair_value_post: float
    basis_residual_log: float
    sigma_leader_hat: float
    sigma_leader_fast_hat: float
    sigma_follower_hat: float
    sigma_basis_hat: float
    rho_hat: float
    basis_kappa_hat: float
    leader_jump_z: float
    basis_shock_z: float
    beta_std: float


class OnlineCrossAssetKalman:
    """2-state Joseph-form Kalman filter with causal volatility & basis diagnostics."""

    def __init__(
        self,
        *,
        beta_init: float = 1.0,
        q_alpha_per_s: float = 1.0e-7,
        q_beta_per_s: float = 1.0e-5,
        obs_noise_var: float = 1.5e-7,
        p_alpha_init: float = 1.0e-4,
        p_beta_init: float = 0.25,
        beta_min: float = 0.0,
        beta_max: float = 3.0,
        ewma_slow_half_life_s: float = 30.0,
        ewma_fast_half_life_s: float = 2.0,
        corr_agg_s: float = 2.0,
        init_sigma_leader: float = 0.00018,
        init_sigma_follower: float = 0.00024,
        init_rho: float = 0.80,
    ) -> None:
        self.q_alpha_per_s = q_alpha_per_s
        self.q_beta_per_s = q_beta_per_s
        self.obs_noise_var = obs_noise_var
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.ewma_slow_half_life_s = ewma_slow_half_life_s
        self.ewma_fast_half_life_s = ewma_fast_half_life_s
        self.corr_agg_s = corr_agg_s

        self._initialized = False
        self._log_l0 = 0.0
        self._log_f0 = 0.0
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._prev_basis = 0.0

        # Scalar state theta = [alpha, beta] and symmetric 2x2 covariance P
        self._alpha = 0.0
        self._beta = float(beta_init)
        self._p00 = float(p_alpha_init)
        self._p01 = 0.0
        self._p11 = float(p_beta_init)

        # Causal EWMA variance/covariance trackers (per-second variances)
        self._var_l_slow = init_sigma_leader * init_sigma_leader
        self._var_l_fast = init_sigma_leader * init_sigma_leader
        self._var_f_slow = init_sigma_follower * init_sigma_follower
        self._var_b_slow = max(1.0 - init_rho * init_rho, 0.05) * (
            init_sigma_follower * init_sigma_follower
        )

        # Multi-step return aggregation buffer for lag-robust correlation rho_hat
        self._agg_dt = 0.0
        self._agg_dx = 0.0
        self._agg_dy = 0.0
        self._ewma_cov_xy = init_rho * init_sigma_leader * init_sigma_follower
        self._ewma_var_x_agg = init_sigma_leader * init_sigma_leader
        self._ewma_var_y_agg = init_sigma_follower * init_sigma_follower

        # Online basis AR(1) autocorrelation tracker
        self._basis_num = 0.0
        self._basis_den = 1.0e-10
        self._basis_kappa_hat = 0.015

    @property
    def P(self) -> np.ndarray:
        """Current 2x2 posterior state covariance matrix."""
        return np.array([[self._p00, self._p01], [self._p01, self._p11]], dtype=np.float64)

    @property
    def theta(self) -> np.ndarray:
        """Current 2-vector state [alpha_hat, beta_hat]."""
        return np.array([self._alpha, self._beta], dtype=np.float64)

    @property
    def beta_hat(self) -> float:
        return self._beta

    @property
    def alpha_hat(self) -> float:
        return self._alpha

    def update(self, leader_mid: float, follower_mid: float, dt: float) -> KalmanSnapshot:
        """Ingest public prints (leader_mid, follower_mid) causally and emit snapshot."""
        log_l = math.log(leader_mid if leader_mid > 1e-12 else 1e-12)
        log_f = math.log(follower_mid if follower_mid > 1e-12 else 1e-12)

        if not self._initialized:
            self._initialized = True
            self._log_l0 = log_l
            self._log_f0 = log_f
            self._prev_x = 0.0
            self._prev_y = 0.0
            self._prev_basis = 0.0
            return KalmanSnapshot(
                alpha_hat=self._alpha,
                beta_hat=self._beta,
                fair_value=follower_mid,
                fair_value_post=follower_mid,
                basis_residual_log=0.0,
                sigma_leader_hat=math.sqrt(self._var_l_slow),
                sigma_leader_fast_hat=math.sqrt(self._var_l_fast),
                sigma_follower_hat=math.sqrt(self._var_f_slow),
                sigma_basis_hat=math.sqrt(self._var_b_slow),
                rho_hat=self._current_rho(),
                basis_kappa_hat=self._basis_kappa_hat,
                leader_jump_z=0.0,
                basis_shock_z=0.0,
                beta_std=math.sqrt(self._p11 if self._p11 > 0.0 else 0.0),
            )

        dt_eff = dt if dt > 1e-4 else 1e-4
        x_t = log_l - self._log_l0
        y_t = log_f - self._log_f0
        dx = x_t - self._prev_x
        dy = y_t - self._prev_y

        # Strictly causal z-scores computed BEFORE updating volatility estimates
        vl_step = self._var_l_slow * dt_eff
        vb_step = self._var_b_slow * dt_eff
        sigma_l_step = math.sqrt(vl_step if vl_step > 1e-14 else 1e-14)
        sigma_b_step = math.sqrt(vb_step if vb_step > 1e-14 else 1e-14)
        beta_prior = self._beta
        leader_jump_z = abs(dx) / sigma_l_step
        basis_step_innov = dy - beta_prior * dx
        basis_shock_z = abs(basis_step_innov) / sigma_b_step

        # 1. Predict step: P_pred = P + Q
        # Adapt alpha process noise causally to observed basis variance so the filter
        # remains well-specified across both high-rho cointegration and low-rho basis regimes.
        q_alpha_eff = self._var_b_slow if self._var_b_slow > self.q_alpha_per_s else self.q_alpha_per_s
        p00 = self._p00 + q_alpha_eff * dt_eff
        p01 = self._p01
        p11 = self._p11 + self.q_beta_per_s * dt_eff

        y_pred = self._alpha + self._beta * x_t
        innov = y_t - y_pred

        # 2. Exact scalar 2x2 Joseph-form measurement update with H = [1, x_t]
        excess_z = leader_jump_z - 2.0
        r_scale = 1.0 + (3.0 * excess_z * excess_z if excess_z > 0.0 else 0.0)
        r_eff = self.obs_noise_var * r_scale

        ph0 = p00 + p01 * x_t
        ph1 = p01 + p11 * x_t
        s_var = ph0 + ph1 * x_t + r_eff
        inv_s = 1.0 / s_var
        k0 = ph0 * inv_s
        k1 = ph1 * inv_s

        alpha_post = self._alpha + k0 * innov
        beta_post = self._beta + k1 * innov
        if beta_post < self.beta_min:
            beta_post = self.beta_min
        elif beta_post > self.beta_max:
            beta_post = self.beta_max

        # M = I - K H = [[1 - k0, -k0 * x_t], [-k1, 1 - k1 * x_t]]
        m00 = 1.0 - k0
        m01 = -k0 * x_t
        m10 = -k1
        m11 = 1.0 - k1 * x_t

        # M P_pred M^T + R_eff * (K K^T)
        mp00 = m00 * p00 + m01 * p01
        mp01 = m00 * p01 + m01 * p11
        mp10 = m10 * p00 + m11 * p01
        mp11 = m10 * p01 + m11 * p11

        new_p00 = mp00 * m00 + mp01 * m01 + r_eff * k0 * k0
        new_p01 = 0.5 * ((mp00 * m10 + mp01 * m11) + (mp10 * m00 + mp11 * m01)) + r_eff * k0 * k1
        new_p11 = mp10 * m10 + mp11 * m11 + r_eff * k1 * k1

        self._alpha = alpha_post
        self._beta = beta_post
        self._p00 = new_p00
        self._p01 = new_p01
        self._p11 = new_p11

        y_post = alpha_post + beta_post * x_t
        fair_value = math.exp(self._log_f0 + y_pred)
        fair_value_post = math.exp(self._log_f0 + y_post)
        basis_res = y_t - y_post

        # 3. Causal EWMA volatility updates
        w_slow = 1.0 - math.exp(-_LN2 * dt_eff / self.ewma_slow_half_life_s)
        w_fast = 1.0 - math.exp(-_LN2 * dt_eff / self.ewma_fast_half_life_s)

        cap = 5.0 * sigma_l_step
        dx_cap = cap if dx > cap else (-cap if dx < -cap else dx)
        inv_dt = 1.0 / dt_eff
        self._var_l_slow = (1.0 - w_slow) * self._var_l_slow + w_slow * (dx_cap * dx_cap * inv_dt)
        self._var_l_fast = (1.0 - w_fast) * self._var_l_fast + w_fast * (dx * dx * inv_dt)
        self._var_f_slow = (1.0 - w_slow) * self._var_f_slow + w_slow * (dy * dy * inv_dt)
        self._var_b_slow = (1.0 - w_slow) * self._var_b_slow + w_slow * (
            basis_step_innov * basis_step_innov * inv_dt
        )

        # Multi-step aggregated return correlation (mitigates Epps attenuation)
        self._agg_dt += dt_eff
        self._agg_dx += dx
        self._agg_dy += dy
        if self._agg_dt >= self.corr_agg_s:
            inv_agg = 1.0 / self._agg_dt
            w_agg = 1.0 - math.exp(-_LN2 * self._agg_dt / self.ewma_slow_half_life_s)
            one_m = 1.0 - w_agg
            self._ewma_cov_xy = one_m * self._ewma_cov_xy + w_agg * (
                self._agg_dx * self._agg_dy * inv_agg
            )
            self._ewma_var_x_agg = one_m * self._ewma_var_x_agg + w_agg * (
                self._agg_dx * self._agg_dx * inv_agg
            )
            self._ewma_var_y_agg = one_m * self._ewma_var_y_agg + w_agg * (
                self._agg_dy * self._agg_dy * inv_agg
            )
            self._agg_dt = 0.0
            self._agg_dx = 0.0
            self._agg_dy = 0.0

        # Online basis AR(1) mean-reversion rate estimate
        decay_ar = math.exp(-_LN2 * dt_eff / 45.0)
        self._basis_num = decay_ar * self._basis_num + self._prev_basis * basis_res
        self._basis_den = decay_ar * self._basis_den + self._prev_basis * self._prev_basis
        phi_hat = self._basis_num / (self._basis_den if self._basis_den > 1e-12 else 1e-12)
        if phi_hat < 0.05:
            phi_hat = 0.05
        elif phi_hat > 0.9995:
            phi_hat = 0.9995
        self._basis_kappa_hat = -math.log(phi_hat) * inv_dt

        self._prev_x = x_t
        self._prev_y = y_t
        self._prev_basis = basis_res

        return KalmanSnapshot(
            alpha_hat=alpha_post,
            beta_hat=beta_post,
            fair_value=fair_value,
            fair_value_post=fair_value_post,
            basis_residual_log=basis_res,
            sigma_leader_hat=math.sqrt(self._var_l_slow if self._var_l_slow > 1e-14 else 1e-14),
            sigma_leader_fast_hat=math.sqrt(
                self._var_l_fast if self._var_l_fast > 1e-14 else 1e-14
            ),
            sigma_follower_hat=math.sqrt(
                self._var_f_slow if self._var_f_slow > 1e-14 else 1e-14
            ),
            sigma_basis_hat=math.sqrt(self._var_b_slow if self._var_b_slow > 1e-14 else 1e-14),
            rho_hat=self._current_rho(),
            basis_kappa_hat=self._basis_kappa_hat,
            leader_jump_z=leader_jump_z,
            basis_shock_z=basis_shock_z,
            beta_std=math.sqrt(new_p11 if new_p11 > 0.0 else 0.0),
        )

    def _current_rho(self) -> float:
        prod = self._ewma_var_x_agg * self._ewma_var_y_agg
        denom = math.sqrt(prod if prod > 1e-18 else 1e-18)
        raw = self._ewma_cov_xy / denom
        if raw > 0.995:
            return 0.995
        if raw < -0.995:
            return -0.995
        return raw
