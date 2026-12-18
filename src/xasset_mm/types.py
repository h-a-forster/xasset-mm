"""Core data structures for cross-asset lead-lag market making."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MarketParams:
    """Parameters governing the bivariate correlated lead-lag market."""

    dt: float = 0.25
    horizon_s: float = 300.0
    leader_p0: float = 45500.0
    follower_p0: float = 1700.0
    sigma_leader: float = 0.00018
    sigma_follower: float = 0.00024
    rho: float = 0.85
    beta_override: float | None = None
    beta_drift_vol: float = 0.0
    beta_reversion: float = 0.005
    kappa_basis: float = 0.015
    tau_lag_s: float = 0.40
    sigma_micro: float = 2.0e-5
    jump_intensity: float = 0.075
    jump_std: float = 0.00165
    basis_jump_intensity: float = 0.0
    basis_jump_std: float = 0.0035
    latency_gap_ms: float = 5.0
    latency_jitter_ms: float = 8.0
    sniper_cost_bps: float = 1.5
    sniper_arrival_prob: float = 0.90
    sniper_lot_mult: float = 2.0
    noise_arrival_rate: float = 1.1
    fill_decay_bps: float = 3.5
    follower_lot_usd: float = 1000.0
    leader_fee_bps: float = 2.0
    follower_maker_fee_bps: float = 0.0

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon_s / self.dt))

    @property
    def sigma_leader_total(self) -> float:
        """Total leader return vol per sqrt-second including compound-Poisson jumps."""
        return (self.sigma_leader**2 + self.jump_intensity * (self.jump_std**2)) ** 0.5

    @property
    def sigma_follower_total(self) -> float:
        """Total follower equilibrium vol per sqrt-second scaled consistently with leader."""
        ratio = self.sigma_follower / max(self.sigma_leader, 1e-12)
        return self.sigma_leader_total * ratio

    @property
    def true_beta(self) -> float:
        if self.beta_override is not None:
            return self.beta_override
        return self.rho * (self.sigma_follower / self.sigma_leader)

    @property
    def sigma_basis(self) -> float:
        """Idiosyncratic basis vol per sqrt-second matching exact total correlation rho."""
        if self.beta_override is not None:
            rem = max(
                self.sigma_follower_total**2 - (self.beta_override * self.sigma_leader_total) ** 2,
                1e-12,
            )
            return rem**0.5
        return max(1.0 - self.rho**2, 0.0) ** 0.5 * self.sigma_follower_total

    @property
    def follower_lot_qty(self) -> float:
        return self.follower_lot_usd / self.follower_p0


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration shared across the 5 strictly nested policies."""

    name: str
    base_half_spread_bps: float = 3.0
    gamma_inv: float = 0.25
    inv_horizon_s: float = 30.0
    min_half_spread_bps: float = 1.2
    max_half_spread_bps: float = 35.0
    # Kalman filter hyperparameters (strictly causal)
    beta_init: float = 1.0
    q_alpha_per_s: float = 1.0e-7
    q_beta_per_s: float = 1.0e-5
    obs_noise_var: float = 2.0e-9
    p_alpha_init: float = 1.0e-4
    p_beta_init: float = 0.25
    # Cross-hedging parameters
    min_hedge_trade_usd: float = 150.0
    # Full-xdesk extensions (latency shield + Whalley-Wilmott band + cap)
    latency_shield_mult: float = 1.25
    jump_shield_bps_per_z: float = 1.5
    basis_shock_z_thresh: float = 2.5
    ww_band_scale: float = 1.0
    min_rho_sq_for_hedge: float = 0.25
    max_inventory_lots: float = 10.0
    known_latency_gap_ms: float = 5.0
    leader_fee_bps: float = 2.0


@dataclass(frozen=True)
class Observation:
    """Strictly causal public market snapshot available to a policy at step t."""

    step: int
    time_s: float
    dt: float
    leader_mid: float
    follower_mid: float
    q_follower: float
    q_leader: float
    follower_lot_qty: float
    leader_fee_bps: float
    latency_gap_ms: float


@dataclass(frozen=True)
class Quote:
    """Follower quote and leader cross-hedge decision emitted at step t."""

    bid: float
    ask: float
    fair_value: float
    target_leader_qty: float
    reacts_to_leader: bool
    beta_hat: float
    rho_hat: float
    basis_hat: float
    bid_active: bool = True
    ask_active: bool = True


@dataclass(frozen=True)
class FillEvent:
    """Executed follower fill event."""

    step: int
    side: int  # +1 maker buy (bid hit), -1 maker sell (ask lifted)
    qty: float
    exec_price: float
    follower_mid_at_fill: float
    fundamental_at_fill: float
    fee: float
    is_sniper: bool


@dataclass(frozen=True)
class PathSummary:
    """Exact P&L attribution and operational metrics for one simulated or replayed path."""

    policy: str
    seed: int
    total_pnl: float
    spread_capture: float
    adverse_selection: float
    follower_mtm: float
    leader_hedge_pnl: float
    leader_tx_costs: float
    basis_residual: float
    conservation_error: float
    n_noise_fills: int
    n_sniper_fills: int
    n_hedge_trades: int
    follower_turnover_usd: float
    leader_turnover_usd: float
    max_abs_follower_usd: float
    final_follower_usd: float
    final_leader_usd: float
    mean_half_spread_bps: float
    final_beta_hat: float
    beta_rmse: float


@dataclass
class CalibrationResult:
    """Empirical cross-asset microstructure statistics from Deribit BTC/ETH ticks."""

    leader_instrument: str
    follower_instrument: str
    start_ts_ms: int
    end_ts_ms: int
    duration_s: float
    n_leader_trades: int
    n_follower_trades: int
    leader_mean_price: float
    follower_mean_price: float
    leader_vol_per_sqrt_s: float
    follower_vol_per_sqrt_s: float
    leader_vol_annualized: float
    follower_vol_annualized: float
    hy_covariance: float
    hy_correlation: float
    hy_beta: float
    dimson_beta_5s: float
    ccf_lags_s: list[float] = field(default_factory=list)
    ccf_values: list[float] = field(default_factory=list)
    ccf_peak_lag_s: float = 0.0
    ccf_peak_value: float = 0.0
    ccf_asymmetry_pos_minus_neg: float = 0.0
    hy_ll_thetas_s: list[float] = field(default_factory=list)
    hy_ll_corr: list[float] = field(default_factory=list)
    hy_ll_peak_theta_s: float = 0.0
    hy_ll_peak_corr: float = 0.0
    epps_grids_s: list[float] = field(default_factory=list)
    epps_corrs: list[float] = field(default_factory=list)
    basis_vol_per_sqrt_s: float = 0.0
    basis_vol_annualized: float = 0.0
    basis_half_life_s: float = 0.0
    implied_tau_lag_s: float = 0.35
    leader_jump_intensity_per_s: float = 0.03
    leader_jump_std: float = 0.0012
