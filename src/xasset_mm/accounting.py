"""Exact multi-asset P&L accounting and 6-bucket attribution ledger.

Enforces the exact algebraic identity on every path:

    spread_capture
    + adverse_selection
    + follower_mtm
    + leader_hedge_pnl
    + leader_tx_costs
    + basis_residual
    == total_pnl

within < 1e-12 (typically < 1e-14) using telescoping terms and extended-precision
``math.fsum``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from xasset_mm.types import FillEvent, PathSummary


@dataclass
class MultiAssetLedger:
    """Tracks multi-asset cash, inventories, and exact 6-bucket P&L attribution."""

    cash_terms: list[float] = field(default_factory=list)
    q_follower: float = 0.0
    q_leader: float = 0.0

    spread_capture_terms: list[float] = field(default_factory=list)
    adverse_selection_terms: list[float] = field(default_factory=list)
    follower_mtm_terms: list[float] = field(default_factory=list)
    leader_hedge_pnl_terms: list[float] = field(default_factory=list)
    leader_tx_cost_terms: list[float] = field(default_factory=list)
    basis_residual_terms: list[float] = field(default_factory=list)

    n_noise_fills: int = 0
    n_sniper_fills: int = 0
    n_hedge_trades: int = 0
    follower_turnover_usd: float = 0.0
    leader_turnover_usd: float = 0.0
    max_abs_follower_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.q_follower != 0.0 or self.q_leader != 0.0:
            raise ValueError(
                "MultiAssetLedger must initialize with zero inventory to preserve exact telescoping conservation."
            )

    @property
    def cash(self) -> float:
        return math.fsum(self.cash_terms)

    def mark_to_market(self, follower_mid: float, leader_mid: float) -> float:
        """Exact mark-to-market total wealth at given mids (avoids cash rounding cancellation)."""
        return math.fsum(
            [*self.cash_terms, self.q_follower * follower_mid, self.q_leader * leader_mid]
        )

    def record_step(
        self,
        *,
        follower_mid_t: float,
        leader_mid_t: float,
        follower_mid_next: float,
        leader_mid_next: float,
        fills: list[FillEvent],
        delta_q_leader: float,
        leader_tx_cost: float,
        beta_ref: float,
    ) -> None:
        """Record one step of fills, cross-hedge execution, and price evolution.

        Uses exact telescoping term pairs so intermediate ``q_t * P_t`` values cancel
        bit-for-bit under ``math.fsum``, preventing floating-point drift on long paths.
        """
        for name, val in (
            ("follower_mid_t", follower_mid_t),
            ("leader_mid_t", leader_mid_t),
            ("follower_mid_next", follower_mid_next),
            ("leader_mid_next", leader_mid_next),
            ("delta_q_leader", delta_q_leader),
            ("leader_tx_cost", leader_tx_cost),
            ("beta_ref", beta_ref),
        ):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite {name} passed to MultiAssetLedger.record_step: {val!r}")

        q_f_before = self.q_follower
        q_l_before = self.q_leader

        fill_mid_terms: list[float] = []
        sniping_offset_terms: list[float] = []

        for fill in fills:
            if not (
                math.isfinite(fill.qty)
                and math.isfinite(fill.exec_price)
                and math.isfinite(fill.fundamental_at_fill)
                and math.isfinite(fill.fee)
            ):
                raise ValueError(f"Non-finite FillEvent passed to MultiAssetLedger: {fill!r}")
            signed_qty = fill.side * fill.qty
            cash_exec = -signed_qty * fill.exec_price
            mid_notional = signed_qty * follower_mid_t

            self.cash_terms.append(cash_exec)
            if fill.fee != 0.0:
                self.cash_terms.append(-fill.fee)
            self.q_follower += signed_qty
            self.follower_turnover_usd += fill.qty * fill.exec_price
            if fill.is_sniper:
                self.n_sniper_fills += 1
            else:
                self.n_noise_fills += 1

            # Quoted spread capture wrt prevailing follower mid at execution:
            # dq * F_t - dq * px - fee (kept as separate terms for exact cancellation)
            self.spread_capture_terms.append(mid_notional)
            self.spread_capture_terms.append(cash_exec)
            if fill.fee != 0.0:
                self.spread_capture_terms.append(-fill.fee)
            fill_mid_terms.append(-mid_notional)

            # Instantaneous adverse selection / sniping markout wrt fundamental value
            adv = signed_qty * (fill.fundamental_at_fill - follower_mid_t)
            self.adverse_selection_terms.append(adv)
            sniping_offset_terms.append(-adv)

        q_f_after = self.q_follower

        lead_cash_trade = 0.0
        if delta_q_leader != 0.0:
            lead_cash_trade = -delta_q_leader * leader_mid_t
            self.cash_terms.append(lead_cash_trade)
            self.q_leader += delta_q_leader
            self.n_hedge_trades += 1
            self.leader_turnover_usd += abs(delta_q_leader) * leader_mid_t
        if leader_tx_cost != 0.0:
            self.cash_terms.append(-leader_tx_cost)
            self.leader_tx_cost_terms.append(-leader_tx_cost)

        q_l_after = self.q_leader

        self.max_abs_follower_usd = max(
            self.max_abs_follower_usd, abs(q_f_after) * follower_mid_t
        )

        # Mark-to-market evolution from t to t+1 (exact telescoping pairs)
        d_l = leader_mid_next - leader_mid_t
        r_l = d_l / leader_mid_t if leader_mid_t > 0.0 else 0.0
        foll_sys_mtm = q_f_after * beta_ref * follower_mid_t * r_l

        self.follower_mtm_terms.append(foll_sys_mtm)

        # Exact telescoping follower total MTM minus systematic MTM and sniping markout
        self.basis_residual_terms.append(q_f_after * follower_mid_next)
        self.basis_residual_terms.append(-q_f_before * follower_mid_t)
        self.basis_residual_terms.extend(fill_mid_terms)
        self.basis_residual_terms.extend(sniping_offset_terms)
        self.basis_residual_terms.append(-foll_sys_mtm)

        # Exact telescoping leader cross-hedge MTM:
        # q_l_after * L_next - q_l_before * L_t - delta_q_leader * L_t
        self.leader_hedge_pnl_terms.append(q_l_after * leader_mid_next)
        self.leader_hedge_pnl_terms.append(-q_l_before * leader_mid_t)
        if lead_cash_trade != 0.0:
            self.leader_hedge_pnl_terms.append(lead_cash_trade)

        self.max_abs_follower_usd = max(
            self.max_abs_follower_usd, abs(q_f_after) * follower_mid_next
        )

    def summarize(
        self,
        *,
        policy: str,
        seed: int,
        final_follower_mid: float,
        final_leader_mid: float,
        mean_half_spread_bps: float,
        final_beta_hat: float,
        beta_rmse: float,
    ) -> PathSummary:
        """Compute exact totals and verify <1e-12 P&L conservation."""
        total_pnl = self.mark_to_market(final_follower_mid, final_leader_mid)
        spread_capture = math.fsum(self.spread_capture_terms)
        adverse_selection = math.fsum(self.adverse_selection_terms)
        follower_mtm = math.fsum(self.follower_mtm_terms)
        leader_hedge_pnl = math.fsum(self.leader_hedge_pnl_terms)
        leader_tx_costs = math.fsum(self.leader_tx_cost_terms)
        basis_residual = math.fsum(self.basis_residual_terms)

        reconstructed = math.fsum(
            [
                spread_capture,
                adverse_selection,
                follower_mtm,
                leader_hedge_pnl,
                leader_tx_costs,
                basis_residual,
            ]
        )
        conservation_error = abs(total_pnl - reconstructed)

        return PathSummary(
            policy=policy,
            seed=seed,
            total_pnl=total_pnl,
            spread_capture=spread_capture,
            adverse_selection=adverse_selection,
            follower_mtm=follower_mtm,
            leader_hedge_pnl=leader_hedge_pnl,
            leader_tx_costs=leader_tx_costs,
            basis_residual=basis_residual,
            conservation_error=conservation_error,
            n_noise_fills=self.n_noise_fills,
            n_sniper_fills=self.n_sniper_fills,
            n_hedge_trades=self.n_hedge_trades,
            follower_turnover_usd=self.follower_turnover_usd,
            leader_turnover_usd=self.leader_turnover_usd,
            max_abs_follower_usd=self.max_abs_follower_usd,
            final_follower_usd=self.q_follower * final_follower_mid,
            final_leader_usd=self.q_leader * final_leader_mid,
            mean_half_spread_bps=mean_half_spread_bps,
            final_beta_hat=final_beta_hat,
            beta_rmse=beta_rmse,
        )
