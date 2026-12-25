"""Publication-grade 300 DPI figures for xasset-mm experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from xasset_mm.policies import POLICY_NAMES  # noqa: E402

# Colorblind-safe Okabe-Ito inspired palette
POLICY_COLORS: dict[str, str] = {
    "naive-follower": "#7f7f7f",
    "as-follower": "#E69F00",
    "leader-fv": "#56B4E9",
    "leader-xhedge": "#D55E00",
    "full-xdesk": "#009E73",
}

POLICY_LABELS: dict[str, str] = {
    "naive-follower": "Naive Follower",
    "as-follower": "AS Follower",
    "leader-fv": "Leader FV",
    "leader-xhedge": "Leader X-Hedge",
    "full-xdesk": "Full X-Desk",
}

POLICY_MARKERS: dict[str, str] = {
    "naive-follower": "o",
    "as-follower": "s",
    "leader-fv": "^",
    "leader-xhedge": "D",
    "full-xdesk": "P",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#dddddd",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_exp1_ladder(summary: dict[str, Any], out_path: Path) -> None:
    """Fig 1: Exp 1 Policy Ladder (Sharpe & 5% CVaR + Exact 6-Bucket P&L Attribution)."""
    _apply_style()
    exp1 = summary["exp1_ladder"]
    pols = exp1["policies"]
    names = list(POLICY_NAMES)
    labels = [POLICY_LABELS[p] for p in names]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    # Panel A: Session Sharpe (bars) & 5% CVaR (secondary axis markers)
    sharpes = [pols[p]["sharpe"] for p in names]
    cvars = [pols[p]["cvar_5"] for p in names]
    colors = [POLICY_COLORS[p] for p in names]

    bars = ax1.bar(x, sharpes, width=0.58, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.axhline(0.0, color="#333333", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right")
    ax1.set_ylabel("Session Sharpe Ratio")
    ax1.set_title(f"A. Nested Policy Ladder (N={exp1['n_paths']} CRN Paths)")

    s_min, s_max = min(sharpes), max(sharpes)
    pad = max(0.35, 0.18 * (s_max - s_min))
    ax1.set_ylim(min(s_min - pad, -0.3), s_max + pad * 1.15)
    for rect, val in zip(bars, sharpes, strict=True):
        y_txt = val + (0.04 * (s_max - s_min + 1.0) if val >= 0 else -0.08 * (s_max - s_min + 1.0))
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_txt,
            f"{val:+.2f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
        )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(
        x,
        cvars,
        color="#1f2937",
        linestyle="--",
        marker="o",
        markersize=6,
        linewidth=1.6,
        label="5% CVaR ($)",
    )
    ax1_r.set_ylabel("5% CVaR ($ per session)", color="#1f2937")
    ax1_r.tick_params(axis="y", colors="#1f2937")
    ax1_r.grid(False)
    ax1_r.legend(loc="upper left", fontsize=8.5)

    # Panel B: Exact 6-Bucket P&L Attribution Breakdown
    comp_specs = [
        ("mean_spread_capture", "Spread Capture", "#2b8cbe"),
        ("mean_adverse_selection", "Sniping / Adv. Sel.", "#d7301f"),
        ("mean_follower_mtm", "Follower Sys. MTM", "#fdb863"),
        ("mean_leader_hedge_pnl", "Leader Hedge P&L", "#8073ac"),
        ("mean_leader_tx_costs", "Leader Tx Costs", "#4d4d4d"),
        ("mean_basis_residual", "Basis Residual", "#66c2a5"),
    ]
    pos_bot = np.zeros(len(names))
    neg_bot = np.zeros(len(names))

    for key, clabel, col in comp_specs:
        vals = np.array([pols[p][key] for p in names], dtype=np.float64)
        pos_v = np.maximum(vals, 0.0)
        neg_v = np.minimum(vals, 0.0)
        ax2.bar(x, pos_v, bottom=pos_bot, width=0.56, color=col, label=clabel, alpha=0.9)
        ax2.bar(x, neg_v, bottom=neg_bot, width=0.56, color=col, alpha=0.9)
        pos_bot += pos_v
        neg_bot += neg_v

    totals = [pols[p]["mean_pnl"] for p in names]
    ax2.plot(
        x,
        totals,
        color="black",
        marker="D",
        markersize=6.5,
        linewidth=1.4,
        linestyle="-",
        label="Total P&L (Exact Sum)",
        zorder=5,
    )
    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=16, ha="right")
    ax2.set_ylabel("Mean P&L per Session ($)")
    ax2.set_title("B. Exact Multi-Asset P&L Attribution (<1e-12 Error)")
    y_lo, y_hi = ax2.get_ylim()
    ax2.set_ylim(y_lo, y_hi + 0.32 * (y_hi - y_lo))
    ax2.legend(loc="upper center", fontsize=7.8, ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_exp2_latency_cliff(summary: dict[str, Any], out_path: Path) -> None:
    """Fig 2: Exp 2 Cross-Venue Sniping Latency Cliff across delta in {-5..100} ms."""
    _apply_style()
    exp2 = summary["exp2_latency_cliff"]
    sweep = exp2["sweep"]
    lats = [row["latency_gap_ms"] for row in sweep]
    x = np.arange(len(lats))
    x_labels = [f"{int(v):+d}" if v != 0 else "0" for v in lats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Shade sniper-advantage region (delta > 0)
    zero_idx = lats.index(0.0) if 0.0 in lats else 1
    for ax in (ax1, ax2):
        ax.axvspan(zero_idx, len(lats) - 0.5, color="#fee2e2", alpha=0.35, zorder=0)
        ax.axvline(zero_idx, color="#991b1b", linestyle=":", linewidth=1.1, zorder=1)

    for pname in POLICY_NAMES:
        sharpes = [row["policies"][pname]["sharpe"] for row in sweep]
        snipe_shares = [100.0 * row["policies"][pname]["sniping_loss_share"] for row in sweep]
        kw = dict(
            color=POLICY_COLORS[pname],
            marker=POLICY_MARKERS[pname],
            linewidth=2.0,
            markersize=6.0,
            label=POLICY_LABELS[pname],
        )
        ax1.plot(x, sharpes, **kw)
        ax2.plot(x, snipe_shares, **kw)

    ax1.axhline(0.0, color="#333333", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Maker - Sniper Latency Gap Δ (ms)")
    ax1.set_ylabel("Session Sharpe Ratio")
    ax1.set_title(f"A. Sharpe Across the Latency Cliff (N={exp2['n_paths']} CRN)")
    y1_lo, y1_hi = ax1.get_ylim()
    ax1.set_ylim(y1_lo - 0.12 * (y1_hi - y1_lo), y1_hi + 0.08 * (y1_hi - y1_lo))
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Maker - Sniper Latency Gap Δ (ms)")
    ax2.set_ylabel("Sniping Loss Share (% of Spread Capture)")
    ax2.set_title("B. Cross-Venue Sniping Toxicity vs Latency Gap")
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(y2_lo, y2_hi + 0.24 * (y2_hi - y2_lo))
    ax2.legend(loc="upper center", ncol=2, fontsize=7.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_exp3_basis_breakdown(summary: dict[str, Any], out_path: Path) -> None:
    """Fig 3: Exp 3 Correlation Breakdown & Basis-Shock Stress."""
    _apply_style()
    exp3 = summary["exp3_basis_breakdown"]
    regimes = exp3["regimes"]
    reg_labels = [
        (
            f"Basis Shock\n(ρ={r['rho']:.2f})"
            if r["regime"] == "basis_shock"
            else r["regime"].replace("rho_", "ρ=")
        )
        for r in regimes
    ]
    show_policies = ("as-follower", "leader-fv", "leader-xhedge", "full-xdesk")
    x = np.arange(len(regimes))
    width = 0.19

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    for idx, pname in enumerate(show_policies):
        offset = (idx - 1.5) * width
        sharpes = [r["policies"][pname]["sharpe"] for r in regimes]
        cvars = [r["policies"][pname]["cvar_5"] for r in regimes]
        ax1.bar(
            x + offset,
            sharpes,
            width=width,
            color=POLICY_COLORS[pname],
            edgecolor="#222222",
            linewidth=0.5,
            label=POLICY_LABELS[pname],
        )
        ax2.bar(
            x + offset,
            cvars,
            width=width,
            color=POLICY_COLORS[pname],
            edgecolor="#222222",
            linewidth=0.5,
            label=POLICY_LABELS[pname],
        )

    ax1.axhline(0.0, color="#333333", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Session Sharpe Ratio")
    ax1.set_title(f"A. Sharpe Across Correlation & Basis Shocks (N={exp3['n_paths']} CRN)")
    y1_lo, y1_hi = ax1.get_ylim()
    ax1.set_ylim(y1_lo, y1_hi + 0.14 * (y1_hi - y1_lo))
    ax1.legend(loc="upper right", fontsize=8.2)

    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels)
    ax2.set_ylabel("5% CVaR ($ per session, higher is safer)")
    ax2.set_title("B. Tail Risk (5% CVaR): Naive X-Hedge vs Basis-Aware Band")
    ax2.legend(loc="lower left", fontsize=8.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_exp4_tx_cost_frontier(summary: dict[str, Any], out_path: Path) -> None:
    """Fig 4: Exp 4 Cross-Hedge Transaction-Cost Frontier (leader fee 0..8 bps)."""
    _apply_style()
    exp4 = summary["exp4_tx_cost_frontier"]
    sweep = exp4["sweep"]
    fees = [row["leader_fee_bps"] for row in sweep]
    pols = ("leader-fv", "leader-xhedge", "full-xdesk")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    for pname in pols:
        sharpes = [row["policies"][pname]["sharpe"] for row in sweep]
        tx_abs = [-row["policies"][pname]["mean_leader_tx_costs"] for row in sweep]
        kw = dict(
            color=POLICY_COLORS[pname],
            marker=POLICY_MARKERS[pname],
            linewidth=2.1,
            markersize=6.5,
            label=POLICY_LABELS[pname],
        )
        ax1.plot(fees, sharpes, **kw)
        ax2.plot(fees, tx_abs, **kw)

    ax1.set_xlabel("One-Way Leader Cross-Hedge Fee (bps)")
    ax1.set_ylabel("Session Sharpe Ratio")
    ax1.set_title(f"A. Sharpe vs Cross-Hedge Fee Frontier (N={exp4['n_paths']} CRN)")
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.set_xlabel("One-Way Leader Cross-Hedge Fee (bps)")
    ax2.set_ylabel("Mean Leader Hedge Tx Cost ($ per session)")
    ax2.set_title("B. Leader Hedge Cost: Continuous vs Whalley-Wilmott Band")
    ax2.legend(loc="upper left", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_exp5_deribit_calibration(summary: dict[str, Any], out_path: Path) -> None:
    """Fig 5: Real Deribit BTC-PERPETUAL -> ETH-PERPETUAL Calibration & Tape Replay."""
    _apply_style()
    exp5 = summary["exp5_deribit_replay"]
    cal = exp5["calibration"]
    replay = exp5["replay_policies"]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.flat

    # Panel A: Empirical CCF(tau) for tau in [-5s, +5s]
    lags = np.array(cal["ccf_lags_s"], dtype=np.float64)
    vals = np.array(cal["ccf_values"], dtype=np.float64)
    bar_colors = ["#009E73" if lag > 0 else ("#374151" if lag == 0 else "#9ca3af") for lag in lags]
    ax1.bar(lags, vals, width=0.20, color=bar_colors, alpha=0.9)
    ax1.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    ax1.set_xlabel("Lag τ (seconds; τ > 0 means BTC leads ETH)")
    ax1.set_ylabel("Cross-Correlation CCF(τ)")
    ax1.set_title(
        f"A. Deribit Empirical CCF(τ) (Asymmetry Σ+ − Σ− = {cal['ccf_asymmetry_pos_minus_neg']:+.3f})"
    )

    # Panel B: Epps Effect vs Asynchronous Hayashi-Yoshida Correlation
    grids = cal["epps_grids_s"]
    epps = cal["epps_corrs"]
    ax2.plot(
        grids,
        epps,
        color="#2563eb",
        marker="o",
        linewidth=2.1,
        markersize=6.5,
        label="Synchronous Grid Corr(Δt)",
    )
    ax2.axhline(
        cal["hy_correlation"],
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Hayashi-Yoshida Async ρ = {cal['hy_correlation']:.3f}",
    )
    ax2.set_xscale("log")
    ax2.set_xticks(grids)
    ax2.set_xticklabels([f"{g:g}s" for g in grids])
    ax2.set_xlabel("Sampling Interval Δt (seconds, log scale)")
    ax2.set_ylabel("Realized BTC-ETH Correlation")
    ax2.set_title("B. Epps Effect vs Hayashi-Yoshida Estimator")
    ax2.legend(loc="lower right", fontsize=8.3)

    # Panel C: Lead-Lag Hayashi-Yoshida U(theta)
    thetas = cal["hy_ll_thetas_s"]
    hy_ll = cal["hy_ll_corr"]
    ax3.plot(thetas, hy_ll, color="#7c3aed", linewidth=2.0, marker=".", markersize=5)
    ax3.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    ax3.set_xlabel("Leader Time Shift θ (seconds)")
    ax3.set_ylabel("Lead-Lag HY Correlation U(θ)")
    ax3.set_title(
        f"C. Lead-Lag HY Contrast (β_HY={cal['hy_beta']:.3f}, β_Dimson5s={cal['dimson_beta_5s']:.3f})"
    )

    # Panel D: Strictly Causal Real-Tape Replay across 5 Policies
    names = list(POLICY_NAMES)
    labels = [POLICY_LABELS[p] for p in names]
    x = np.arange(len(names))
    tot_pnls = [replay[p]["total_pnl"] for p in names]
    adv_pnls = [replay[p]["adverse_selection"] for p in names]
    w = 0.36
    ax4.bar(
        x - w / 2,
        tot_pnls,
        width=w,
        color=[POLICY_COLORS[p] for p in names],
        edgecolor="#222222",
        linewidth=0.6,
        label="Total Replay P&L ($)",
    )
    ax4.bar(
        x + w / 2,
        adv_pnls,
        width=w,
        color="#d7301f",
        alpha=0.75,
        edgecolor="#222222",
        linewidth=0.5,
        label="Sniping / Adv. Sel. ($)",
    )
    ax4.axhline(0.0, color="#333333", linewidth=0.8)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=16, ha="right")
    ax4.set_ylabel("Real-Tape P&L ($)")
    ax4.set_title(
        f"D. Real Deribit Tape Replay ({cal['duration_s']/60.0:.1f} min, "
        f"{cal['n_leader_trades']:,} BTC / {cal['n_follower_trades']:,} ETH)"
    )
    y4_lo, y4_hi = ax4.get_ylim()
    ax4.set_ylim(y4_lo, y4_hi + 0.18 * (y4_hi - y4_lo))
    ax4.legend(loc="upper center", ncol=2, fontsize=8.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_figures(summary: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Render all 5 publication-grade 300 DPI figures into ``figures_dir``."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (figures_dir / "fig1_ladder_attribution.png", plot_exp1_ladder),
        (figures_dir / "fig2_latency_cliff.png", plot_exp2_latency_cliff),
        (figures_dir / "fig3_basis_breakdown.png", plot_exp3_basis_breakdown),
        (figures_dir / "fig4_tx_cost_frontier.png", plot_exp4_tx_cost_frontier),
        (figures_dir / "fig5_deribit_calibration_replay.png", plot_exp5_deribit_calibration),
    ]
    paths: list[Path] = []
    for path, fn in outputs:
        fn(summary, path)
        paths.append(path)
    return paths
