"""Verify programmatic 0-mismatch full-row parity across JSON results, REPORT.md, README.md, and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from xasset_mm.policies import POLICY_NAMES


def _require_row(text: str, row: str, doc_name: str, errors: list[str]) -> None:
    if row not in text:
        errors.append(f"[{doc_name}] Missing exact table row: {row!r}")


def _require_exact(text: str, needle: str, label: str, doc_name: str, errors: list[str]) -> None:
    if needle not in text:
        errors.append(f"[{doc_name}] Missing exact {label}: {needle!r}")


def _fmt_signed_zero(val: float, decimals: int = 2) -> str:
    """Format signed float avoiding '-0.00' display artifacts."""
    rounded = round(val, decimals)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:+.{decimals}f}"


def verify_parity(
    summary_path: Path = Path("results/summary.json"),
    calibration_path: Path = Path("results/calibration.json"),
    report_path: Path = Path("REPORT.md"),
    readme_path: Path = Path("README.md"),
    figures_dir: Path = Path("results/figures"),
) -> list[str]:
    """Return a list of parity errors (empty list means 0-mismatch full-table parity)."""
    errors: list[str] = []

    for label, p in (
        ("summary", summary_path),
        ("calibration", calibration_path),
        ("REPORT.md", report_path),
        ("README.md", readme_path),
    ):
        if not p.exists():
            return [f"Missing {label} file: {p}"]

    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    calibration_file: dict[str, Any] = json.loads(calibration_path.read_text(encoding="utf-8"))
    report_text = report_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # 1. Cross-artifact consistency: results/calibration.json == summary calibration
    cal = summary["exp5_deribit_replay"]["calibration"]
    if calibration_file != cal:
        errors.append("results/calibration.json does not match summary.json calibration payload")

    # 2. Recompute global max conservation error and total path counts across 100% of paths
    all_errs: list[float] = []
    total_mc_paths = 0
    for pdata in summary["exp1_ladder"]["policies"].values():
        all_errs.append(float(pdata["max_conservation_error"]))
        total_mc_paths += int(pdata["n_paths"])
        if float(pdata["pct_paths_conserved_1e12"]) != 100.0:
            errors.append("Exp 1 cell has pct_paths_conserved_1e12 != 100.0")
    for row in summary["exp2_latency_cliff"]["sweep"]:
        for pdata in row["policies"].values():
            all_errs.append(float(pdata["max_conservation_error"]))
            total_mc_paths += int(pdata["n_paths"])
            if float(pdata["pct_paths_conserved_1e12"]) != 100.0:
                errors.append("Exp 2 cell has pct_paths_conserved_1e12 != 100.0")
    for reg in summary["exp3_basis_breakdown"]["regimes"]:
        for pdata in reg["policies"].values():
            all_errs.append(float(pdata["max_conservation_error"]))
            total_mc_paths += int(pdata["n_paths"])
            if float(pdata["pct_paths_conserved_1e12"]) != 100.0:
                errors.append("Exp 3 cell has pct_paths_conserved_1e12 != 100.0")
    for row in summary["exp4_tx_cost_frontier"]["sweep"]:
        for pdata in row["policies"].values():
            all_errs.append(float(pdata["max_conservation_error"]))
            total_mc_paths += int(pdata["n_paths"])
            if float(pdata["pct_paths_conserved_1e12"]) != 100.0:
                errors.append("Exp 4 cell has pct_paths_conserved_1e12 != 100.0")
    replay = summary["exp5_deribit_replay"]["replay_policies"]
    for pdata in replay.values():
        all_errs.append(float(pdata["conservation_error"]))

    recomputed_max_err = max(all_errs)
    reported_max_err = float(summary["global_max_conservation_error"])
    if abs(recomputed_max_err - reported_max_err) > 1e-18:
        errors.append(
            f"Summary global_max_conservation_error ({reported_max_err:.3e}) != recomputed ({recomputed_max_err:.3e})"
        )
    if recomputed_max_err >= 1.0e-12:
        errors.append(f"Global conservation error {recomputed_max_err:.3e} >= 1e-12")

    max_err_s = f"{reported_max_err:.3e}"
    _require_exact(readme_text, max_err_s, "global max conservation error", "README.md", errors)
    _require_exact(report_text, max_err_s, "global max conservation error", "REPORT.md", errors)

    total_all_paths = total_mc_paths + len(replay)
    _require_exact(readme_text, f"{total_mc_paths:,}", "total MC path count", "README.md", errors)
    _require_exact(report_text, f"{total_mc_paths:,}", "total MC path count", "REPORT.md", errors)
    _require_exact(report_text, f"{total_all_paths:,}", "total path count", "REPORT.md", errors)

    # 3. All 5 figures exist and are non-empty
    expected_figs = [
        "fig1_ladder_attribution.png",
        "fig2_latency_cliff.png",
        "fig3_basis_breakdown.png",
        "fig4_tx_cost_frontier.png",
        "fig5_deribit_calibration_replay.png",
    ]
    for fname in expected_figs:
        fpath = figures_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10_000:
            errors.append(f"Missing or undersized figure: {fpath}")

    # 4. Exp 1 full-row parity in README.md (7 cols) and REPORT.md (11 cols)
    exp1 = summary["exp1_ladder"]["policies"]
    for pname in POLICY_NAMES:
        r = exp1[pname]
        readme_row = (
            f"| `{pname}` | {_fmt_signed_zero(r['mean_pnl'])} | {_fmt_signed_zero(r['sharpe'])} | "
            f"{_fmt_signed_zero(r['cvar_5'])} | {100.0 * r['sniping_loss_share']:.1f}% | "
            f"{_fmt_signed_zero(r['mean_leader_tx_costs'])} | {r['max_conservation_error']:.2e} |"
        )
        report_row = (
            f"| `{pname}` | {_fmt_signed_zero(r['mean_pnl'])} | {r['std_pnl']:.2f} | "
            f"{_fmt_signed_zero(r['sharpe'])} | {_fmt_signed_zero(r['cvar_5'])} | "
            f"{_fmt_signed_zero(r['mean_spread_capture'])} | {_fmt_signed_zero(r['mean_adverse_selection'])} | "
            f"{100.0 * r['sniping_loss_share']:.1f}% | {_fmt_signed_zero(r['mean_leader_tx_costs'])} | "
            f"{r['mean_sniper_fills']:.1f} | {r['mean_hedge_trades']:.1f} |"
        )
        _require_row(readme_text, readme_row, "README.md", errors)
        _require_row(report_text, report_row, "REPORT.md", errors)

    # 5. Exp 2 full-row parity in REPORT.md (8 cols)
    for row in summary["exp2_latency_cliff"]["sweep"]:
        lat = int(row["latency_gap_ms"])
        lat_str = f"{lat:+d} ms" if lat != 0 else "0 ms"
        pols = row["policies"]
        report_row = (
            f"| {lat_str} | "
            f"{_fmt_signed_zero(pols['naive-follower']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['as-follower']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-fv']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-xhedge']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['sharpe'])} | "
            f"{100.0 * pols['full-xdesk']['sniping_loss_share']:.1f}% | "
            f"{_fmt_signed_zero(pols['full-xdesk']['cvar_5'], 1)} |"
        )
        _require_row(report_text, report_row, "REPORT.md", errors)

    # 6. Exp 3 full-row parity in REPORT.md (8 cols)
    regime_labels = {
        "rho_0.30": "`rho = 0.30`",
        "rho_0.60": "`rho = 0.60`",
        "rho_0.85": "`rho = 0.85`",
        "rho_0.95": "`rho = 0.95`",
        "basis_shock": "`basis-shock (rho=0.85)`",
    }
    for reg in summary["exp3_basis_breakdown"]["regimes"]:
        rname = reg["regime"]
        label = regime_labels.get(rname, f"`{rname}`")
        pols = reg["policies"]
        report_row = (
            f"| {label} | "
            f"{_fmt_signed_zero(pols['as-follower']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-fv']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-xhedge']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-xhedge']['cvar_5'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['cvar_5'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['mean_leader_tx_costs'])} |"
        )
        _require_row(report_text, report_row, "REPORT.md", errors)

    # 7. Exp 4 full-row parity in REPORT.md (8 cols)
    for row in summary["exp4_tx_cost_frontier"]["sweep"]:
        fee_s = f"{row['leader_fee_bps']:.0f} bps"
        pols = row["policies"]
        report_row = (
            f"| {fee_s} | "
            f"{_fmt_signed_zero(pols['leader-fv']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-xhedge']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['sharpe'])} | "
            f"{_fmt_signed_zero(pols['leader-xhedge']['mean_leader_tx_costs'])} | "
            f"{_fmt_signed_zero(pols['full-xdesk']['mean_leader_tx_costs'])} | "
            f"{pols['leader-xhedge']['mean_leader_turnover_usd'] / 1000.0:.1f} | "
            f"{pols['full-xdesk']['mean_leader_turnover_usd'] / 1000.0:.1f} |"
        )
        _require_row(report_text, report_row, "REPORT.md", errors)

    # 8. Exp 5 calibration full-row parity in REPORT.md + header metrics in README.md
    ratio_trades = cal["n_leader_trades"] / max(cal["n_follower_trades"], 1)
    epps_str = " / ".join(f"{v:.4f}" for v in cal["epps_corrs"])
    cal_rows = [
        f"| Leader / Follower Instruments | `{cal['leader_instrument']}` / `{cal['follower_instrument']}` |",
        f"| Trade Counts (Leader / Follower) | `{cal['n_leader_trades']:,}` / `{cal['n_follower_trades']:,}` (`{ratio_trades:.1f}x` activity ratio) |",
        f"| Mean Prices (BTC / ETH) | `${cal['leader_mean_price']:,.2f}` / `${cal['follower_mean_price']:,.2f}` |",
        f"| Hayashi-Yoshida Async Correlation $\\hat{{\\rho}}_{{\\text{{HY}}}}$ | `{cal['hy_correlation']:.4f}` |",
        f"| Hayashi-Yoshida Beta $\\hat{{\\beta}}_{{\\text{{HY}}}}$ (BTC $\\to$ ETH) | `{cal['hy_beta']:.4f}` |",
        f"| 5-Second Multi-Lag Dimson OLS Beta | `{cal['dimson_beta_5s']:.4f}` |",
        f"| Empirical CCF Peak (0.25s grid) | `{cal['ccf_peak_value']:.4f}` at `{cal['ccf_peak_lag_s']:.2f} s` |",
        f"| CCF Lead-Lag Asymmetry ($\\sum_{{\\tau \\in (0,2\\text{{s}}]}} - \\sum_{{\\tau \\in [-2\\text{{s}},0)}}$) | `{cal['ccf_asymmetry_pos_minus_neg']:+.4f}` (BTC leads ETH) |",
        f"| Implied Follower Convergence Lag $\\hat{{\\tau}}_{{\\text{{lag}}}}$ | `{cal['implied_tau_lag_s']:.3f} s` |",
        f"| Epps Effect Curve (`0.1s / 0.25s / 0.5s / 1s / 5s`) | `{epps_str}` |",
        f"| Realized Annualized Vol (BTC / ETH / Residual Basis, 5s grid) | `{100.0 * cal['leader_vol_annualized']:.1f}% / {100.0 * cal['follower_vol_annualized']:.1f}% / {100.0 * cal['basis_vol_annualized']:.1f}%` |",
        f"| Residual Basis AR(1) Half-Life | `{cal['basis_half_life_s']:.1f} s` |",
    ]
    for crow in cal_rows:
        _require_row(report_text, crow, "REPORT.md", errors)

    for doc_name, txt in (("REPORT.md", report_text), ("README.md", readme_text)):
        _require_exact(txt, f"{cal['n_leader_trades']:,}", "leader trade count", doc_name, errors)
        _require_exact(txt, f"{cal['n_follower_trades']:,}", "follower trade count", doc_name, errors)
        _require_exact(txt, f"{cal['hy_correlation']:.4f}", "HY correlation", doc_name, errors)
        _require_exact(txt, f"{cal['hy_beta']:.4f}", "HY beta", doc_name, errors)
        _require_exact(txt, f"{cal['duration_s'] / 60.0:.1f}", "duration minutes", doc_name, errors)

    # 9. Exp 5 replay full-row parity in REPORT.md (8 cols)
    for pname in POLICY_NAMES:
        r = replay[pname]
        report_row = (
            f"| `{pname}` | {_fmt_signed_zero(r['total_pnl'])} | "
            f"{_fmt_signed_zero(r['spread_capture'])} | {_fmt_signed_zero(r['adverse_selection'])} | "
            f"{_fmt_signed_zero(r['leader_tx_costs'])} | {int(r['n_sniper_fills'])} | "
            f"{int(r['n_hedge_trades'])} | {r['conservation_error']:.1e} |"
        )
        _require_row(report_text, report_row, "REPORT.md", errors)

    return errors


def main() -> None:
    errs = verify_parity()
    if errs:
        print(f"PARITY CHECK FAILED ({len(errs)} mismatches):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print("PARITY CHECK PASSED: 0 mismatches across JSON results, REPORT.md, README.md, and figures.")


if __name__ == "__main__":
    main()
