"""Verify programmatic 0-mismatch numerical parity between JSON results, REPORT.md, and README.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from xasset_mm.policies import POLICY_NAMES


def _require_substring(text: str, needle: str, doc_name: str, errors: list[str]) -> None:
    if needle not in text:
        errors.append(f"[{doc_name}] Missing exact metric string: {needle!r}")


def verify_parity(
    summary_path: Path = Path("results/summary.json"),
    report_path: Path = Path("REPORT.md"),
    readme_path: Path = Path("README.md"),
    figures_dir: Path = Path("results/figures"),
) -> list[str]:
    """Return a list of parity errors (empty list means 0-mismatch parity)."""
    errors: list[str] = []

    if not summary_path.exists():
        return [f"Missing summary file: {summary_path}"]
    if not report_path.exists():
        return [f"Missing report file: {report_path}"]
    if not readme_path.exists():
        return [f"Missing README file: {readme_path}"]

    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    report_text = report_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # 1. Exact P&L conservation across 100% of paths
    max_err = float(summary["global_max_conservation_error"])
    if max_err >= 1.0e-12:
        errors.append(f"Global conservation error {max_err:.3e} >= 1e-12")

    # 2. All 5 figures exist and are non-empty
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

    # 3. Exp 1 ladder parity in REPORT.md and README.md
    exp1 = summary["exp1_ladder"]["policies"]
    for pname in POLICY_NAMES:
        row = exp1[pname]
        sharpe_s = f"{row['sharpe']:+.2f}"
        cvar_s = f"{row['cvar_5']:+.2f}"
        pnl_s = f"{row['mean_pnl']:+.2f}"
        snipe_s = f"{100.0 * row['sniping_loss_share']:.1f}%"
        _require_substring(report_text, f"| `{pname}` | {pnl_s} |", "REPORT.md", errors)
        _require_substring(report_text, sharpe_s, "REPORT.md", errors)
        _require_substring(report_text, cvar_s, "REPORT.md", errors)
        _require_substring(report_text, snipe_s, "REPORT.md", errors)
        _require_substring(readme_text, f"| `{pname}` | {pnl_s} | {sharpe_s} | {cvar_s} |", "README.md", errors)

    # 4. Exp 2 latency cliff parity in REPORT.md
    for row in summary["exp2_latency_cliff"]["sweep"]:
        lat = int(row["latency_gap_ms"])
        lat_str = f"{lat:+d} ms" if lat != 0 else "0 ms"
        s_lfv = f"{row['policies']['leader-fv']['sharpe']:+.2f}"
        s_xh = f"{row['policies']['leader-xhedge']['sharpe']:+.2f}"
        s_full = f"{row['policies']['full-xdesk']['sharpe']:+.2f}"
        _require_substring(report_text, f"| {lat_str} |", "REPORT.md", errors)
        _require_substring(report_text, s_lfv, "REPORT.md", errors)
        _require_substring(report_text, s_xh, "REPORT.md", errors)
        _require_substring(report_text, s_full, "REPORT.md", errors)

    # 5. Exp 3 correlation & basis breakdown parity in REPORT.md
    for reg in summary["exp3_basis_breakdown"]["regimes"]:
        p_xh = reg["policies"]["leader-xhedge"]
        p_full = reg["policies"]["full-xdesk"]
        _require_substring(report_text, f"{p_xh['sharpe']:+.2f}", "REPORT.md", errors)
        _require_substring(report_text, f"{p_full['sharpe']:+.2f}", "REPORT.md", errors)
        _require_substring(report_text, f"{p_full['cvar_5']:+.2f}", "REPORT.md", errors)

    # 6. Exp 4 transaction-cost frontier parity in REPORT.md
    for row in summary["exp4_tx_cost_frontier"]["sweep"]:
        fee_s = f"{row['leader_fee_bps']:.0f} bps"
        s_fv = f"{row['policies']['leader-fv']['sharpe']:+.2f}"
        s_xh = f"{row['policies']['leader-xhedge']['sharpe']:+.2f}"
        s_full = f"{row['policies']['full-xdesk']['sharpe']:+.2f}"
        _require_substring(report_text, f"| {fee_s} | {s_fv} | {s_xh} | {s_full} |", "REPORT.md", errors)

    # 7. Exp 5 Deribit calibration & real-tape replay parity in REPORT.md & README.md
    cal = summary["exp5_deribit_replay"]["calibration"]
    hy_corr_s = f"{cal['hy_correlation']:.4f}"
    hy_beta_s = f"{cal['hy_beta']:.4f}"
    dimson_s = f"{cal['dimson_beta_5s']:.4f}"
    asym_s = f"{cal['ccf_asymmetry_pos_minus_neg']:+.4f}"
    for doc_name, txt in (("REPORT.md", report_text), ("README.md", readme_text)):
        _require_substring(txt, f"{cal['n_leader_trades']:,}", doc_name, errors)
        _require_substring(txt, f"{cal['n_follower_trades']:,}", doc_name, errors)
        _require_substring(txt, hy_corr_s, doc_name, errors)
        _require_substring(txt, hy_beta_s, doc_name, errors)
    _require_substring(report_text, dimson_s, "REPORT.md", errors)
    _require_substring(report_text, asym_s, "REPORT.md", errors)

    replay = summary["exp5_deribit_replay"]["replay_policies"]
    for pname in POLICY_NAMES:
        r = replay[pname]
        _require_substring(
            report_text,
            f"| `{pname}` | {r['total_pnl']:+.2f} | {r['spread_capture']:+.2f} | {r['adverse_selection']:+.2f} |",
            "REPORT.md",
            errors,
        )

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
