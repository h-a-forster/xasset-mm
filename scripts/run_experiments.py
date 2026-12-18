"""Run all 5 reproducible xasset-mm experiments and render 300 DPI figures."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from xasset_mm.calibrate import load_deribit_snapshot
from xasset_mm.experiments import run_all_experiments
from xasset_mm.plotting import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=Path("data/deribit_btc_eth_trades.json"),
        help="Path to saved Deribit BTC/ETH trade snapshot JSON.",
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("results/summary.json"),
        help="Output path for aggregated JSON results.",
    )
    parser.add_argument(
        "--out-calibration",
        type=Path,
        default=Path("results/calibration.json"),
        help="Output path for calibration JSON.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory for 300 DPI PNG figures.",
    )
    parser.add_argument(
        "--n-paths",
        type=int,
        default=400,
        help="Number of paired CRN Monte Carlo paths per experiment cell (default: 400).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 1),
        help="Parallel worker processes for CRN Monte Carlo (default: min(12, cpu_count)).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    snapshot = load_deribit_snapshot(args.snapshot)
    summary = run_all_experiments(snapshot, n_paths=args.n_paths, workers=args.workers)

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.out_calibration.parent.mkdir(parents=True, exist_ok=True)
    args.out_calibration.write_text(
        json.dumps(summary["exp5_deribit_replay"]["calibration"], indent=2),
        encoding="utf-8",
    )

    figs = generate_all_figures(summary, args.figures_dir)
    elapsed = time.perf_counter() - t0
    print(
        f"Completed all 5 experiments (N={args.n_paths} CRN paths/cell) in {elapsed:.1f}s. "
        f"Global max conservation error: {summary['global_max_conservation_error']:.3e}"
    )
    for fig in figs:
        print(f"  rendered: {fig}")


if __name__ == "__main__":
    main()
