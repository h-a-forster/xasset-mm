"""Fetch bounded public Deribit BTC-PERPETUAL and ETH-PERPETUAL trade history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xasset_mm.calibrate import calibrate_from_snapshot, calibration_to_dict, fetch_deribit_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/deribit_btc_eth_trades.json"),
        help="Destination path for compact Deribit trade snapshot JSON.",
    )
    parser.add_argument(
        "--cal-output",
        type=Path,
        default=Path("results/calibration.json"),
        help="Destination path for empirical calibration summary JSON.",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=50.0,
        help="Lookback window in minutes (default: 50).",
    )
    args = parser.parse_args()

    snap = fetch_deribit_snapshot(args.output, window_minutes=args.minutes)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    cal = calibrate_from_snapshot(snap)

    args.cal_output.parent.mkdir(parents=True, exist_ok=True)
    args.cal_output.write_text(json.dumps(calibration_to_dict(cal), indent=2), encoding="utf-8")

    print(
        f"Fetched {cal.n_leader_trades} BTC-PERPETUAL and {cal.n_follower_trades} ETH-PERPETUAL "
        f"trades over {cal.duration_s:.1f}s ({size_mb:.2f} MB)"
    )
    print(
        f"HY corr={cal.hy_correlation:.4f}, HY beta={cal.hy_beta:.4f}, "
        f"Dimson 5s beta={cal.dimson_beta_5s:.4f}, "
        f"CCF peak={cal.ccf_peak_value:.4f} at lag={cal.ccf_peak_lag_s:+.2f}s, "
        f"HY-LL peak={cal.hy_ll_peak_corr:.4f} at theta={cal.hy_ll_peak_theta_s:+.2f}s"
    )
    print(
        f"Vols (ann): BTC={100*cal.leader_vol_annualized:.1f}%, "
        f"ETH={100*cal.follower_vol_annualized:.1f}%, "
        f"Basis={100*cal.basis_vol_annualized:.1f}% (half-life={cal.basis_half_life_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
