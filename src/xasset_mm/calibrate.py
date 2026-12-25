"""Real Deribit BTC-PERPETUAL vs ETH-PERPETUAL lead-lag calibration and tape replay.

Implements:
- Bounded free public Deribit REST trade history fetcher
  (``public/get_last_trades_by_instrument_and_time``)
- Empirical Cross-Correlation Function CCF(tau) across lags tau in [-5s, +5s]
- Epps effect curve across sampling horizons dt in {0.1, 0.25, 0.5, 1.0, 5.0}s
- Exact vectorized Hayashi-Yoshida (2005) asynchronous covariance/correlation
  and Hoffmann-Rosenbaum-Yoshida (2013) lead-lag contrast U(theta)
- Empirical lead-lag beta (Hayashi-Yoshida + 5s Dimson multi-lag OLS)
- Realized residual basis volatility and OU half-life
- Strictly causal real-tape replay of all 5 policies with exact <1e-12 P&L conservation
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from xasset_mm.accounting import MultiAssetLedger
from xasset_mm.policies import POLICY_NAMES, make_policy
from xasset_mm.types import (
    CalibrationResult,
    FillEvent,
    MarketParams,
    Observation,
    PathSummary,
    PolicyConfig,
)

DERIBIT_BASE_URL = "https://www.deribit.com/api/v2/public/get_last_trades_by_instrument_and_time"
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0


def fetch_instrument_trades(
    instrument_name: str,
    start_ts_ms: int,
    end_ts_ms: int,
    *,
    max_trades: int = 15000,
    pause_s: float = 0.08,
    timeout_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch bounded public Deribit trades in [start_ts_ms, end_ts_ms] via REST pagination.

    Stores compact dicts ``{"ts": int, "p": float, "a": float, "d": "b"|"s"}`` to keep
    saved JSON snapshots well under 5 MB.
    """
    collected: dict[str, dict[str, Any]] = {}
    cursor_end = int(end_ts_ms)
    start_ms = int(start_ts_ms)

    while cursor_end > start_ms and len(collected) < max_trades:
        params = urllib.parse.urlencode(
            {
                "instrument_name": instrument_name,
                "start_timestamp": start_ms,
                "end_timestamp": cursor_end,
                "count": 1000,
                "include_old": "true",
                "sorting": "desc",
            }
        )
        url = f"{DERIBIT_BASE_URL}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "xasset-mm/0.1"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if "error" in payload and payload["error"] is not None:
            raise RuntimeError(f"Deribit API error for {instrument_name}: {payload['error']}")

        result = payload.get("result", {})
        trades = result.get("trades", [])
        if not trades:
            break

        oldest_ts = cursor_end
        new_added = 0
        for tr in trades:
            tid = str(tr["trade_id"])
            ts = int(tr["timestamp"])
            px = float(tr["price"])
            amt = float(tr["amount"])
            direction = tr.get("direction")
            if not (math.isfinite(px) and px > 0.0 and math.isfinite(amt) and amt > 0.0):
                continue
            if direction not in ("buy", "sell"):
                continue
            if ts < oldest_ts:
                oldest_ts = ts
            if tid not in collected:
                collected[tid] = {
                    "ts": ts,
                    "p": px,
                    "a": amt,
                    "d": "b" if direction == "buy" else "s",
                }
                new_added += 1

        if not result.get("has_more", False) or new_added == 0:
            break
        # Keep oldest_ts inclusive when moving backwards so boundary-millisecond trades
        # split across 1000-trade pages are not skipped (deduplicated via trade_id).
        cursor_end = oldest_ts if oldest_ts < cursor_end else oldest_ts - 1
        if pause_s > 0.0:
            time.sleep(pause_s)

    out = list(collected.values())
    out.sort(key=lambda r: r["ts"])
    return out


def fetch_deribit_snapshot(
    output_path: Path,
    *,
    window_minutes: float = 45.0,
    max_trades_per_leg: int = 35000,
) -> dict[str, Any]:
    """Fetch a bounded public BTC-PERPETUAL + ETH-PERPETUAL snapshot and write JSON."""
    end_ms = int(time.time() * 1000)
    start_ms = int(end_ms - window_minutes * 60.0 * 1000.0)

    btc_trades = fetch_instrument_trades(
        "BTC-PERPETUAL", start_ms, end_ms, max_trades=max_trades_per_leg
    )
    eth_trades = fetch_instrument_trades(
        "ETH-PERPETUAL", start_ms, end_ms, max_trades=max_trades_per_leg
    )

    if not btc_trades or not eth_trades:
        raise RuntimeError(
            f"Deribit fetch returned insufficient trades: BTC={len(btc_trades)}, ETH={len(eth_trades)}"
        )

    # Align to overlapping time window so both series cover identical wall-clock bounds
    overlap_start = max(btc_trades[0]["ts"], eth_trades[0]["ts"])
    overlap_end = min(btc_trades[-1]["ts"], eth_trades[-1]["ts"])
    if overlap_end <= overlap_start:
        raise RuntimeError(
            f"Deribit BTC/ETH trade windows do not overlap: "
            f"overlap_start={overlap_start}, overlap_end={overlap_end}"
        )
    btc_trades = [t for t in btc_trades if overlap_start <= t["ts"] <= overlap_end]
    eth_trades = [t for t in eth_trades if overlap_start <= t["ts"] <= overlap_end]
    if not btc_trades or not eth_trades:
        raise RuntimeError(
            f"Deribit overlapping window has insufficient trades: "
            f"BTC={len(btc_trades)}, ETH={len(eth_trades)}"
        )

    snapshot = {
        "source": "deribit_public_rest",
        "leader_instrument": "BTC-PERPETUAL",
        "follower_instrument": "ETH-PERPETUAL",
        "start_ts_ms": overlap_start,
        "end_ts_ms": overlap_end,
        "duration_s": (overlap_end - overlap_start) / 1000.0,
        "leader_trades": btc_trades,
        "follower_trades": eth_trades,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    return snapshot


def load_deribit_snapshot(path: Path) -> dict[str, Any]:
    """Load a saved Deribit trade snapshot JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def collapse_same_timestamp_trades(
    trades: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse simultaneous millisecond trades into strictly increasing (ts_s, vwap_price)."""
    if not trades:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Validate trade records before sorting/aggregating so NaN/Inf/non-positive prints fail loudly
    parsed: list[tuple[int, float, float]] = []
    for idx, tr in enumerate(trades):
        raw_ts = tr["ts"]
        if isinstance(raw_ts, float) and not math.isfinite(raw_ts):
            raise ValueError(f"Non-finite timestamp at trade index {idx}: {raw_ts!r}")
        ts = int(raw_ts)
        p = float(tr["p"])
        a_raw = tr.get("a", 1.0)
        a = float(a_raw)
        if not (math.isfinite(p) and p > 0.0):
            raise ValueError(f"Invalid trade price at index {idx}: {p!r}")
        if not (math.isfinite(a) and a > 0.0):
            raise ValueError(f"Invalid trade amount at index {idx}: {a!r}")
        parsed.append((ts, p, a))

    # Guarantee chronological ordering without mutating the caller's list
    is_sorted = all(parsed[i][0] <= parsed[i + 1][0] for i in range(len(parsed) - 1))
    ordered = parsed if is_sorted else sorted(parsed, key=lambda r: r[0])

    ts_list: list[float] = []
    px_list: list[float] = []
    cur_ts = ordered[0][0]
    w_sum = 0.0
    pw_sum = 0.0

    for ts, p, a in ordered:
        if ts == cur_ts:
            w_sum += a
            pw_sum += p * a
        else:
            ts_list.append(cur_ts / 1000.0)
            px_list.append(pw_sum / w_sum)
            cur_ts = ts
            w_sum = a
            pw_sum = p * a

    ts_list.append(cur_ts / 1000.0)
    px_list.append(pw_sum / w_sum)
    return np.asarray(ts_list, dtype=np.float64), np.asarray(px_list, dtype=np.float64)


def hayashi_yoshida_covariance(
    t_leader: np.ndarray,
    log_leader: np.ndarray,
    t_follower: np.ndarray,
    log_follower: np.ndarray,
    theta_s: float = 0.0,
) -> float:
    """Exact Hayashi-Yoshida (2005) / Hoffmann-Rosenbaum-Yoshida (2013) lead-lag covariance.

    Computes
        U(theta) = sum_{i,j} r_i^L * r_j^F * 1{ (t_{i-1}+theta, t_i+theta] cap (s_{j-1}, s_j] != empty }

    Positive ``theta_s > 0`` shifts the leader forward in time, so a peak at
    ``theta_s > 0`` indicates that the leader leads the follower by ``theta_s`` seconds.
    """
    if len(t_leader) != len(log_leader) or len(t_follower) != len(log_follower):
        raise ValueError("Timestamp and log-price arrays must have matching lengths.")
    if not math.isfinite(theta_s):
        raise ValueError(f"theta_s must be finite, got {theta_s!r}")
    if (
        not np.all(np.isfinite(t_leader))
        or not np.all(np.isfinite(log_leader))
        or not np.all(np.isfinite(t_follower))
        or not np.all(np.isfinite(log_follower))
    ):
        raise ValueError("Inputs to hayashi_yoshida_covariance must be finite.")
    if len(t_leader) < 2 or len(t_follower) < 2:
        return 0.0
    if np.any(np.diff(t_leader) < 0.0) or np.any(np.diff(t_follower) < 0.0):
        raise ValueError("Timestamps passed to hayashi_yoshida_covariance must be non-decreasing.")

    # Re-zero to a common origin to avoid epoch-scale float64 ULP loss on non-dyadic theta_s
    t0 = min(float(t_leader[0]), float(t_follower[0]))
    tl_rel = t_leader - t0
    tf_rel = t_follower - t0
    # When inputs are Unix-epoch float64 seconds (~1e9, ULP ~2.4e-7s), round relative
    # timestamps to 1e-6s (1 microsecond) to eliminate epoch representation jitter on exact ties.
    if abs(t0) > 1.0e6:
        tl_rel = np.round(tl_rel, 6)
        tf_rel = np.round(tf_rel, 6)

    a = tl_rel[:-1] + theta_s
    b = tl_rel[1:] + theta_s
    s_start = tf_rel[:-1]
    s_end = tf_rel[1:]

    # Use a tiny tie-breaking tolerance strictly smaller than 1e-6s when shifting by non-dyadic theta
    tol = 1.0e-11
    # Zero-length intervals (t, t] are empty sets and contribute zero overlap by definition
    r_l = np.where(b > a + tol, np.diff(log_leader), 0.0)
    r_f = np.where(s_end > s_start + tol, np.diff(log_follower), 0.0)

    # Follower interval k overlaps (a_i, b_i] iff s_end[k] > a_i AND s_start[k] < b_i
    j_start = np.searchsorted(s_end, a + tol, side="right")
    j_end = np.searchsorted(s_start, b - tol, side="left")

    csum_f = np.empty(len(r_f) + 1, dtype=np.float64)
    csum_f[0] = 0.0
    np.cumsum(r_f, out=csum_f[1:])

    valid = (b > a + tol) & (j_end > j_start)
    if not np.any(valid):
        return 0.0
    overlap_sum = csum_f[j_end[valid]] - csum_f[j_start[valid]]
    return float(math.fsum((r_l[valid] * overlap_sum).tolist()))


def hayashi_yoshida_correlation(
    t_leader: np.ndarray,
    log_leader: np.ndarray,
    t_follower: np.ndarray,
    log_follower: np.ndarray,
    theta_s: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return (hy_cov, hy_corr, hy_var_leader, hy_var_follower) at lead-lag shift theta_s."""
    cov = hayashi_yoshida_covariance(t_leader, log_leader, t_follower, log_follower, theta_s=theta_s)
    if len(t_leader) < 2 or len(t_follower) < 2:
        return 0.0, 0.0, 0.0, 0.0
    # Match covariance convention: zero-length duplicate-timestamp intervals contribute zero
    r_l = np.where(np.diff(t_leader) > 0.0, np.diff(log_leader), 0.0)
    r_f = np.where(np.diff(t_follower) > 0.0, np.diff(log_follower), 0.0)
    var_l = float(math.fsum((r_l * r_l).tolist()))
    var_f = float(math.fsum((r_f * r_f).tolist()))
    if var_l <= 0.0 or var_f <= 0.0:
        return cov, 0.0, var_l, var_f
    denom = math.sqrt(var_l * var_f)
    raw = cov / denom if denom > 0.0 else 0.0
    corr = max(-1.0, min(1.0, raw)) if math.isfinite(raw) else 0.0
    return cov, corr, var_l, var_f


def build_causal_grid(
    t_leader: np.ndarray,
    p_leader: np.ndarray,
    t_follower: np.ndarray,
    p_follower: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal forward-filled (grid_t, leader_grid, follower_grid)."""
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}")
    if len(t_leader) == 0 or len(t_follower) == 0:
        raise ValueError("Cannot build causal grid from empty trade series.")
    if len(t_leader) != len(p_leader) or len(t_follower) != len(p_follower):
        raise ValueError("Timestamp and price arrays must have matching lengths.")
    if (
        not np.all(np.isfinite(t_leader))
        or not np.all(np.isfinite(p_leader))
        or not np.all(np.isfinite(t_follower))
        or not np.all(np.isfinite(p_follower))
    ):
        raise ValueError("Inputs to build_causal_grid must be finite.")
    if np.any(p_leader <= 0.0) or np.any(p_follower <= 0.0):
        raise ValueError("Prices passed to build_causal_grid must be strictly positive.")
    if np.any(np.diff(t_leader) < 0.0) or np.any(np.diff(t_follower) < 0.0):
        raise ValueError("Timestamps passed to build_causal_grid must be non-decreasing.")

    t_start = max(float(t_leader[0]), float(t_follower[0]))
    t_end = min(float(t_leader[-1]), float(t_follower[-1]))
    if t_end <= t_start:
        raise ValueError(
            f"Leader and follower time series have no positive overlap: "
            f"t_start={t_start}, t_end={t_end}"
        )

    # Re-zero to t_start with ULP-aware tolerance so non-dyadic dt (e.g. 0.1s)
    # at Unix epoch scale (~1e9s, ULP ~2.4e-7s) never drops exact-boundary points or prints.
    span = t_end - t_start
    tl_rel = t_leader - t_start
    tf_rel = t_follower - t_start
    if max(abs(t_start), abs(t_end)) > 1.0e6:
        span = round(span, 6)
        tl_rel = np.round(tl_rel, 6)
        tf_rel = np.round(tf_rel, 6)
    eps = 1.0e-9
    n_grid = int(math.floor(span / dt + eps)) + 1
    grid_rel = np.arange(n_grid, dtype=np.float64) * dt

    # Strictly causal: index of last trade with timestamp <= grid_t (up to float64 rounding eps)
    idx_l = np.clip(np.searchsorted(tl_rel, grid_rel + eps, side="right") - 1, 0, len(p_leader) - 1)
    idx_f = np.clip(
        np.searchsorted(tf_rel, grid_rel + eps, side="right") - 1, 0, len(p_follower) - 1
    )
    grid_t = t_start + grid_rel
    return grid_t, p_leader[idx_l], p_follower[idx_f]


def compute_ccf(
    r_leader: np.ndarray,
    r_follower: np.ndarray,
    dt: float,
    max_lag_s: float = 5.0,
) -> tuple[list[float], list[float]]:
    """Compute empirical cross-correlation CCF(tau) = Corr(r_L(t), r_F(t + tau)).

    Positive tau > 0 means leader leads follower by tau seconds.
    """
    if not (math.isfinite(dt) and dt > 0.0) or not (math.isfinite(max_lag_s) and max_lag_s >= 0.0):
        raise ValueError("dt must be > 0 and max_lag_s must be >= 0 (finite).")
    if len(r_leader) != len(r_follower):
        raise ValueError("Return arrays passed to compute_ccf must have matching lengths.")
    if not np.all(np.isfinite(r_leader)) or not np.all(np.isfinite(r_follower)):
        raise ValueError("Return arrays passed to compute_ccf must be finite.")

    max_k = int(round(max_lag_s / dt))
    lags: list[float] = []
    vals: list[float] = []

    n = len(r_leader)
    if n < 2:
        for k in range(-max_k, max_k + 1):
            lags.append(round(k * dt, 6))
            vals.append(0.0)
        return lags, vals

    rl = r_leader - np.mean(r_leader)
    rf = r_follower - np.mean(r_follower)
    std_l = float(np.std(rl))
    std_f = float(np.std(rf))
    denom = std_l * std_f

    for k in range(-max_k, max_k + 1):
        lags.append(round(k * dt, 6))
        if denom <= 1e-30 or abs(k) >= n:
            vals.append(0.0)
            continue
        if k > 0:
            c = float(np.mean(rl[:-k] * rf[k:])) / denom
        elif k < 0:
            c = float(np.mean(rl[-k:] * rf[:k])) / denom
        else:
            c = float(np.mean(rl * rf)) / denom
        vals.append(max(-1.0, min(1.0, c)) if math.isfinite(c) else 0.0)
    return lags, vals


def calibrate_from_snapshot(snapshot: dict[str, Any]) -> CalibrationResult:
    """Compute full empirical lead-lag calibration from a Deribit trade snapshot."""
    t_l, p_l = collapse_same_timestamp_trades(snapshot["leader_trades"])
    t_f, p_f = collapse_same_timestamp_trades(snapshot["follower_trades"])
    if len(t_l) < 20 or len(t_f) < 20:
        raise ValueError("Need at least 20 distinct timestamps per instrument to calibrate.")

    log_l = np.log(p_l)
    log_f = np.log(p_f)
    t_start = max(float(t_l[0]), float(t_f[0]))
    t_end = min(float(t_l[-1]), float(t_f[-1]))
    if t_end <= t_start:
        raise ValueError(
            f"Leader and follower snapshots have no positive overlap: "
            f"t_start={t_start}, t_end={t_end}"
        )
    duration_s = t_end - t_start

    # 1. Exact Hayashi-Yoshida covariance, correlation, beta at theta = 0
    hy_cov, hy_corr, hy_var_l, hy_var_f = hayashi_yoshida_correlation(t_l, log_l, t_f, log_f, 0.0)
    hy_beta = hy_cov / max(hy_var_l, 1e-30)

    # 2. Lead-lag Hayashi-Yoshida U(theta) across theta in [-5s, +5s]
    thetas = [round(-5.0 + 0.25 * i, 4) for i in range(41)]
    hy_ll_corr = [
        hayashi_yoshida_correlation(t_l, log_l, t_f, log_f, theta_s=th)[1] for th in thetas
    ]
    peak_hy_idx = int(np.argmax(hy_ll_corr))
    hy_ll_peak_theta = thetas[peak_hy_idx]
    hy_ll_peak_val = hy_ll_corr[peak_hy_idx]

    # 3. Empirical CCF(tau) on 0.25s grid across tau in [-5s, +5s]
    dt_ccf = 0.25
    _, g_l_250, g_f_250 = build_causal_grid(t_l, p_l, t_f, p_f, dt_ccf)
    r_l_250 = np.diff(np.log(g_l_250))
    r_f_250 = np.diff(np.log(g_f_250))
    ccf_lags, ccf_vals = compute_ccf(r_l_250, r_f_250, dt_ccf, max_lag_s=5.0)

    peak_ccf_idx = int(np.argmax(ccf_vals))
    ccf_peak_lag = ccf_lags[peak_ccf_idx]
    ccf_peak_val = ccf_vals[peak_ccf_idx]
    pos_sum = math.fsum(v for lag, v in zip(ccf_lags, ccf_vals, strict=True) if 0.0 < lag <= 2.0)
    neg_sum = math.fsum(v for lag, v in zip(ccf_lags, ccf_vals, strict=True) if -2.0 <= lag < 0.0)
    ccf_asym = pos_sum - neg_sum

    # 4. Epps effect across sampling grids dt in {0.1, 0.25, 0.5, 1.0, 5.0}s
    epps_grids = [0.1, 0.25, 0.5, 1.0, 5.0]
    epps_corrs: list[float] = []
    for g_dt in epps_grids:
        _, gl, gf = build_causal_grid(t_l, p_l, t_f, p_f, g_dt)
        rl_g = np.diff(np.log(gl))
        rf_g = np.diff(np.log(gf))
        if len(rl_g) > 5 and np.std(rl_g) > 0 and np.std(rf_g) > 0:
            epps_corrs.append(float(np.corrcoef(rl_g, rf_g)[0, 1]))
        else:
            epps_corrs.append(0.0)

    # 5. Realized volatilities (5s grid avoids ETH 1s print-sparsity attenuation)
    #    & 5s multi-lag Dimson beta on 1s grid
    _, g_l_1s, g_f_1s = build_causal_grid(t_l, p_l, t_f, p_f, 1.0)
    rl_1s = np.diff(np.log(g_l_1s))
    rf_1s = np.diff(np.log(g_f_1s))

    _, g_l_5s, g_f_5s = build_causal_grid(t_l, p_l, t_f, p_f, 5.0)
    rl_5s = np.diff(np.log(g_l_5s))
    rf_5s = np.diff(np.log(g_f_5s))
    sigma_l_s = (
        float(np.std(rl_5s)) / math.sqrt(5.0) if len(rl_5s) > 4 else math.sqrt(hy_var_l / duration_s)
    )
    sigma_f_s = (
        float(np.std(rf_5s)) / math.sqrt(5.0) if len(rf_5s) > 4 else math.sqrt(hy_var_f / duration_s)
    )

    # 5s multi-lag Dimson (1979) multivariate OLS beta:
    # r_F(t) = c + sum_{k=0..5} beta_k * r_L(t-k) + eps_t, beta_Dimson = sum_k beta_k
    max_d = min(5, max(len(rl_1s) // 4, 0))
    if len(rl_1s) > max_d + 2:
        y_ols = rf_1s[max_d:]
        x_ols = np.column_stack(
            [np.ones(len(y_ols), dtype=np.float64)]
            + [rl_1s[max_d - k : len(rl_1s) - k] for k in range(max_d + 1)]
        )
        coef, *_ = np.linalg.lstsq(x_ols, y_ols, rcond=None)
        dimson_beta = float(math.fsum(coef[1:].tolist()))
    else:
        dimson_beta = 0.0

    # 6. Realized residual log-basis volatility (consistent 5s grid) & AR(1) half-life on 1s grid
    beta_use = hy_beta if 0.1 < hy_beta < 3.0 else max(0.5, min(2.0, dimson_beta))
    log_gl_5s = np.log(g_l_5s)
    log_gf_5s = np.log(g_f_5s)
    basis_5s = (log_gf_5s - log_gf_5s[0]) - beta_use * (log_gl_5s - log_gl_5s[0])
    dbasis_5s = np.diff(basis_5s)
    basis_vol_s = (
        float(np.std(dbasis_5s)) / math.sqrt(5.0) if len(dbasis_5s) > 4 else 1e-4
    )

    log_gl_1s = np.log(g_l_1s)
    log_gf_1s = np.log(g_f_1s)
    basis_1s = (log_gf_1s - log_gf_1s[0]) - beta_use * (log_gl_1s - log_gl_1s[0])
    basis_1s_centered = basis_1s - np.mean(basis_1s)

    if len(basis_1s_centered) > 5 and float(np.var(basis_1s_centered[:-1])) > 1e-16:
        phi = float(
            np.dot(basis_1s_centered[:-1], basis_1s_centered[1:])
            / np.dot(basis_1s_centered[:-1], basis_1s_centered[:-1])
        )
        phi = max(0.05, min(0.998, phi))
        half_life_s = math.log(2.0) / (-math.log(phi))
    else:
        half_life_s = 60.0

    # 7. Empirical jump detection on 1s leader returns (|r| > 3 * sigma)
    abs_rl = np.abs(rl_1s)
    jump_thresh = max(3.0 * sigma_l_s, 3.0e-4)
    jumps = rl_1s[abs_rl > jump_thresh]
    jump_int = max(0.005, float(len(jumps)) / max(len(rl_1s), 1))
    jump_std = float(np.std(jumps)) if len(jumps) >= 3 else max(3.5 * sigma_l_s, 0.0008)

    # Implied follower convergence lag tau_lag_s from CCF decay ratio CCF(+dt)/CCF(0)
    idx_zero = ccf_lags.index(0.0) if 0.0 in ccf_lags else peak_ccf_idx
    c0 = ccf_vals[idx_zero]
    c1 = ccf_vals[idx_zero + 1] if idx_zero + 1 < len(ccf_vals) else 0.0
    if ccf_peak_lag > 0.0:
        implied_tau = max(0.15, min(1.5, ccf_peak_lag))
    elif c0 > 0.05 and 0.02 < c1 < c0:
        implied_tau = max(0.15, min(1.5, -dt_ccf / math.log(c1 / c0)))
    else:
        implied_tau = 0.35

    return CalibrationResult(
        leader_instrument=str(snapshot.get("leader_instrument", "BTC-PERPETUAL")),
        follower_instrument=str(snapshot.get("follower_instrument", "ETH-PERPETUAL")),
        start_ts_ms=int(round(t_start * 1000.0)),
        end_ts_ms=int(round(t_end * 1000.0)),
        duration_s=duration_s,
        n_leader_trades=len(snapshot["leader_trades"]),
        n_follower_trades=len(snapshot["follower_trades"]),
        leader_mean_price=float(np.mean(p_l)),
        follower_mean_price=float(np.mean(p_f)),
        leader_vol_per_sqrt_s=sigma_l_s,
        follower_vol_per_sqrt_s=sigma_f_s,
        leader_vol_annualized=sigma_l_s * math.sqrt(SECONDS_PER_YEAR),
        follower_vol_annualized=sigma_f_s * math.sqrt(SECONDS_PER_YEAR),
        hy_covariance=hy_cov,
        hy_correlation=hy_corr,
        hy_beta=hy_beta,
        dimson_beta_5s=dimson_beta,
        ccf_lags_s=ccf_lags,
        ccf_values=ccf_vals,
        ccf_peak_lag_s=ccf_peak_lag,
        ccf_peak_value=ccf_peak_val,
        ccf_asymmetry_pos_minus_neg=ccf_asym,
        hy_ll_thetas_s=thetas,
        hy_ll_corr=hy_ll_corr,
        hy_ll_peak_theta_s=hy_ll_peak_theta,
        hy_ll_peak_corr=hy_ll_peak_val,
        epps_grids_s=epps_grids,
        epps_corrs=epps_corrs,
        basis_vol_per_sqrt_s=basis_vol_s,
        basis_vol_annualized=basis_vol_s * math.sqrt(SECONDS_PER_YEAR),
        basis_half_life_s=half_life_s,
        implied_tau_lag_s=implied_tau,
        leader_jump_intensity_per_s=jump_int,
        leader_jump_std=jump_std,
    )


def calibrated_market_params(cal: CalibrationResult) -> MarketParams:
    """Construct baseline MarketParams anchored to empirical Deribit BTC/ETH calibration."""
    # Ensure well-scaled realistic microstructure parameters anchored to empirical Deribit levels
    sigma_l = max(cal.leader_vol_per_sqrt_s, 8.0e-5)
    sigma_f = max(cal.follower_vol_per_sqrt_s, 1.0e-4)
    rho = max(0.55, min(0.95, cal.hy_correlation if cal.hy_correlation > 0.3 else 0.85))
    kappa_b = math.log(2.0) / max(15.0, min(180.0, cal.basis_half_life_s))
    return MarketParams(
        dt=0.25,
        horizon_s=300.0,
        leader_p0=round(cal.leader_mean_price, 2),
        follower_p0=round(cal.follower_mean_price, 2),
        sigma_leader=sigma_l,
        sigma_follower=sigma_f,
        rho=rho,
        kappa_basis=kappa_b,
        tau_lag_s=max(0.25, min(0.75, cal.implied_tau_lag_s)),
        jump_intensity=0.075,
        jump_std=0.00165,
        latency_gap_ms=5.0,
        latency_jitter_ms=8.0,
        sniper_cost_bps=1.5,
        sniper_arrival_prob=0.90,
        sniper_lot_mult=2.0,
        noise_arrival_rate=1.1,
        fill_decay_bps=3.5,
        follower_lot_usd=1000.0,
        leader_fee_bps=2.0,
    )


def replay_real_tape(
    snapshot: dict[str, Any],
    cal: CalibrationResult,
    *,
    dt: float = 0.5,
    latency_gap_ms: float = 5.0,
    leader_fee_bps: float = 2.0,
    sniper_cost_bps: float = 1.5,
    markout_horizon_s: float = 2.0,
    follower_lot_usd: float = 1000.0,
    seed: int = 202601,
) -> dict[str, PathSummary]:
    """Strictly causal replay of all 5 policies on the real Deribit BTC/ETH trade tape.

    Policies AND cross-venue snipers observe ONLY past-or-present real Deribit prints
    at each step ``t`` (zero future lookahead in fills, inventories, or quotes).
    Execution combines real ETH trade-flow arrival intensity in each bucket with
    causal cross-venue sniping driven by contemporaneous BTC-to-ETH staleness.
    Realized ``markout_horizon_s`` ETH prints are used solely for ex-post markout
    attribution inside ``MultiAssetLedger`` (exact P&L conservation <1e-12).
    """
    for name, val in (
        ("dt", dt),
        ("latency_gap_ms", latency_gap_ms),
        ("leader_fee_bps", leader_fee_bps),
        ("sniper_cost_bps", sniper_cost_bps),
        ("markout_horizon_s", markout_horizon_s),
        ("follower_lot_usd", follower_lot_usd),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}")
    if dt <= 0.0 or markout_horizon_s <= 0.0 or follower_lot_usd <= 0.0:
        raise ValueError("dt, markout_horizon_s, and follower_lot_usd must be > 0.")
    if leader_fee_bps < 0.0 or sniper_cost_bps < 0.0:
        raise ValueError("leader_fee_bps and sniper_cost_bps must be >= 0.")

    t_l, p_l = collapse_same_timestamp_trades(snapshot["leader_trades"])
    t_f, p_f = collapse_same_timestamp_trades(snapshot["follower_trades"])
    grid_t, g_l, g_f = build_causal_grid(t_l, p_l, t_f, p_f, dt)

    n = len(grid_t) - 1
    if n < 20:
        raise ValueError("Tape too short for replay.")

    # Count actual ETH prints per step bucket to drive authentic real-tape flow intensity
    raw_eth_ts = np.array([int(tr["ts"]) / 1000.0 for tr in snapshot["follower_trades"]], dtype=np.float64)
    raw_eth_dir = np.array([1 if tr.get("d") == "b" else -1 for tr in snapshot["follower_trades"]])
    t0_grid = float(grid_t[0])
    grid_rel = grid_t - t0_grid
    bucket_idx = np.searchsorted(grid_rel, (raw_eth_ts - t0_grid) + 1.0e-9, side="right") - 1
    buy_counts = np.zeros(n, dtype=np.int64)
    sell_counts = np.zeros(n, dtype=np.int64)
    for b_i, d_i in zip(bucket_idx, raw_eth_dir, strict=True):
        if 0 <= b_i < n:
            if d_i > 0:
                buy_counts[b_i] += 1
            else:
                sell_counts[b_i] += 1

    # Strictly causal leader-driven staleness series for cross-venue sniper valuation (uses ONLY <= t).
    # Decays on markout_horizon_s (2.0s, matching empirical ETH inter-print spacing ~1.4s) and clears
    # immediately as ETH prints catch up in the leader's direction.
    sniper_decay = math.exp(-dt / markout_horizon_s)
    f_sniper = np.empty(n + 1, dtype=np.float64)
    f_sniper[0] = float(g_f[0])
    sniper_gap = 0.0
    for t in range(1, n + 1):
        dx_l = math.log(float(g_l[t]) / float(g_l[t - 1]))
        dy_f = math.log(float(g_f[t]) / float(g_f[t - 1]))
        sniper_gap = sniper_decay * sniper_gap + dx_l
        # Subtract follower catch-up in the same direction without creating reverse staleness
        if sniper_gap > 0.0 and dy_f > 0.0:
            sniper_gap = max(0.0, sniper_gap - dy_f)
        elif sniper_gap < 0.0 and dy_f < 0.0:
            sniper_gap = min(0.0, sniper_gap - dy_f)
        f_sniper[t] = float(g_f[t]) * math.exp(sniper_gap)

    # Ex-post markout benchmark strictly for post-trade attribution (NEVER used in fills or quotes)
    h_steps = max(1, int(round(markout_horizon_s / dt)))
    f_markout = np.empty(n + 1, dtype=np.float64)
    for t in range(n + 1):
        t_h = min(n, t + h_steps)
        f_markout[t] = g_f[t_h]

    # CRN uniform draws shared across all 5 policies on the real tape
    rng = np.random.default_rng(seed)
    u_noise_bid = rng.random(n)
    u_noise_ask = rng.random(n)
    z_race = rng.standard_normal(n)

    lot_qty = follower_lot_usd / float(g_f[0])
    beta_ref = cal.hy_beta if 0.1 < cal.hy_beta < 3.0 else 1.0
    sniper_edge = sniper_cost_bps * 1.0e-4
    leader_fee_frac = leader_fee_bps * 1.0e-4
    jitter = 8.0

    results: dict[str, PathSummary] = {}
    for pname in POLICY_NAMES:
        # Strictly causal neutral initialization: NEVER pass full-window cal.hy_beta into PolicyConfig!
        cfg = PolicyConfig(
            name=pname,
            beta_init=1.0,
            leader_fee_bps=leader_fee_bps,
            known_latency_gap_ms=latency_gap_ms,
        )
        policy = make_policy(pname, cfg)
        ledger = MultiAssetLedger()
        prev_quote = None
        half_spread_sum = 0.0
        beta_sq_err = 0.0
        last_beta = cfg.beta_init

        for t in range(n):
            l_t = float(g_l[t])
            f_t = float(g_f[t])
            l_next = float(g_l[t + 1])
            f_next = float(g_f[t + 1])
            f_sn = float(f_sniper[t])
            f_mo = float(f_markout[t])

            obs = Observation(
                step=t,
                time_s=t * dt,
                dt=dt,
                leader_mid=l_t,
                follower_mid=f_t,
                q_follower=ledger.q_follower,
                q_leader=ledger.q_leader,
                follower_lot_qty=lot_qty,
                leader_fee_bps=leader_fee_bps,
                latency_gap_ms=latency_gap_ms,
                latency_jitter_ms=jitter,
            )
            q = policy.step(obs)
            if not (
                math.isfinite(q.bid)
                and math.isfinite(q.ask)
                and math.isfinite(q.target_leader_qty)
            ):
                raise ValueError(f"Non-finite quote emitted during replay at step {t}: {q!r}")
            if q.bid_active and q.bid <= 0.0:
                raise ValueError(f"Non-positive active bid during replay at step {t}: {q.bid!r}")
            if q.ask_active and q.ask <= 0.0:
                raise ValueError(f"Non-positive active ask during replay at step {t}: {q.ask!r}")
            if q.bid_active and q.ask_active and q.bid >= q.ask:
                raise ValueError(
                    f"Crossed or locked quote during replay at step {t}: bid={q.bid}, ask={q.ask}"
                )

            last_beta = q.beta_hat
            half_spread_sum += 1.0e4 * (0.5 * (q.ask - q.bid) / max(f_t, 1e-12))
            beta_sq_err += (q.beta_hat - beta_ref) ** 2

            fills: list[FillEvent] = []
            sniped_ask = False
            sniped_bid = False

            # Strictly causal directional cross-venue sniper trigger (uses ONLY <= t prints)
            btc_ret_bps = (
                1.0e4 * (l_t - float(g_l[t - 1])) / max(float(g_l[t - 1]), 1e-12)
                if t > 0
                else 0.0
            )
            sniper_wins = float(z_race[t]) < (latency_gap_ms / jitter)

            if prev_quote is not None:
                if btc_ret_bps >= 1.0 and f_sn > f_t * (1.0 + sniper_edge):
                    if prev_quote.ask_active and f_sn > prev_quote.ask * (1.0 + sniper_edge):
                        new_stale = q.ask_active and f_sn > q.ask * (1.0 + sniper_edge)
                        if (not q.reacts_to_leader) or sniper_wins:
                            fills.append(
                                FillEvent(t, -1, lot_qty, prev_quote.ask, f_t, f_mo, 0.0, True)
                            )
                            sniped_ask = True
                        elif new_stale:
                            fills.append(FillEvent(t, -1, lot_qty, q.ask, f_t, f_mo, 0.0, True))
                            sniped_ask = True
                    elif q.ask_active and f_sn > q.ask * (1.0 + sniper_edge):
                        fills.append(FillEvent(t, -1, lot_qty, q.ask, f_t, f_mo, 0.0, True))
                        sniped_ask = True

                if btc_ret_bps <= -1.0 and f_sn < f_t * (1.0 - sniper_edge):
                    if prev_quote.bid_active and f_sn < prev_quote.bid * (1.0 - sniper_edge):
                        new_stale = q.bid_active and f_sn < q.bid * (1.0 - sniper_edge)
                        if (not q.reacts_to_leader) or sniper_wins:
                            fills.append(
                                FillEvent(t, +1, lot_qty, prev_quote.bid, f_t, f_mo, 0.0, True)
                            )
                            sniped_bid = True
                        elif new_stale:
                            fills.append(FillEvent(t, +1, lot_qty, q.bid, f_t, f_mo, 0.0, True))
                            sniped_bid = True
                    elif q.bid_active and f_sn < q.bid * (1.0 - sniper_edge):
                        fills.append(FillEvent(t, +1, lot_qty, q.bid, f_t, f_mo, 0.0, True))
                        sniped_bid = True

            # Real ETH tape-driven uninformed fills (dt-invariant: count is already per-bucket)
            if q.bid_active and not sniped_bid:
                d_bps = max(-3.0, 1.0e4 * (f_t - q.bid) / max(f_t, 1e-12))
                hazard_step = (0.25 * dt + 0.275 * float(sell_counts[t])) * math.exp(-d_bps / 3.5)
                p_bid = 1.0 - math.exp(-hazard_step)
                if float(u_noise_bid[t]) < p_bid:
                    fills.append(FillEvent(t, +1, lot_qty, q.bid, f_t, f_mo, 0.0, False))

            if q.ask_active and not sniped_ask:
                d_bps = max(-3.0, 1.0e4 * (q.ask - f_t) / max(f_t, 1e-12))
                hazard_step = (0.25 * dt + 0.275 * float(buy_counts[t])) * math.exp(-d_bps / 3.5)
                p_ask = 1.0 - math.exp(-hazard_step)
                if float(u_noise_ask[t]) < p_ask:
                    fills.append(FillEvent(t, -1, lot_qty, q.ask, f_t, f_mo, 0.0, False))

            delta_q_l = q.target_leader_qty - ledger.q_leader
            tx_cost = abs(delta_q_l) * l_t * leader_fee_frac

            ledger.record_step(
                follower_mid_t=f_t,
                leader_mid_t=l_t,
                follower_mid_next=f_next,
                leader_mid_next=l_next,
                fills=fills,
                delta_q_leader=delta_q_l,
                leader_tx_cost=tx_cost,
                beta_ref=beta_ref,
            )
            prev_quote = q

        results[pname] = ledger.summarize(
            policy=pname,
            seed=seed,
            final_follower_mid=float(g_f[-1]),
            final_leader_mid=float(g_l[-1]),
            mean_half_spread_bps=half_spread_sum / max(n, 1),
            final_beta_hat=last_beta,
            beta_rmse=math.sqrt(beta_sq_err / max(n, 1)),
        )
    return results


def calibration_to_dict(cal: CalibrationResult) -> dict[str, Any]:
    """Serialize CalibrationResult to a plain JSON-friendly dictionary."""
    return asdict(cal)
