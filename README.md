# xasset-mm

When two linked assets trade side by side — like Bitcoin and Ethereum perpetuals, or an index future and a slower ETF — the faster, more liquid market usually moves first, and the slower market catches up a fraction of a second later. If a market maker posts buy and sell quotes on the slower asset without watching the faster one, faster traders ("snipers") immediately buy the stale offers or sell into the stale bids before the quotes can be updated. On the other hand, trying to hedge every single fill in the faster market backfires whenever trading fees add up or the two assets temporarily decouple. This project builds a reproducible simulation and real-data laboratory calibrated to live Deribit BTC-PERPETUAL and ETH-PERPETUAL trades to measure exactly how much those lead-lag effects cost and which quoting and hedging rules survive them.

**What we found:**
- **Watching the faster asset isn't enough when you are even slightly slower than snipers:** reacting only after a jump loses the cancel race once latency slips past 5–15 milliseconds, so resting quotes must widen *preemptively* based on live jump risk and latency exposure.
- **Naive continuous cross-hedging destroys returns:** hedging every fill cuts tail risk, but paying fees on hundreds of small rebalances underperforms unhedged fair-value quoting past ~1.1 bps, drags returns sharply negative once one-way hedge fees exceed ~2.5 bps, and degrades Sharpe when correlation breaks down or basis shocks hit.
- **Combining a causal fair-value filter, a preemptive latency shield, and a no-trade hedging band wins everywhere:** across 31,200 paired Monte Carlo sessions and a strictly causal 44.7-minute real Deribit trade replay, the full cross-asset desk achieves the highest risk-adjusted return (`+1.00` Sharpe vs `-0.08` blind) while cutting worst-5% tail losses by more than 11x (`-$50.06` vs `-$566.05`).

<details>
<summary>Key terms (plain English)</summary>

- **Lead-lag:** A short delay (often tenths of a second) between a price move in a fast, liquid "leader" market (here BTC) and the matching price adjustment in a slower "follower" market (here ETH).
- **Cross-venue sniping:** Fast traders watching the leader asset and picking off a market maker's outdated quotes on the follower asset before the maker's cancel request arrives.
- **Kalman filter:** A lightweight mathematical update rule that continuously re-estimates the live price relationship (beta) between two assets using only past and present public trades, with zero future lookahead.
- **Basis risk:** The leftover price movement in the follower asset that does *not* match the leader asset — risk that a cross-asset hedge cannot remove.
- **Whalley-Wilmott no-trade band:** A buffer zone around the target hedge position where you deliberately avoid trading small imbalances so transaction fees do not eat away your profits.
- **Hayashi-Yoshida correlation:** A statistical formula for measuring true correlation between two assets whose trades happen at irregular, unsynchronized timestamps (avoiding the downward bias of naive fixed-clock sampling).

</details>

---

## Key Results Summary

### Experiment 1 — Nested Policy Ladder (`N = 400` CRN Paired Paths)

Calibrated to live Deribit `BTC-PERPETUAL` (`25,768` trades) and `ETH-PERPETUAL` (`1,947` trades) over 44.7 minutes (`HY async correlation = 0.7379`, `HY beta = 0.9284`, `latency gap = +5 ms`, `leader fee = 2 bps`):

| Policy | Mean P&L ($) | Session Sharpe | 5% CVaR ($) | Sniping Loss Share | Mean Leader Tx Costs ($) | Max Conservation Error |
|---|---:|---:|---:|---:|---:|---:|
| `naive-follower` | -14.34 | -0.08 | -566.05 | 112.4% | +0.00 | 2.27e-13 |
| `as-follower` | -3.80 | -0.03 | -381.72 | 98.6% | +0.00 | 5.68e-14 |
| `leader-fv` | +47.64 | +0.46 | -222.40 | 36.7% | +0.00 | 1.42e-14 |
| `leader-xhedge` | +14.69 | +0.24 | -134.79 | 36.7% | -38.10 | 5.68e-14 |
| `full-xdesk` | +42.04 | +1.00 | -50.06 | 39.5% | -2.65 | 1.42e-14 |

![Nested Policy Ladder and Exact Multi-Asset P&L Attribution](results/figures/fig1_ladder_attribution.png)

### Real Deribit Lead-Lag Calibration & Tape Replay (Experiment 5)

![Real Deribit BTC-PERPETUAL to ETH-PERPETUAL Calibration and Replay](results/figures/fig5_deribit_calibration_replay.png)

Full derivations, all 5 experiment tables, latency-cliff sweeps, correlation/basis-shock breakdowns, and transaction-cost frontiers are documented in [REPORT.md](REPORT.md).

---

## Mathematical Architecture

1. **Bivariate Correlated Lead-Lag Microstructure (`src/xasset_mm/simulator.py`)**:
   - Leader log-price $x_t = \log L_t$ follows diffusion plus compound-Poisson jump shocks.
   - Follower equilibrium $y_t^*$ combines leader transmission $\beta_t dx_t$ with an orthogonal Ornstein-Uhlenbeck (plus optional jump-shock) basis $b_t$, calibrated so total jump-inclusive correlation satisfies $\text{Corr}(dx, dy^*) = \rho$ identically.
   - Observed follower mid $y_t$ absorbs follower-venue basis moves $db_t$ immediately while converging with finite lag $\tau_{\text{lag}}$ toward leader-induced fundamental moves, creating a physical cross-venue stale-quote window where snipers race maker cancels with latency gap $\Delta = \delta_M - \delta_S$ and jitter $\sigma_{\text{jit}}$.

2. **Strictly Causal Online Joseph-Form Kalman Filter (`src/xasset_mm/kalman.py`)**:
   - Tracks centered log-price state $\theta_t = [\alpha_t, \beta_t]^\top$ via exact scalar 2×2 Joseph-form updates: per-step basis-intercept tracking with decaying causal leader-staleness observation variance $R_{\text{eff},t} = R_{\text{micro}} + 2 s_t^2$ (absorbing follower basis moves immediately while ignoring stale prints after leader jumps), bounded adaptive basis process noise $Q_\alpha$, staleness-aware basis-shock z-scores, refresh-time Epps-resistant aggregated-return updates for $\beta_t$ and $\hat{\rho}_t$, basis AR(1) mean-reversion rate $\hat{\kappa}_b$, and leader-jump z-scores.

3. **Five Strictly Nested Policies (`src/xasset_mm/policies.py`)**:
   - `naive-follower`: Blind to leader; fixed symmetric spread.
   - `as-follower`: Blind to leader; single-asset Avellaneda-Stoikov inventory skew and volatility spread.
   - `leader-fv`: Causal Kalman lead-lag fair value + AS inventory skew (reactive cancel on leader moves).
   - `leader-xhedge`: `leader-fv` + exact multi-asset marginal-variance skew + continuous beta-neutral leader cross-hedge.
   - `full-xdesk`: `leader-xhedge` + preemptive cancel-race latency shield, basis-shock fair-value damping, correlation-gated Whalley-Wilmott cubic-root no-trade hedge band, and quoting inventory cap.

4. **Exact Multi-Asset P&L Conservation (`src/xasset_mm/accounting.py`)**:
   - Enforces the exact algebraic identity on 100% of simulated and replayed paths using telescoping terms and extended-precision `math.fsum` (global max error `2.274e-13 < 1e-12`):
     $$\text{Spread Capture} + \text{Adverse Selection} + \text{Follower Sys. MTM} + \text{Leader Hedge P\&L} + \text{Leader Tx Costs} + \text{Basis Residual} \equiv \text{Total P\&L}$$

---

## Quickstart & Verification

```bash
# Install editable with dev dependencies
pip install -e ".[dev]"

# Run full unit & integration test suite + linter
pytest
ruff check src tests scripts

# Re-run all 5 experiments (N=400 CRN paths/cell) and render 300 DPI figures
python scripts/run_experiments.py --n-paths 400

# Optionally fetch a fresh public Deribit BTC-PERPETUAL & ETH-PERPETUAL snapshot
python scripts/fetch_deribit.py --minutes 45

# Verify programmatic 0-mismatch parity across JSON results, REPORT.md, and README.md
python scripts/verify_report_parity.py
```

## Repository Layout

```text
xasset-mm/
├── data/deribit_btc_eth_trades.json   # Saved 44.7-min public Deribit BTC/ETH trade snapshot (1.36 MB)
├── results/
│   ├── calibration.json               # Empirical CCF, Epps, Hayashi-Yoshida, and basis statistics
│   ├── summary.json                   # Complete N=400 CRN metrics across all 5 experiments
│   └── figures/                       # Five publication-grade 300 DPI PNG figures
├── scripts/
│   ├── fetch_deribit.py               # Bounded free public Deribit REST trade fetcher
│   ├── run_experiments.py             # End-to-end experiment runner & figure generator
│   └── verify_report_parity.py        # Programmatic 0-mismatch report parity verifier
├── src/xasset_mm/
│   ├── accounting.py                  # Exact 6-bucket multi-asset P&L ledger (<1e-12 error)
│   ├── calibrate.py                   # CCF, Epps, O((M+K)logK) Hayashi-Yoshida, real-tape replay
│   ├── experiments.py                 # Five paired CRN Monte Carlo + real-tape experiments
│   ├── kalman.py                      # Strictly causal Joseph-form online Kalman filter
│   ├── plotting.py                    # 300 DPI figure generation
│   ├── policies.py                    # Five strictly nested quoting & cross-hedging policies
│   ├── simulator.py                   # Correlated bivariate lead-lag & cancel-race simulator
│   └── types.py                       # Typed market, quote, fill, and summary structures
├── tests/                             # Accounting, Kalman, causality, policy, calibration, parity, MC tests
├── REPORT.md                          # Full quantitative research report
└── LICENSE                            # MIT License
```

## License

MIT License — see [LICENSE](LICENSE).
