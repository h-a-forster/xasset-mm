# xasset-mm

Cross-asset lead-lag market making, online Kalman beta fair value, cross-venue sniping latency arbitrage, and basis-risk cross-hedging laboratory calibrated to Deribit BTC-PERPETUAL and ETH-PERPETUAL trade ticks.

## Verification

```bash
pytest
ruff check src tests scripts
python scripts/verify_report_parity.py
```

## Architecture

- `src/xasset_mm/types.py`: Parameter, observation, quote, fill, attribution, and calibration data structures.
- `src/xasset_mm/accounting.py`: Exact multi-asset P&L and 6-bucket attribution ledger using `math.fsum`.
- `src/xasset_mm/kalman.py`: Strictly causal online Joseph-form Kalman filter for time-varying cross-asset beta, basis intercept, EWMA volatilities, implied correlation, and jump hazard.
- `src/xasset_mm/policies.py`: Five strictly nested quoting and cross-hedging policies (`naive-follower`, `as-follower`, `leader-fv`, `leader-xhedge`, `full-xdesk`).
- `src/xasset_mm/simulator.py`: Correlated bivariate lead-lag microstructure simulator with compound-Poisson leader jumps, delayed follower convergence, OU/jump basis dynamics, and cancel-vs-snipe latency races.
- `src/xasset_mm/calibrate.py`: Public Deribit trade fetcher, empirical CCF, Epps effect, exact $O((N_L+N_F)\log N_F)$ Hayashi-Yoshida and lead-lag $U(\theta)$ estimators, basis volatility/half-life, and real-tape asynchronous replay.
- `src/xasset_mm/experiments.py`: Five reproducible CRN paired-path Monte Carlo and real-tape experiments.
- `src/xasset_mm/plotting.py`: Publication-grade 300 DPI figure generation into `results/figures/`.
- `scripts/fetch_deribit.py`: Fetches bounded public Deribit BTC-PERPETUAL and ETH-PERPETUAL trade history into `data/deribit_btc_eth_trades.json`.
- `scripts/run_experiments.py`: Runs calibration, all 5 experiments, and figure generation.
- `scripts/verify_report_parity.py`: Checks programmatic 0-mismatch parity between `results/*.json`, `REPORT.md`, and `README.md`.

## Invariants

1. **Exact P&L conservation**: On every simulated and replayed path, `spread_capture + adverse_selection + follower_mtm + leader_hedge_pnl + leader_tx_costs + basis_residual == total_pnl` within `1e-12` (verified with `math.fsum`).
2. **Strict causality**: Quotes, Kalman updates, and cross-hedge orders at time `t` depend solely on public information at or before `t` (never latent fundamental prices, true beta, or future prints).
3. **CRN pairing**: Policy comparisons within every Monte Carlo experiment share identical common random numbers per path index.
4. **Reproducibility**: All experiments and figures are deterministic from fixed seeds and the saved `data/deribit_btc_eth_trades.json` snapshot.
