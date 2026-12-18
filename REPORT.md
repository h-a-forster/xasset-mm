# Cross-Asset Lead-Lag Market Making, Sniping Latency Arbitrage, and Basis-Risk Cross-Hedging

**Empirical calibration:** Public Deribit `BTC-PERPETUAL` (`25,768` trades) and `ETH-PERPETUAL` (`1,947` trades) over `2,679.6 s` (`44.7 min`).
**Monte Carlo protocol:** `N = 400` Common Random Number (CRN) paired paths per experiment cell (`31,200` simulated paths + `5` real-tape replays).
**Accounting invariant:** Global maximum multi-asset P&L conservation error across 100% of paths is `1.137e-13` (strictly `< 1e-12` via telescoping `math.fsum`).

---

## 1. Model Formulation & Exact Accounting

### 1.1 Bivariate Correlated Lead-Lag Microstructure

Consider a liquid leader asset $L_t$ (e.g., `BTC-PERPETUAL` or index future) and a less-liquid follower asset $F_t$ (e.g., `ETH-PERPETUAL` or slower ETF) with centered log-prices $x_t = \log L_t$ and $y_t = \log F_t$. The leader log-price evolves as a jump-diffusion:

$$dx_t = \sigma_L \, dW_t^{(L)} + J_t^{(L)} \, dN_t^{(J)}, \qquad J_t^{(L)} \sim \mathcal{N}(0, \sigma_J^2)$$

with total instantaneous variance per second $\Sigma_{L,\text{tot}}^2 = \sigma_L^2 + \lambda_J \sigma_J^2$. The follower's latent fundamental log-price $y_t^*$ combines leader transmission $\beta_t \, dx_t$ with an orthogonal mean-reverting Ornstein-Uhlenbeck (plus optional jump-shock) basis $b_t$:

$$db_t = -\kappa_b b_t \, dt + \sigma_b \, dW_t^{(b)} + J_t^{(b)} \, dN_t^{(b)}, \qquad dy_t^* = \beta_t \, dx_t + db_t$$

Setting $\beta = \rho (\sigma_F / \sigma_L)$ and $\sigma_b = \sqrt{1 - \rho^2} \, \Sigma_{F,\text{tot}}$ guarantees exact jump-inclusive instantaneous correlation $\text{Corr}(dx, dy^*) = \rho$ while holding total follower equilibrium variance invariant across correlation sweeps.

Crucially, observed follower market mid-prices $y_t$ absorb follower-venue basis moves $db_t$ immediately while converging with finite characteristic lag $\tau_{\text{lag}} > 0$ toward leader-driven fundamental moves:

$$y_{t+1} = y_t + db_t + \left(1 - e^{-\Delta t / \tau_{\text{lag}}}\right)\left(y_t^* - y_t\right) + \sigma_{\text{micro}}\sqrt{\Delta t} \, Z_t^{(\text{micro})}$$

Hence the cross-venue staleness gap $g_t = y_t^* - y_t$ obeys $g_{t+1} = e^{-\Delta t / \tau_{\text{lag}}} g_t + \beta_t \, dx_t$: cross-venue snipers observe leader moves at latency $\delta_S$ and race the maker's cancel/requote message (latency $\delta_M$) with matching-engine jitter $\sigma_{\text{jit}}$, winning the cancel race with probability $\Phi\big((\delta_M - \delta_S)/\sigma_{\text{jit}}\big)$ whenever resting quotes fall inside the sniper's strike zone $|F_t^* - q| / q > c_{\text{sniper}}$.

### 1.2 Strictly Causal Online Joseph-Form Kalman Filter

Policies observe only public prints $(L_t, F_t)$ at or before time $t$ (verified by bit-for-bit prefix-invariance tests). The online filter tracks $\theta_t = [\alpha_t, \beta_t]^\top$ in centered log-price space $\tilde{y}_t = \alpha_t + \beta_t \tilde{x}_t + \nu_t$ using the symmetric positive-semidefinite Joseph-form covariance update:

$$P_{t|t} = (I - K_t H_t) P_{t|t-1} (I - K_t H_t)^\top + K_t R_{\text{eff},t} K_t^\top$$

with bounded causal adaptive basis process noise $Q_{\alpha,t} = \min(\max(q_{\alpha,0}, \hat{\sigma}_{b,t}^2), q_{\alpha,\max}) \Delta t$, decaying causal leader-staleness observation variance $R_{\text{eff},t} = R_{\text{micro}} + 2 s_t^2$ (allowing $\alpha_t$ to track immediate follower basis moves without lag on quiet steps while downweighting stale follower prints after leader jumps), refresh-time Epps-resistant aggregated-return Joseph updates for $\beta_t$ and $\hat{\rho}_t$, and online basis AR(1) mean-reversion estimation.

### 1.3 Strictly Nested Policies & Multi-Asset Marginal-Variance Skew

The five policies are strictly nested:

1. **`naive-follower`**: Blind to leader; fixed symmetric half-spread around $F_t$.
2. **`as-follower`**: Blind to leader; single-asset Avellaneda-Stoikov inventory skew and volatility-scaled half-spread.
3. **`leader-fv`**: Strictly causal Kalman lead-lag fair value $\hat{F}_t^{\text{FV}}$ + AS inventory skew; reacts to leader prints (subject to cancel race).
4. **`leader-xhedge`**: `leader-fv` + exact multi-asset marginal-variance skew derived from instantaneous portfolio variance $V(x_F, x_L) = (\hat{\beta} x_F + x_L)^2 \hat{\sigma}_L^2 + x_F^2 \hat{\sigma}_b^2$ + continuous full-beta leader cross-hedge $q_L^* = -\hat{\beta}_t (q_F F_t / L_t)$.
5. **`full-xdesk`**: `leader-xhedge` + (i) preemptive cancel-race latency shield widening resting spreads proportionally to $\Phi(\Delta/\sigma_{\text{jit}}) \hat{\beta}_t \hat{\sigma}_{L,\text{fast}}$, (ii) basis-shock fair-value damping, (iii) correlation-gated Whalley-Wilmott cubic-root no-trade hedge band $\propto (c_L / (\gamma \hat{\sigma}_L^2 \tau))^{1/3}$ trading only to the band boundary, and (iv) hard inventory cap.

### 1.4 Exact 6-Bucket P&L Conservation

For mark-to-market desk wealth $W_t = C_t + q_t^{(F)} F_t + q_t^{(L)} L_t$, exact telescoping terms under `math.fsum` decompose total session P&L into six economically distinct buckets with zero leakage:

$$\underbrace{\sum \Delta q_i^{(F)}(F_t - p_i) - f_i}_{\text{Spread Capture}} + \underbrace{\sum \Delta q_i^{(F)}(F_t^* - F_t)}_{\text{Adverse Selection / Sniping}} + \underbrace{\sum q_{t+1}^{(F)} \beta_t F_t r_{L,t}}_{\text{Follower Sys. MTM}} + \underbrace{\sum q_{t+1}^{(L)} \Delta L_t}_{\text{Leader Hedge P\&L}} + \underbrace{\sum (-\text{tx}_t)}_{\text{Leader Tx Costs}} + \underbrace{\text{Basis Residual}}_{\text{Unhedged Basis}} \equiv W_T$$

Across all `31,205` simulated and replayed paths in Experiments 1–5, 100% of paths conserve this identity within `< 1e-12` (maximum observed error `1.137e-13`).

---

## 2. Experiment 1 — Blind vs Leader-Informed vs Cross-Hedged Ladder

Baseline parameters anchored to live Deribit calibration (`BTC = $45,568.49`, `ETH = $1,495.32`, $\rho = 0.7379$, $\tau_{\text{lag}} = 0.320\text{ s}$, $\kappa_b$ from `105.5 s` basis half-life, active-market leader jump shocks $\lambda_J = 0.075/\text{s}$, $\sigma_J = 16.5\text{ bps}$, mild time-varying $\beta_t$ drift, latency gap $\Delta = +5\text{ ms}$, leader fee $c_L = 2\text{ bps}$, `N = 400` CRN paths):

| Policy | Mean P&L ($) | Std ($) | Sharpe | 5% CVaR ($) | Spread Capture ($) | Adverse Sel. ($) | Sniping Loss Share | Leader Tx Costs ($) | Mean Snipes | Mean Hedges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | +0.27 | 168.83 | +0.00 | -501.70 | +53.26 | -74.38 | 139.7% | +0.00 | 72.1 | 0.0 |
| `as-follower` | +7.91 | 110.57 | +0.07 | -309.10 | +68.75 | -72.12 | 104.9% | +0.00 | 50.0 | 0.0 |
| `leader-fv` | +54.92 | 83.64 | +0.66 | -134.79 | +68.68 | -25.18 | 36.7% | +0.00 | 30.0 | 0.0 |
| `leader-xhedge` | +12.16 | 52.43 | +0.23 | -100.13 | +68.73 | -25.20 | 36.7% | -41.73 | 30.0 | 228.9 |
| `full-xdesk` | +37.06 | 43.60 | +0.85 | -62.00 | +67.94 | -27.92 | 41.1% | -3.73 | 8.7 | 36.8 |

![Experiment 1: Policy Ladder and Exact Multi-Asset P&L Attribution](results/figures/fig1_ladder_attribution.png)

**Findings:**
- Blind quoting (`naive-follower`) earns `+$53.26` in quoted spread but loses `-$74.38` (`139.7%` sniping share) to cross-venue snipers, ending flat (`+0.00` Sharpe) with catastrophic `-$501.70` 5% CVaR.
- Adding Avellaneda-Stoikov inventory skew (`as-follower`) cuts P&L standard deviation by 35% (`$168.83 -> $110.57`) and improves 5% CVaR to `-$309.10`, yet still loses `-$72.12` to stale-quote sniping (`104.9%` sniping share).
- Strictly causal Kalman lead-lag fair value (`leader-fv`) preserves full spread capture (`+$68.68`), slashes adverse selection by 65% (`-$72.12 -> -$25.18`, `36.7%` sniping share), raises Sharpe to `+0.66`, and cuts 5% CVaR to `-$134.79`, while retaining unhedged directional exposure.
- Naive continuous cross-hedging (`leader-xhedge`) further slashes P&L volatility by 37% (`$83.64 -> $52.43`) and trims 5% CVaR to `-$100.13`, yet executing `228.9` leader rebalances (`$208.6k` turnover) incurs `-$41.73` in leader fees — dragging Sharpe down to `+0.23`.
- `full-xdesk` resolves both failure modes simultaneously: its preemptive latency shield cuts sniper fills from `30.0 -> 8.7`, while its Whalley-Wilmott band reduces leader turnover `11x` (`$208.6k -> $18.6k`, `36.8` trades, `-$3.73` fees), raising Sharpe to `+0.85` and compressing 5% CVaR more than 8x vs blind to `-$62.00`.

---

## 3. Experiment 2 — Cross-Venue Sniping Latency Cliff

Sweep of maker-minus-sniper latency gap $\Delta = \delta_M - \delta_S \in \{-5, 0, +5, +15, +40, +100\}\text{ ms}$ (`N = 400` CRN paths per point):

| Latency Gap $\Delta$ | `naive-follower` Sharpe | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `full-xdesk` Sniping Share | `full-xdesk` 5% CVaR ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| -5 ms | -0.05 | -0.03 | +0.79 | +0.57 | +1.35 | 16.0% | -35.8 |
| 0 ms | -0.05 | -0.03 | +0.71 | +0.41 | +1.06 | 28.8% | -53.0 |
| +5 ms | -0.05 | -0.03 | +0.59 | +0.23 | +0.81 | 41.5% | -63.0 |
| +15 ms | -0.05 | -0.03 | +0.46 | +0.04 | +0.58 | 53.4% | -83.1 |
| +40 ms | -0.05 | -0.03 | +0.45 | +0.02 | +0.55 | 55.5% | -82.2 |
| +100 ms | -0.05 | -0.03 | +0.45 | +0.02 | +0.55 | 56.6% | -80.7 |

![Experiment 2: Cross-Venue Sniping Latency Cliff](results/figures/fig2_latency_cliff.png)

**Findings:**
- Reactive-only lead-lag quoting (`leader-fv`) exhibits a clear latency cliff: when the maker beats the sniper (`-5 ms`), `leader-fv` achieves `+0.79` Sharpe (`13.7%` sniping share), but once latency crosses `+15 ms`, snipers win `> 96%` of cancel races, compressing `leader-fv` Sharpe to `+0.45` (`54.4%` sniping share) and dragging fee-burdened `leader-xhedge` down from `+0.57` to `+0.02`.
- `full-xdesk` outperforms every baseline across the entire latency cliff (`+1.35` at `-5 ms` to `+0.55` at `+100 ms`, with 5% CVaR bounded between `-$35.8` and `-$83.1`) because its preemptive latency shield widens resting quotes ahead of jumps whenever $\Delta > 0$, keeping resting prices outside the sniper's strike zone even when cancel requests lose the matching-engine race.

---

## 4. Experiment 3 — Correlation & Basis-Risk Breakdown

Sweep of exact total correlation $\rho \in \{0.30, 0.60, 0.85, 0.95\}$ plus an orthogonal **basis-shock stress** regime ($\rho = 0.85$ nominal with follower-venue basis jumps of 35 bps at intensity `0.035/s`, `N = 400` CRN paths per regime):

| Regime | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` 5% CVaR ($) | `full-xdesk` 5% CVaR ($) | `full-xdesk` Leader Tx ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rho = 0.30` | +0.88 | +0.81 | +0.43 | +1.51 | -165.29 | -35.17 | -0.10 |
| `rho = 0.60` | +0.26 | +0.73 | +0.31 | +1.20 | -155.88 | -47.13 | -1.13 |
| `rho = 0.85` | -0.10 | +0.48 | +0.05 | +0.76 | -136.14 | -64.21 | -7.07 |
| `rho = 0.95` | -0.21 | +0.37 | -0.22 | +0.49 | -121.80 | -72.45 | -13.03 |
| `basis-shock (rho=0.85)` | -0.31 | +0.20 | -0.18 | +0.30 | -256.42 | -121.13 | -2.54 |

![Experiment 3: Correlation Breakdown and Basis-Shock Stress](results/figures/fig3_basis_breakdown.png)

**Findings:**
- **When naive cross-hedging backfires:** At $\rho = 0.30$ (where `91%` of follower variance is unhedgeable basis risk), blind `as-follower` scores `+0.88` Sharpe (`-$115.25` CVaR), while naive `leader-xhedge` drops to `+0.43` Sharpe (`-$165.29` CVaR, `-$27.17` wasted fees) by continuously hedging a noisy low-$R^2$ beta. `full-xdesk`'s causal $\hat{\rho}_t^2$ gate automatically switches off ineffective cross-hedging (`-$0.10` leader fees), achieving `+1.51` Sharpe and `-$35.17` CVaR.
- **High-correlation transition:** As $\rho$ increases from `0.30 -> 0.95`, leader-driven sniping intensifies (`as-follower` drops from `+0.88 -> -0.21`), while `full-xdesk` smoothly ramps up cross-hedging (`-$0.10 -> -$13.03` fees) and holds `+0.49` Sharpe (`-$72.45` CVaR vs `-$454.79` for `as-follower`).
- **Basis-shock stress:** Under orthogonal decoupling jumps, blind `as-follower` (`-0.31`) and naive `leader-xhedge` (`-0.18`, `-$256.42` CVaR) turn negative, whereas `full-xdesk`'s basis-shock z-score damping and defensive widening keep Sharpe highest (`+0.30`) with `2.1x` safer tail risk (`-$121.13` vs `-$256.42`).

---

## 5. Experiment 4 — Cross-Hedge Transaction-Cost Frontier

Sweep of one-way leader cross-hedge transaction cost $c_L \in \{0, 1, 2, 4, 6, 8\}\text{ bps}$ (`N = 400` CRN paths per fee level):

| Leader Fee $c_L$ | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` Tx Cost ($) | `full-xdesk` Tx Cost ($) | `leader-xhedge` Turnover ($k) | `full-xdesk` Turnover ($k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 bps | +0.50 | +0.77 | +0.88 | +0.00 | +0.00 | 210.6 | 52.9 |
| 1 bps | +0.50 | +0.41 | +0.83 | -21.06 | -2.38 | 210.6 | 23.8 |
| 2 bps | +0.50 | +0.05 | +0.79 | -42.13 | -3.77 | 210.6 | 18.9 |
| 4 bps | +0.50 | -0.65 | +0.74 | -84.26 | -4.98 | 210.6 | 12.5 |
| 6 bps | +0.50 | -1.32 | +0.73 | -126.38 | -4.75 | 210.6 | 7.9 |
| 8 bps | +0.50 | -1.90 | +0.75 | -168.51 | -3.80 | 210.6 | 4.7 |

![Experiment 4: Cross-Hedge Transaction-Cost Frontier](results/figures/fig4_tx_cost_frontier.png)

**Findings:**
- At zero leader fee (`0 bps`), continuous beta hedging (`leader-xhedge`, `+0.77` Sharpe, `-$114.70` CVaR) cleanly outperforms unhedged `leader-fv` (`+0.50` Sharpe, `-$216.04` CVaR).
- The break-even crossover for naive continuous cross-hedging occurs below `1 bps`: because its turnover stays stuck at `$210.6k`/session, leader fees scale linearly to `-$168.51` at `8 bps` (`-1.90` Sharpe).
- `full-xdesk`'s Whalley-Wilmott cubic-root no-trade band expands smoothly with $c_L^{1/3}$ and fee-aware shrinkage, cutting leader turnover from `$52.9k -> $4.7k` across `0 -> 8 bps` while holding Sharpe tightly between `+0.88` and `+0.73` (and 5% CVaR between `-$62.81` and `-$73.41`) across the entire frontier.

---

## 6. Experiment 5 — Real Deribit BTC-PERPETUAL $\to$ ETH-PERPETUAL Calibration & Replay

### 6.1 Empirical Lead-Lag & Asynchronous Microstructure Statistics

Public Deribit trade history (`data/deribit_btc_eth_trades.json`, `1.36 MB`, `2,679.6 s` overlap):

| Metric | Observed Value |
|---|---:|
| Leader / Follower Instruments | `BTC-PERPETUAL` / `ETH-PERPETUAL` |
| Trade Counts (Leader / Follower) | `25,768` / `1,947` (`13.2x` activity ratio) |
| Mean Prices (BTC / ETH) | `$45,568.49` / `$1,495.32` |
| Hayashi-Yoshida Async Correlation $\hat{\rho}_{\text{HY}}$ | `0.7379` |
| Hayashi-Yoshida Beta $\hat{\beta}_{\text{HY}}$ (BTC $\to$ ETH) | `0.9284` |
| 5-Second Multi-Lag Dimson OLS Beta | `0.7491` |
| Empirical CCF Peak (0.25s grid) | `0.2609` at `0.00 s` |
| CCF Lead-Lag Asymmetry ($\sum_{\tau \in (0,2\text{s}]} - \sum_{\tau \in [-2\text{s},0)}$) | `+0.2623` (BTC leads ETH) |
| Implied Follower Convergence Lag $\hat{\tau}_{\text{lag}}$ | `0.320 s` |
| Epps Effect Curve (`0.1s / 0.25s / 0.5s / 1s / 5s`) | `0.1766 / 0.2609 / 0.2861 / 0.3540 / 0.5021` |
| Realized Annualized Vol (BTC / ETH / Residual Basis, 5s grid) | `42.8% / 46.0% / 43.1%` |
| Residual Basis AR(1) Half-Life | `105.5 s` |

The empirical tape exhibits textbook cross-asset microstructure: BTC prints `13.2x` more frequently than ETH, fixed-clock correlation collapses from `0.5021` (5s) down to `0.1766` (100ms) due to asynchronous trading (the Epps effect), while the exact Hayashi-Yoshida estimator recovers `0.7379` and $\hat{\beta}_{\text{HY}} = 0.9284$. Positive lags in $\text{CCF}(\tau)$ dominate negative lags by `+0.2623`, confirming unidirectional BTC $\to$ ETH price discovery with implied decay constant `0.320 s`.

### 6.2 Strictly Causal Real-Tape Replay

Replaying all 5 policies strictly causally (starting from neutral $\hat{\beta}_0 = 1.0$ with zero full-window calibration lookahead) over the `44.7`-minute Deribit tape (`dt = 0.5 s`, $\Delta = +5\text{ ms}$, $c_L = 2\text{ bps}$):

| Policy | Total P&L ($) | Spread Capture ($) | Adverse Sel. ($) | Leader Tx Costs ($) | Sniper Fills | Hedge Trades | Conservation Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | +191.44 | +218.78 | -20.01 | +0.00 | 17 | 0 | 0.0e+00 |
| `as-follower` | +197.98 | +205.59 | -22.73 | +0.00 | 23 | 0 | 0.0e+00 |
| `leader-fv` | +187.97 | +206.03 | -21.09 | +0.00 | 19 | 0 | 0.0e+00 |
| `leader-xhedge` | +77.31 | +206.29 | -21.06 | -101.96 | 19 | 812 | 0.0e+00 |
| `full-xdesk` | +209.37 | +201.69 | -12.46 | -3.15 | 6 | 59 | 0.0e+00 |

![Experiment 5: Real Deribit Calibration and Causal Tape Replay](results/figures/fig5_deribit_calibration_replay.png)

On the live tape, naive continuous hedging (`leader-xhedge`) fires `812` BTC hedge trades (`$509.8k` turnover), surrendering `-$101.96` in fees and cutting total P&L by more than half (`+$77.31`). By contrast, `full-xdesk` slashes sniper fills from `23 -> 6` (reducing adverse selection to `-$12.46`), caps max follower inventory at `$10.0k` (vs `$35.0k` blind), and fires only `59` Whalley-Wilmott band hedges (`-$3.15` fees), delivering the highest realized P&L (`+$209.37`) with exact `0.0e+00` accounting conservation error.
