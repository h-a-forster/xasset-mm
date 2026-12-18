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

with causal adaptive basis process noise $Q_{\alpha,t} = \max(q_{\alpha,0}, \hat{\sigma}_{b,t}^2) \Delta t$, leader-jump measurement-noise inflation $R_{\text{eff},t}$ (preventing stale follower prints from biasing $\hat{\beta}_t$ downward), multi-step aggregated return correlation $\hat{\rho}_t$ (mitigating high-frequency Epps attenuation), and online basis AR(1) mean-reversion estimation.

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

Baseline parameters anchored to live Deribit calibration (`BTC = $45,568.49`, `ETH = $1,495.32`, $\rho = 0.7379$, $\tau_{\text{lag}} = 0.320\text{ s}$, mild time-varying $\beta_t$ drift, latency gap $\Delta = +5\text{ ms}$, leader fee $c_L = 2\text{ bps}$, `N = 400` CRN paths):

| Policy | Mean P&L ($) | Std ($) | Sharpe | 5% CVaR ($) | Spread Capture ($) | Adverse Sel. ($) | Sniping Loss Share | Leader Tx Costs ($) | Mean Snipes | Mean Hedges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | +0.15 | 167.06 | +0.00 | -492.70 | +52.80 | -73.50 | 139.2% | +0.00 | 71.3 | 0.0 |
| `as-follower` | +7.89 | 109.12 | +0.07 | -303.01 | +68.18 | -71.13 | 104.3% | +0.00 | 49.2 | 0.0 |
| `leader-fv` | +25.40 | 112.13 | +0.23 | -316.39 | +25.03 | -43.32 | 173.1% | +0.00 | 103.1 | 0.0 |
| `leader-xhedge` | -40.72 | 64.39 | -0.63 | -206.74 | +24.83 | -43.28 | 174.3% | -56.60 | 103.2 | 321.5 |
| `full-xdesk` | +41.32 | 44.28 | +0.93 | -63.85 | +64.62 | -28.27 | 43.7% | -1.28 | 15.9 | 24.4 |

![Experiment 1: Policy Ladder and Exact Multi-Asset P&L Attribution](results/figures/fig1_ladder_attribution.png)

**Findings:**
- Blind quoting (`naive-follower`) earns `+$52.80` in quoted spread but loses `-$73.50` (`139.2%` sniping share) to cross-venue snipers, ending flat (`+0.00` Sharpe) with catastrophic `-$492.70` 5% CVaR.
- Adding Avellaneda-Stoikov inventory skew (`as-follower`) cuts P&L standard deviation by 35% (`$167.06 -> $109.12`) and improves 5% CVaR to `-$303.01`, yet still loses `-$71.13` to stale-quote sniping.
- Strictly causal Kalman lead-lag fair value (`leader-fv`) cuts adverse selection by 39% (`-$71.13 -> -$43.32`) and triples mean P&L (`+$7.89 -> +$25.40`, Sharpe `+0.23`), but retains unhedged directional tail risk (`-$316.39` CVaR).
- Naive continuous cross-hedging (`leader-xhedge`) slashes P&L volatility by 43% (`$112.13 -> $64.39`) and cuts 5% CVaR by 35% (`-$316.39 -> -$206.74`), yet executing `321.5` leader rebalances (`$283.0k` turnover) incurs `-$56.60` in leader fees — dragging Sharpe to `-0.63`.
- `full-xdesk` resolves both failure modes simultaneously: its preemptive latency shield cuts sniper fills from `103.2 -> 15.9` (`43.7%` sniping loss share), while its Whalley-Wilmott band reduces leader hedges `13x` (`321.5 -> 24.4` trades, `-$1.28` fees), raising Sharpe to `+0.93` and compressing 5% CVaR nearly 8x to `-$63.85`.

---

## 3. Experiment 2 — Cross-Venue Sniping Latency Cliff

Sweep of maker-minus-sniper latency gap $\Delta = \delta_M - \delta_S \in \{-5, 0, +5, +15, +40, +100\}\text{ ms}$ (`N = 400` CRN paths per point):

| Latency Gap $\Delta$ | `naive-follower` Sharpe | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `full-xdesk` Sniping Share | `full-xdesk` 5% CVaR ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| -5 ms | -0.04 | -0.03 | +0.42 | -0.02 | +1.33 | 17.2% | -47.0 |
| 0 ms | -0.04 | -0.03 | +0.25 | -0.33 | +1.15 | 31.3% | -56.0 |
| +5 ms | -0.04 | -0.03 | +0.15 | -0.59 | +0.86 | 44.5% | -72.9 |
| +15 ms | -0.04 | -0.03 | +0.00 | -0.86 | +0.67 | 56.4% | -78.1 |
| +40 ms | -0.04 | -0.03 | -0.01 | -0.88 | +0.65 | 57.8% | -79.9 |
| +100 ms | -0.04 | -0.03 | -0.01 | -0.88 | +0.67 | 57.7% | -81.5 |

![Experiment 2: Cross-Venue Sniping Latency Cliff](results/figures/fig2_latency_cliff.png)

**Findings:**
- Reactive-only lead-lag quoting (`leader-fv`) exhibits a pronounced latency cliff: when the maker beats the sniper (`-5 ms`), `leader-fv` achieves `+0.42` Sharpe (`67.4%` sniping share), but once latency crosses `+15 ms`, snipers win `> 96%` of cancel races, driving `leader-fv` Sharpe to `+0.00` / `-0.01` and `leader-xhedge` to `-0.88`.
- `full-xdesk` remains solidly profitable across the entire latency cliff (`+1.33` at `-5 ms` to `+0.67` at `+100 ms`) because its preemptive latency shield widens resting quotes ahead of jumps whenever $\Delta > 0$, keeping resting prices outside the sniper's strike zone even when cancel requests lose the matching-engine race.

---

## 4. Experiment 3 — Correlation & Basis-Risk Breakdown

Sweep of exact total correlation $\rho \in \{0.30, 0.60, 0.85, 0.95\}$ plus an orthogonal **basis-shock stress** regime ($\rho = 0.85$ nominal with follower-venue basis jumps of 35 bps at intensity `0.035/s`, `N = 400` CRN paths per regime):

| Regime | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` 5% CVaR ($) | `full-xdesk` 5% CVaR ($) | `full-xdesk` Leader Tx ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rho = 0.30` | +0.91 | +0.19 | -0.30 | +1.42 | -271.61 | -38.55 | -0.03 |
| `rho = 0.60` | +0.29 | +0.30 | -0.44 | +1.11 | -227.98 | -50.92 | -0.40 |
| `rho = 0.85` | -0.10 | +0.25 | -0.51 | +0.89 | -189.56 | -61.85 | -2.71 |
| `rho = 0.95` | -0.21 | +0.15 | -0.64 | +0.85 | -187.75 | -52.18 | -5.09 |
| `basis-shock (rho=0.85)` | -0.23 | -0.19 | -0.72 | +0.31 | -370.17 | -120.54 | -1.12 |

![Experiment 3: Correlation Breakdown and Basis-Shock Stress](results/figures/fig3_basis_breakdown.png)

**Findings:**
- **When naive cross-hedging backfires:** At $\rho = 0.30$ (where `91%` of follower variance is unhedgeable basis risk), blind `as-follower` scores `+0.91` Sharpe (`-$110.92` CVaR), while naive `leader-xhedge` collapses to `-0.30` Sharpe (`-$271.61` CVaR, `-$39.38` wasted fees) by aggressively hedging a noisy low-$R^2$ beta. `full-xdesk`'s causal $\hat{\rho}_t^2$ gate automatically switches off ineffective cross-hedging (`-$0.03` leader fees), achieving `+1.42` Sharpe and `-$38.55` CVaR.
- **High-correlation transition:** As $\rho$ increases from `0.30 -> 0.95`, leader-driven sniping intensifies (`as-follower` drops from `+0.91 -> -0.21`), while `full-xdesk` smoothly ramps up cross-hedging (`-$0.03 -> -$5.09` fees) and holds `+0.85` Sharpe (`-$52.18` CVaR vs `-$453.67` for `as-follower`).
- **Basis-shock stress:** Under orthogonal decoupling jumps, every non-adaptive policy turns negative (`-0.23`, `-0.19`, `-0.72`), whereas `full-xdesk`'s basis-shock z-score damping and defensive widening keep Sharpe positive (`+0.31`) with `3.1x` safer tail risk (`-$120.54` vs `-$370.17`).

---

## 5. Experiment 4 — Cross-Hedge Transaction-Cost Frontier

Sweep of one-way leader cross-hedge transaction cost $c_L \in \{0, 1, 2, 4, 6, 8\}\text{ bps}$ (`N = 400` CRN paths per fee level):

| Leader Fee $c_L$ | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` Tx Cost ($) | `full-xdesk` Tx Cost ($) | `leader-xhedge` Turnover ($k) | `full-xdesk` Turnover ($k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 bps | +0.19 | +0.27 | +0.92 | +0.00 | +0.00 | 284.2 | 29.9 |
| 1 bps | +0.19 | -0.12 | +0.90 | -28.42 | -0.86 | 284.2 | 8.6 |
| 2 bps | +0.19 | -0.52 | +0.88 | -56.83 | -1.24 | 284.2 | 6.2 |
| 4 bps | +0.19 | -1.30 | +0.86 | -113.67 | -1.42 | 284.2 | 3.6 |
| 6 bps | +0.19 | -2.04 | +0.84 | -170.50 | -1.20 | 284.2 | 2.0 |
| 8 bps | +0.19 | -2.74 | +0.84 | -227.33 | -0.85 | 284.2 | 1.1 |

![Experiment 4: Cross-Hedge Transaction-Cost Frontier](results/figures/fig4_tx_cost_frontier.png)

**Findings:**
- At zero leader fee (`0 bps`), continuous beta hedging (`leader-xhedge`, `+0.27` Sharpe, `-$172.10` CVaR) outperforms unhedged `leader-fv` (`+0.19` Sharpe, `-$315.51` CVaR).
- The break-even crossover for naive continuous cross-hedging occurs below `1 bps`: because its turnover stays stuck at `$284.2k`/session, leader fees scale linearly to `-$227.33` at `8 bps` (`-2.74` Sharpe).
- `full-xdesk`'s Whalley-Wilmott cubic-root no-trade band expands smoothly with $c_L^{1/3}$ and fee-aware shrinkage, cutting leader turnover from `$29.9k -> $1.1k` across `0 -> 8 bps` while holding Sharpe tightly between `+0.92` and `+0.84` (and 5% CVaR between `-$63.46` and `-$73.45`) across the entire frontier.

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
| 5-Second Multi-Lag Dimson Beta | `0.7439` |
| Empirical CCF Peak (0.25s grid) | `0.2609` at `0.00 s` |
| CCF Lead-Lag Asymmetry ($\sum_{\tau \in (0,2\text{s}]} - \sum_{\tau \in [-2\text{s},0)}$) | `+0.2623` (BTC leads ETH) |
| Implied Follower Convergence Lag $\hat{\tau}_{\text{lag}}$ | `0.320 s` |
| Epps Effect Curve (`0.1s / 0.25s / 0.5s / 1s / 5s`) | `0.1766 / 0.2609 / 0.2861 / 0.3540 / 0.5021` |
| Realized Annualized Vol (BTC / ETH / Residual Basis, 5s grid) | `42.8% / 46.0% / 43.1%` |
| Residual Basis AR(1) Half-Life | `105.5 s` |

The empirical tape exhibits textbook cross-asset microstructure: BTC prints `13.2x` more frequently than ETH, fixed-clock correlation collapses from `0.5021` (5s) down to `0.1766` (100ms) due to asynchronous trading (the Epps effect), while the exact Hayashi-Yoshida estimator recovers `0.7379` and $\hat{\beta}_{\text{HY}} = 0.9284$. Positive lags in $\text{CCF}(\tau)$ dominate negative lags by `+0.2623`, confirming unidirectional BTC $\to$ ETH price discovery with implied decay constant `0.320 s`.

### 6.2 Strictly Causal Real-Tape Replay

Replaying all 5 policies causally over the `44.7`-minute Deribit tape (`dt = 0.5 s`, $\Delta = +5\text{ ms}$, $c_L = 2\text{ bps}$):

| Policy | Total P&L ($) | Spread Capture ($) | Adverse Sel. ($) | Leader Tx Costs ($) | Sniper Fills | Hedge Trades | Conservation Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | +191.81 | +219.15 | -20.01 | +0.00 | 18 | 0 | 0.0e+00 |
| `as-follower` | +198.35 | +205.95 | -22.73 | +0.00 | 24 | 0 | 0.0e+00 |
| `leader-fv` | +186.73 | +197.25 | -22.27 | +0.00 | 22 | 0 | 0.0e+00 |
| `leader-xhedge` | +93.27 | +197.24 | -22.27 | -81.52 | 22 | 792 | 0.0e+00 |
| `full-xdesk` | +218.54 | +203.48 | -14.53 | -0.77 | 7 | 16 | 0.0e+00 |

![Experiment 5: Real Deribit Calibration and Causal Tape Replay](results/figures/fig5_deribit_calibration_replay.png)

On the live tape, naive continuous hedging (`leader-xhedge`) fires `792` BTC hedge trades (`$407.6k` turnover), surrendering `-$81.52` in fees and cutting total P&L in half (`+$93.27`). By contrast, `full-xdesk` slashes sniper fills from `24 -> 7` (reducing adverse selection to `-$14.53`) and fires only `16` Whalley-Wilmott band hedges (`-$0.77` fees), delivering the highest realized P&L (`+$218.54`) with exact `0.0e+00` accounting conservation error.
