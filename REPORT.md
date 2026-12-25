# Cross-Asset Lead-Lag Market Making, Sniping Latency Arbitrage, and Basis-Risk Cross-Hedging

**Empirical calibration:** Public Deribit `BTC-PERPETUAL` (`25,768` trades) and `ETH-PERPETUAL` (`1,947` trades) over `2,679.6 s` (`44.7 min`).
**Monte Carlo protocol:** `N = 400` Common Random Number (CRN) paired paths per experiment cell (`31,200` simulated paths + `5` real-tape replays).
**Accounting invariant:** Global maximum multi-asset P&L conservation error across 100% of paths is `2.274e-13` (strictly `< 1e-12` via telescoping `math.fsum`).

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

Hence the cross-venue staleness gap $g_t = y_t^* - y_t$ obeys $g_{t+1} = e^{-\Delta t / \tau_{\text{lag}}} g_t + \beta_t \, dx_t - \sigma_{\text{micro}}\sqrt{\Delta t} \, Z_t^{(\text{micro})}$. Cross-venue snipers arrive with probability $p_{\text{arr}} = 0.90$, observe leader moves at latency $\delta_S$, and race the maker's cancel/requote message (latency $\delta_M$) with matching-engine jitter $\sigma_{\text{jit}}$, winning the cancel race with probability $\Phi\big((\delta_M - \delta_S)/\sigma_{\text{jit}}\big)$ whenever genuine cross-venue staleness pushes $F_t^*$ beyond both $F_t$ and the resting quote by more than $c_{\text{sniper}}$ (i.e., $F_t^* > \max(F_t, a)(1 + c_{\text{sniper}})$ on asks or $F_t^* < \min(F_t, b)(1 - c_{\text{sniper}})$ on bids).

### 1.2 Strictly Causal Online Joseph-Form Kalman Filter

Policies observe only public prints $(L_t, F_t)$ at or before time $t$ (verified by bit-for-bit prefix-invariance tests). The online filter tracks $\theta_t = [\alpha_t, \beta_t]^\top$ in centered log-price space $\tilde{y}_t = \alpha_t + \beta_t \tilde{x}_t + \nu_t$ using the symmetric positive-semidefinite Joseph-form covariance update:

$$P_{t|t} = (I - K_t H_t) P_{t|t-1} (I - K_t H_t)^\top + K_t R_{\text{eff},t} K_t^\top$$

with bounded causal adaptive basis process noise $Q_{\alpha,t} = \min(\max(q_{\alpha,0}, \hat{\sigma}_{b,t}^2), q_{\alpha,\max}) \Delta t$, decaying causal leader-staleness observation variance $R_{\text{eff},t} = R_{\text{micro}} + 2 s_t^2$ (allowing $\alpha_t$ to track immediate follower basis moves without lag on quiet steps while downweighting stale follower prints after leader jumps), staleness-aware basis-shock z-scores $|y_t - \hat{y}_{t|t-1}| / \sqrt{\hat{\sigma}_{b,t}^2 \Delta t + 2 s_t^2 + R_{\text{micro}}}$ (distinguishing orthogonal basis jumps from normal follower catch-up), refresh-time Epps-resistant aggregated-return Joseph updates for $\beta_t$ and $\hat{\rho}_t$, and online AR(1) mean-reversion estimation on $\alpha_t$.

### 1.3 Strictly Nested Policies & Multi-Asset Marginal-Variance Skew

The five policies are strictly nested:

1. **`naive-follower`**: Blind to leader; fixed symmetric half-spread around $F_t$.
2. **`as-follower`**: Blind to leader; single-asset Avellaneda-Stoikov inventory skew and volatility-scaled half-spread.
3. **`leader-fv`**: Strictly causal Kalman lead-lag fair value $\hat{F}_t^{\text{FV}}$ + AS inventory skew; reacts to leader prints (subject to cancel race).
4. **`leader-xhedge`**: `leader-fv` + exact multi-asset marginal-variance skew derived from instantaneous portfolio variance $V(x_F, x_L) = (\hat{\beta} x_F + x_L)^2 \hat{\sigma}_L^2 + x_F^2 \hat{\sigma}_b^2$ + continuous full-beta leader cross-hedge $q_L^* = -\hat{\beta}_t (q_F F_t / L_t)$ (with a `$150` dust filter).
5. **`full-xdesk`**: `leader-xhedge` + (i) preemptive cancel-race latency shield smoothly scaling resting spreads with $\Phi(\Delta/\sigma_{\text{jit}})$, causal fast leader volatility $\hat{\beta}_t \hat{\sigma}_{L,\text{fast}}$, $\hat{\rho}_t^2$, and post-jump cooldown across all $\Delta$, (ii) basis-shock fair-value damping, (iii) correlation-gated Whalley-Wilmott cubic-root no-trade hedge band $\propto (c_L / (\gamma \hat{\sigma}_L^2 \tau))^{1/3}$ trading only to the band boundary, and (iv) one-sided quoting inventory cap.

### 1.4 Exact 6-Bucket P&L Conservation

For mark-to-market desk wealth $W_t = C_t + q_t^{(F)} F_t + q_t^{(L)} L_t$, exact telescoping terms under `math.fsum` decompose total session P&L into six economically distinct buckets with zero leakage:

$$\underbrace{\sum \Delta q_i^{(F)}(F_t - p_i) - f_i}_{\text{Spread Capture}} + \underbrace{\sum \Delta q_i^{(F)}(F_t^* - F_t)}_{\text{Adverse Selection / Sniping}} + \underbrace{\sum q_{t+1}^{(F)} \beta_t F_t r_{L,t}}_{\text{Follower Sys. MTM}} + \underbrace{\sum q_{t+1}^{(L)} \Delta L_t}_{\text{Leader Hedge P\&L}} + \underbrace{\sum (-\text{tx}_t)}_{\text{Leader Tx Costs}} + \underbrace{\text{Basis Residual}}_{\text{Unhedged Basis}} \equiv W_T$$

Across all `31,205` simulated and replayed paths in Experiments 1–5, 100% of paths conserve this identity within `< 1e-12` (maximum observed error `2.274e-13`).

---

## 2. Experiment 1 — Blind vs Leader-Informed vs Cross-Hedged Ladder

Baseline parameters anchored to live Deribit calibration (`BTC = $45,568.49`, `ETH = $1,495.32`, $\rho = 0.7379$, $\tau_{\text{lag}} = 0.320\text{ s}$, $\kappa_b$ from `105.5 s` basis half-life, active-market leader jump shocks $\lambda_J = 0.075/\text{s}$, $\sigma_J = 16.5\text{ bps}$, mild time-varying $\beta_t$ drift, latency gap $\Delta = +5\text{ ms}$, leader fee $c_L = 2\text{ bps}$, `N = 400` CRN paths):

| Policy | Mean P&L ($) | Std ($) | Sharpe | 5% CVaR ($) | Spread Capture ($) | Adverse Sel. ($) | Sniping Loss Share | Leader Tx Costs ($) | Mean Snipes | Mean Hedges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | -14.34 | 183.40 | -0.08 | -566.05 | +65.17 | -73.24 | 112.4% | +0.00 | 44.3 | 0.0 |
| `as-follower` | -3.80 | 133.50 | -0.03 | -381.72 | +73.08 | -72.08 | 98.6% | +0.00 | 40.5 | 0.0 |
| `leader-fv` | +47.64 | 102.76 | +0.46 | -222.40 | +78.58 | -28.81 | 36.7% | +0.00 | 19.1 | 0.0 |
| `leader-xhedge` | +14.69 | 60.50 | +0.24 | -134.79 | +78.60 | -28.84 | 36.7% | -38.10 | 19.1 | 222.2 |
| `full-xdesk` | +42.04 | 42.10 | +1.00 | -50.06 | +71.17 | -28.13 | 39.5% | -2.65 | 8.4 | 39.8 |

![Experiment 1: Policy Ladder and Exact Multi-Asset P&L Attribution](results/figures/fig1_ladder_attribution.png)

**Findings:**
- Blind quoting (`naive-follower`) earns `+$65.17` in quoted spread but loses `-$73.24` (`112.4%` sniping share) to cross-venue snipers, ending negative (`-$14.34`, `-0.08` Sharpe) with catastrophic `-$566.05` 5% CVaR.
- Adding Avellaneda-Stoikov inventory skew and volatility spread (`as-follower`) cuts P&L standard deviation by 27% (`$183.40 -> $133.50`) and improves 5% CVaR to `-$381.72`, yet still loses `-$72.08` to stale-quote sniping (`98.6%` sniping share).
- Strictly causal Kalman lead-lag fair value (`leader-fv`) increases spread capture (`+$78.58`), slashes adverse selection by 60% (`-$72.08 -> -$28.81`, `36.7%` sniping share), raises Sharpe to `+0.46`, and cuts 5% CVaR to `-$222.40`, while retaining unhedged directional exposure.
- Naive continuous cross-hedging (`leader-xhedge`) further slashes P&L volatility by 41% (`$102.76 -> $60.50`) and trims 5% CVaR to `-$134.79`, yet executing `222.2` leader rebalances (`$190.5k` turnover) incurs `-$38.10` in leader fees — dragging Sharpe down to `+0.24`.
- `full-xdesk` resolves both failure modes simultaneously: its preemptive latency shield cuts sniper fills from `19.1 -> 8.4`, while its Whalley-Wilmott band reduces leader turnover `14x` (`$190.5k -> $13.2k`, `39.8` trades, `-$2.65` fees), raising Sharpe to `+1.00` and compressing 5% CVaR more than 11x vs blind to `-$50.06`.

---

## 3. Experiment 2 — Cross-Venue Sniping Latency Cliff

Sweep of maker-minus-sniper latency gap $\Delta = \delta_M - \delta_S \in \{-5, 0, +5, +15, +40, +100\}\text{ ms}$ (`N = 400` CRN paths per point):

| Latency Gap $\Delta$ | `naive-follower` Sharpe | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `full-xdesk` Sniping Share | `full-xdesk` 5% CVaR ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| -5 ms | -0.05 | +0.00 | +0.96 | +0.62 | +1.35 | 15.1% | -32.2 |
| 0 ms | -0.05 | +0.00 | +0.81 | +0.42 | +1.14 | 28.9% | -37.9 |
| +5 ms | -0.05 | +0.00 | +0.70 | +0.25 | +0.95 | 40.8% | -49.6 |
| +15 ms | -0.05 | +0.00 | +0.57 | +0.10 | +0.74 | 52.2% | -64.1 |
| +40 ms | -0.05 | +0.00 | +0.55 | +0.08 | +0.69 | 54.1% | -66.3 |
| +100 ms | -0.05 | +0.00 | +0.55 | +0.08 | +0.65 | 55.0% | -63.9 |

![Experiment 2: Cross-Venue Sniping Latency Cliff](results/figures/fig2_latency_cliff.png)

**Findings:**
- Reactive-only lead-lag quoting (`leader-fv`) exhibits a clear latency cliff: when the maker beats the sniper (`-5 ms`), `leader-fv` achieves `+0.96` Sharpe (`14.8%` sniping share), falling to `+0.57` (`47.0%` sniping share) at `+15 ms` (where snipers win `> 96%` of cancel races) and plateauing at `+0.55` (`48.6%` share) for $\Delta \ge +40\text{ ms}$, while fee-burdened `leader-xhedge` drops from `+0.62` down to `+0.10` at `+15 ms` and `+0.08` at `+40/+100 ms`.
- `full-xdesk` outperforms every baseline across the entire latency cliff (`+1.35` at `-5 ms` to `+0.65` at `+100 ms`, with 5% CVaR bounded between `-$32.2` and `-$66.3`) because its preemptive latency shield scales smoothly with $\Phi(\Delta/\sigma_{\text{jit}})$ and causal leader volatility, keeping resting prices outside the sniper's strike zone even when cancel requests lose the matching-engine race.

---

## 4. Experiment 3 — Correlation & Basis-Risk Breakdown

Sweep of exact total correlation $\rho \in \{0.30, 0.60, 0.85, 0.95\}$ plus an orthogonal **basis-shock stress** regime ($\rho = 0.85$ nominal with follower-venue basis jumps of 35 bps at intensity `0.035/s`, `N = 400` CRN paths per regime):

| Regime | `as-follower` Sharpe | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` 5% CVaR ($) | `full-xdesk` 5% CVaR ($) | `full-xdesk` Leader Tx ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rho = 0.30` | +0.88 | +1.11 | +0.86 | +1.51 | -92.81 | -28.82 | -0.13 |
| `rho = 0.60` | +0.20 | +0.73 | +0.46 | +1.13 | -118.47 | -46.00 | -1.15 |
| `rho = 0.85` | -0.14 | +0.46 | +0.04 | +0.90 | -127.78 | -49.00 | -4.55 |
| `rho = 0.95` | -0.23 | +0.41 | -0.23 | +0.94 | -99.53 | -35.79 | -6.53 |
| `basis-shock (rho=0.85)` | -0.07 | +0.42 | +0.09 | +0.47 | -230.27 | -123.24 | -2.80 |

![Experiment 3: Correlation Breakdown and Basis-Shock Stress](results/figures/fig3_basis_breakdown.png)

**Findings:**
- **When naive cross-hedging underperforms:** At $\rho = 0.30$ (where `91%` of follower variance is unhedgeable basis risk), blind `as-follower` scores `+0.88` Sharpe (`-$104.65` CVaR) and unhedged `leader-fv` scores `+1.11`, while naive `leader-xhedge` drops to `+0.86` Sharpe by paying `-$19.86` in fees to hedge a noisy low-$R^2$ beta. `full-xdesk`'s causal $\hat{\rho}_t^2$ gate automatically switches off ineffective cross-hedging (`-$0.13` leader fees), achieving `+1.51` Sharpe and `-$28.82` CVaR.
- **High-correlation transition:** As $\rho$ increases from `0.30 -> 0.95`, leader-driven sniping intensifies (`as-follower` drops from `+0.88 -> -0.23`, `-$486.56` CVaR) and fee drag pushes continuous `leader-xhedge` negative (`-0.23` Sharpe), while `full-xdesk` smoothly ramps up cross-hedging (`-$0.13 -> -$6.53` fees) and holds `+0.94` Sharpe (`-$35.79` CVaR).
- **Basis-shock stress:** Under orthogonal decoupling jumps, blind `as-follower` (`-0.07` Sharpe, `-$379.19` CVaR) turns negative and continuous `leader-xhedge` suffers heavy tail losses (`+0.09` Sharpe, `-$230.27` CVaR), whereas `full-xdesk`'s staleness-aware basis-shock z-score damping and defensive widening keep Sharpe highest (`+0.47`) with `1.9x` safer tail risk (`-$123.24` vs `-$230.27`).

---

## 5. Experiment 4 — Cross-Hedge Transaction-Cost Frontier

Sweep of one-way leader cross-hedge transaction cost $c_L \in \{0, 1, 2, 4, 6, 8\}\text{ bps}$ (`N = 400` CRN paths per fee level):

| Leader Fee $c_L$ | `leader-fv` Sharpe | `leader-xhedge` Sharpe | `full-xdesk` Sharpe | `leader-xhedge` Tx Cost ($) | `full-xdesk` Tx Cost ($) | `leader-xhedge` Turnover ($k) | `full-xdesk` Turnover ($k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 bps | +0.49 | +0.87 | +0.96 | +0.00 | +0.00 | 192.3 | 43.2 |
| 1 bps | +0.49 | +0.53 | +0.93 | -19.23 | -1.71 | 192.3 | 17.1 |
| 2 bps | +0.49 | +0.18 | +0.90 | -38.47 | -2.71 | 192.3 | 13.5 |
| 4 bps | +0.49 | -0.50 | +0.86 | -76.94 | -3.70 | 192.3 | 9.2 |
| 6 bps | +0.49 | -1.15 | +0.83 | -115.41 | -3.69 | 192.3 | 6.1 |
| 8 bps | +0.49 | -1.74 | +0.81 | -153.87 | -3.16 | 192.3 | 4.0 |

![Experiment 4: Cross-Hedge Transaction-Cost Frontier](results/figures/fig4_tx_cost_frontier.png)

**Findings:**
- At zero leader fee (`0 bps`), continuous beta hedging (`leader-xhedge`, `+0.87` Sharpe, `-$89.93` CVaR) cleanly outperforms unhedged `leader-fv` (`+0.49` Sharpe, `-$216.22` CVaR).
- The break-even crossover where continuous cross-hedging falls below unhedged `leader-fv` occurs near `1.1 bps` (and total return turns negative past `~2.5 bps`): because its turnover stays stuck at `$192.3k`/session, leader fees scale linearly to `-$153.87` at `8 bps` (`-1.74` Sharpe).
- `full-xdesk`'s Whalley-Wilmott cubic-root no-trade band expands smoothly with $c_L^{1/3}$ and fee-aware shrinkage, cutting leader turnover from `$43.2k -> $4.0k` across `0 -> 8 bps` while holding Sharpe tightly between `+0.96` and `+0.81` (and 5% CVaR between `-$53.68` and `-$65.13`) across the entire frontier.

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

Replaying all 5 policies strictly causally — both policies (neutral $\hat{\beta}_0 = 1.0$, zero full-window calibration lookahead) and cross-venue sniper triggers (driven solely by contemporaneous BTC-to-ETH staleness at $\le t$, with realized 2.0s ETH prints used exclusively for ex-post markout attribution) — over the `44.7`-minute Deribit tape (`dt = 0.5 s`, $\Delta = +5\text{ ms}$, $c_L = 2\text{ bps}$):

| Policy | Total P&L ($) | Spread Capture ($) | Adverse Sel. ($) | Leader Tx Costs ($) | Sniper Fills | Hedge Trades | Conservation Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive-follower` | +192.11 | +217.73 | -13.05 | +0.00 | 2 | 0 | 0.0e+00 |
| `as-follower` | +204.24 | +206.05 | -16.27 | +0.00 | 2 | 0 | 0.0e+00 |
| `leader-fv` | +193.39 | +205.76 | -13.69 | +0.00 | 1 | 0 | 0.0e+00 |
| `leader-xhedge` | +89.97 | +205.77 | -13.69 | -99.69 | 1 | 789 | 0.0e+00 |
| `full-xdesk` | +217.12 | +207.40 | -10.95 | -3.40 | 1 | 89 | 0.0e+00 |

![Experiment 5: Real Deribit Calibration and Causal Tape Replay](results/figures/fig5_deribit_calibration_replay.png)

On the live tape, naive continuous hedging (`leader-xhedge`) fires `789` BTC hedge trades (`$498.4k` turnover), surrendering `-$99.69` in fees and cutting total P&L by more than half (`+$89.97`). By contrast, `full-xdesk` keeps adverse selection lowest (`-$10.95`), caps max follower inventory at `$10.0k` (vs `$28.0k` blind), and fires only `89` Whalley-Wilmott band hedges (`$17.0k` turnover, `-$3.40` fees), delivering the highest realized P&L (`+$217.12`) with exact `0.0e+00` accounting conservation error.
