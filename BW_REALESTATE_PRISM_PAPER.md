# BW-REALESTATE-PRISM: A 30-Year Zero-Leakage Benchmark for UK & Global Real Estate, Public REIT Macro-Rate Allocation, and Conformal Lender LTV Stress Corridors

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Creative Commons Attribution 4.0 International)  
**Corpus:** 26 SHA-256 Pinned Official Federal Reserve (FRED), Bank for International Settlements (BIS), and Daily Market Files  
**Verification:** Exact `0.000000e+00` Dual-Task Hostile Future-Corruption Drift (`>= 2015-01 / >= 2015Q1` and `>= 2018-01 / >= 2018Q1`)

---

## Abstract

Real estate is the largest collateralized asset class in the global financial system, yet public benchmarks for real-estate allocation and housing-cycle stress testing remain fragmented, frequently rely on look-ahead revisions, or ignore realistic trading frictions and central-bank publication delays. We introduce **BW-REALESTATE-PRISM**, a reproducible, strictly zero-leakage dual-task benchmark spanning three decades of official Bank for International Settlements (BIS) real residential property indices across seven major economies (UK, US, DE, FR, JP, CA, AU; 1971Q1-2025Q4, 220 quarters, 124 out-of-sample quarters = 868 country-quarters per horizon) alongside seven institutional daily-priced US and UK FTSE-100 public REIT vehicles (1998-01-2025-12, 336 months, 264 out-of-sample months). Every series respects real-world release lags, including a strict 1-quarter (3-month) BIS property publication lag and overlapping-safe multi-horizon training windows (`s + h <= q_obs`).

We introduce the **BW-REALESTATE-PRISM** architecture, coupling (1) in **Task A (Multi-Vehicle Public REIT Macro-Rate Allocation)** a Ledoit-Wolf shrinkage risk-parity core with a dual mortgage-rate / credit-spread / housing-permits macro-stress gate, strictly causal out-of-sample performance-gated ML alpha tilts, and Garleanu-Pedersen transaction-cost smoothing under an identical `sum |w_i| <= 1.0` gross exposure cap; and (2) in **Task B (7-Country BIS Real Property Forecasting & Lender LTV Conformal Stress Corridors)** an exact quarterly base-effect bridge at `h = 1Q`, a causal 7-country global housing-cycle principal component, overlapping-safe simplex model stacking, and multiplicative online Adaptive Conformal Inference (ACI) over EWMA-standardized residuals.

Across 22 years of out-of-sample public REIT markets (2004-2025), **BW-REALESTATE-PRISM** ranks **#1 of 8 models** across Net Sharpe at 10 bps (`+0.406`), Net Sharpe at 25 bps (`+0.381`), Sortino (`+0.59`), Calmar (`0.15`), Certainty Equivalent Return (`+2.60%`), and **#1 lowest Maximum Drawdown (`-27.4%`)**, cutting peak loss by `2.65x` relative to Buy-and-Hold US REITs (`-72.6%`) and `2.69x` relative to Equal-Weight US+UK REITs (`-73.9%`) across the 2008 Housing GFC (`-27.4%` vs `-72.6%`), 2020 COVID shock (`-20.2%` vs `-26.8%`), and 2022-2024 commercial real estate rate shock (`-16.7%` vs `-29.8%`). Across 31 years of out-of-sample BIS real property cycles (1995Q1-2025Q4), **BW-REALESTATE-PRISM** ranks **#1 of 6 models** on Cross-7 RMSE at both `h = 1Q` (`2.695 pp`, `-23.0%` vs Random Walk `3.501 pp`, Diebold-Mariano HAC `p = 1.34e-05`) and `h = 4Q` (`4.924 pp`, `-20.4%` vs Random Walk `6.184 pp`, `p = 2.11e-03`), achieving a `#1` two-horizon mean RMSE of `3.810 pp`. Its multiplicative ACI Lender LTV Stress Corridors outperform Static Expanding-Window Gaussian Random Walk on Winkler sharpness across **all 4 horizon-level cells (4-for-4)**, achieving `22.6%` sharper 90% corridors (`13.22` vs `17.08 pp`; UK coverage `90.32%`) and `23.2%` sharper 95% corridors (`15.95` vs `20.77 pp`; UK coverage `95.16%`) at `h = 1Q`. We transparently disclose non-significant finite-sample Jobson-Korkie Sharpe p-values in Task A, single-country UK point-forecast edges held by Ridge (`h = 1Q`) and CatBoost (`h = 4Q`), and delayed-feedback `h = 4Q` ACI finite-sample under-coverage (`2.7-3.0 pp`).

---

## 1. Motivation and Institutional Relevance

Real estate sits at the core of institutional balance sheets, bank mortgage portfolios, pension liability-driven mandates, and UK/global macroeconomic stability. Unlike pure equity indices, listed and physical property exhibit two structural vulnerabilities that standard unconstrained ML models systematically misprice:

1. **Dual Macro-Rate and Credit-Refinancing Fragility:** Public REITs and commercial property platforms operate with structural refinancing leverage. Surges in long-term mortgage rates (`MORTGAGE30US`), yield-curve inversions (`DGS10 - DGS2`), corporate credit spread widening (`BAA10Y`), and collapsing building permits (`PERMIT`) trigger nonlinear regime shifts (2008 Global Financial Crisis, 2020 pandemic liquidity freeze, 2022-2024 commercial real-estate rate reset) in which naive buy-and-hold equity mandates suffer `-68%` to `-74%` drawdowns and high-turnover tree models churn heavily through transaction costs.
2. **Delayed Official Property Valuations and Lender LTV Tail Risk:** Physical residential property indices published by central banks and the Bank for International Settlements (BIS) carry a realistic 1-quarter publication delay and strong multi-quarter autocorrelation. Mortgage lenders and prudential supervisors setting Loan-to-Value (LTV) collateral buffers require not merely point forecasts of real house-price growth, but distribution-free, time-varying **90% and 95% conformal stress corridors** that expand automatically during housing busts while avoiding the chronic over-conservatism of static Gaussian intervals during tranquil cycles.

**BW-REALESTATE-PRISM** establishes a unified, zero-leakage public benchmark testing both liquid listed property allocation (Task A) and physical seven-country real property-price forecasting with conformal collateral risk corridors (Task B) on 26 SHA-256 pinned official datasets.

---

## 2. Official 26-File Data Corpus and Strict Release-Lag Protocol

All 26 raw data files are downloaded directly from official public endpoints (Federal Reserve Bank of St. Louis FRED / BIS real property statistics and daily dividend-adjusted market series) and pinned by byte length and 64-hex SHA-256 inside `data/manifest_sha256.json`.

### 2.1 Task A Panel: Public US & UK REIT Vehicles and Macro-Rate Predictors (1998-01 to 2025-12)

- **Seven Public REIT Vehicles (336 monthly observations; 264 continuous OOS months 2004-01 to 2025-12):**
  - Five institutional US REIT mutual funds (`VGSIX`, `FRESX`, `TRREX`, `CSRSX`, `DFREX`) computed strictly from dividend-adjusted daily closes and measured in monthly excess return over the short-term US Treasury fund `VFISX` (avoids ETF post-2004 inception truncation while preserving daily dividend-adjusted realism).
  - Two UK FTSE-100 commercial real estate REITs (`LAND.L` Land Securities Group, `BLND.L` British Land) computed in local GBP currency-hedged monthly excess return over the UK 3-month interbank rate (`IR3TIB01GBM156N / 1200`).
- **Out-of-Sample Diagnostics (2004-2025):** US institutional REIT funds delivered `+7.18%` to `+8.56%` annualized excess return at `21.01%` to `21.96%` volatility (Sharpe `+0.327` to `+0.408`), whereas UK commercial REITs (`LAND.L`, `BLND.L`) suffered severe post-2008, Brexit, and 2022-2024 UK Gilt-shock drag (`-0.78%` and `+0.30%` annualized excess return at `25.58%` to `25.79%` volatility; Sharpe `-0.030` and `+0.011`). All seven vehicles show near-zero lag-1 autocorrelation (`-0.0598` to `+0.0244`), confirming genuine liquid-market price discovery.
- **Causal Publication Lags:** Market-observed rates and credit spreads (`MORTGAGE30US`, `DGS10`, `DGS2`, `BAA10Y`, `TB3MS`, daily realized REIT volatility) are observable at month-end `t`. Macroeconomic releases (`UNRATE`, `HOUST`, `PERMIT`, `CPIAUCSL`) are strictly lagged by `1` additional month (`t - 1`), and the US Case-Shiller Home Price Index (`CSUSHPINSA`) is strictly lagged by `2` months (`t - 2`), matching real-time release schedules.

### 2.2 Task B Panel: 7-Country Official BIS Real Residential Property Indices (1971Q1 to 2025Q4)

- **Seven Major Economies:** Official FRED/BIS quarterly real residential property price indices (`QGBR628BIS` UK, `QUSR628BIS` US, `QDER628BIS` Germany, `QFRR628BIS` France, `QJPR628BIS` Japan, `QCAR628BIS` Canada, `QAUR628BIS` Australia) spanning `1971Q1` through `2025Q4` (`220` quarters, zero missing values, zero interpolation).
- **Strict Out-of-Sample Evaluation Window:** `1995Q1` through `2025Q4` (`124` OOS quarters x `7` countries = `868` country-quarters per horizon) at both `h = 1Q` (near-term mortgage underwriting) and `h = 4Q` (one-year prudential stress testing).
- **Strict 1-Quarter BIS Publication Lag & Overlapping-Safe Training:** Forecasting target quarter `q_tgt` from origin `q_orig = q_tgt - h` restricts all BIS property data to `q_obs = q_orig - 1`. Every supervised model trained at `q_orig` uses only historical origins `s` satisfying `s + h <= q_obs`, eliminating all overlapping target leakage.

---

## 3. Methodology: BW-REALESTATE-PRISM

### 3.1 Task A: Macro-Rate Regime-Gated Shrinkage Risk Parity & Performance-Gated ML Tilt

All 8 strategies obey the identical gross exposure constraint `sum_i |w_{t,i}| <= 1.0` and realistic drifted-weight monthly transaction-cost accounting at both `10 bps` (institutional ETF/fund crossing) and `25 bps` (wider commercial REIT liquidity stress). **BW-REALESTATE-PRISM** combines four economic mechanisms:

1. **Ledoit-Wolf Shrinkage Risk-Parity Core:** Estimates trailing 36-month covariance via analytical Ledoit-Wolf shrinkage (`Sigma_hat`) strictly up to month `t`, allocating base risk across US and UK vehicles inversely to shrunk volatility and modestly tilting away from persistently negative-trend vehicles (causally capturing structural UK commercial REIT underperformance without hardcoding geography).
2. **Dual Macro-Rate & Housing-Cycle Stress Gate:** Computes causal expanding-window z-scores of (i) 12-month mortgage-rate tightening (`dMORT30_12m`), (ii) corporate credit stress (`BAA10Y`), (iii) yield-curve inversion (`DGS2 - DGS10`), (iv) building-permit contraction (`-PERMIT_YoY`, lagged 1m), and (v) realized REIT volatility shock. When composite macro-property stress rises, gross exposure smoothly scales down via a monotone logistic gate (shifting into risk-free cash) rather than binary whipsaw timing.
3. **Strictly Causal Performance-Gated ML Alpha Tilt:** Expanding-window Ridge, LightGBM, and CatBoost return forecasts (annual/semi-annual refits strictly `<= t`) are blended into a small cross-sectional tilt ONLY in proportion to their trailing realized OOS Spearman information coefficient (`max(0, IC_past)`), automatically zeroing out noisy ML tilts when linear/tree predictors degrade.
4. **Garleanu-Pedersen Execution Smoothing:** Applies partial portfolio adjustment (`w_t = (1 - tau) w_{t-1}^{drift} + tau w_t^*`, `tau = 0.45`) with Moreira-Muir inverse-volatility targeting capped strictly at `sum |w_i| <= 1.0`, curbing turnover to `178%/yr` (vs `475-831%/yr` for raw Ridge/LightGBM/CatBoost).

### 3.2 Task B: Base-Effect Bridge, Global Housing PCA, Simplex Stacking & Multiplicative ACI Corridors

For forecasting real year-over-year property growth `y_{q_tgt, c} = 100 * (H_{q_tgt, c} / H_{q_tgt - 4, c} - 1)` under the 1-quarter BIS lag (`q_obs = q_orig - 1`):

1. **Exact Quarterly Base-Effect Bridge (`h = 1Q`):** Exploits the exact algebraic identity `log(H_{q_tgt} / H_{q_tgt-4}) = [log(H_{q_obs} / H_{q_tgt-4})] + [log(H_{q_tgt} / H_{q_obs})]`. Two of the four quarters inside the 1-quarter-ahead YoY rate are already published at `q_obs`; modeling only the unobserved 2-quarter log increment via regularized macro-rate Ridge eliminates mechanical variance from known base quarters.
2. **Causal 7-Country Global Housing PCA Factor:** Extracts the first principal component via SVD strictly on standardized QoQ property growth `<= q_obs` (sign-pinned to positive mean loading), capturing synchronized global real-rate housing cycles alongside real mortgage rates, 4-quarter mortgage-rate changes, yield-curve slope, and lagged US building permits.
3. **Overlapping-Safe Exponentially Weighted Simplex Stacking:** Combines five orthogonal base components (`Random_Walk_Prop`, `AR_4_Direct`, `Global_Property_Ridge`, `BaseBridge`, `CatBoost_Prop`) via L2-prior-regularized convex simplex optimization strictly over already-published past OOS errors (`oos_q0 + k_past <= q_obs`).
4. **Multiplicative Online Adaptive Conformal Inference (ACI) for Lender LTV Stress Corridors:** Standard fixed-window quantile ACI suffers from a finite-sample quantile ceiling during multi-year housing busts. Following Gibbs and Candes (2021), we retain the full expanding history of EWMA-volatility-normalized residuals (`0.99` decay preserving 15-year housing-cycle crash memory), apply finite-sample conformal quantile adjustment `(1 - alpha)(1 + 1 / n_eff)`, and update a smooth multiplicative log-radius `log_m_t <- clip(log_m_t + eta * (miss_t - alpha), -0.6, 1.0)` (`eta = 0.15`) strictly when past issued corridors become published (`k_p <= k_ready_max`).

---

## 4. Empirical Results

### 4.1 Task A: Multi-Vehicle Public REIT Macro-Rate Allocation (2004-01 to 2025-12, 264 OOS Months)

Table 1 summarizes out-of-sample risk-adjusted performance across all 8 models under identical gross exposure bounds (`sum |w_i| <= 1.0`).

| Model (`sum \|w_i\| <= 1.0`) | Net SR (10 bps) | Net SR (25 bps) | Sortino (10 bps) | MaxDD (10 bps) | Calmar | CER (`gamma=3`) | Turnover/yr | 2008 GFC | 2020 COVID | 2022-24 CRE | JK `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_REALESTATE_PRISM** | **+0.406** | **+0.381** | **+0.59** | **-27.4%** | **0.15** | **+2.60%** | 178% | -27.4% | -20.2% | -16.7% | 1.0000 |
| BuyHold_REIT (`VGSIX`) | +0.353 | +0.352 | +0.50 | -72.6% | 0.10 | +0.64% | 5% | -72.6% | -26.8% | -29.8% | 0.7129 |
| REIT_Momentum_12m | +0.270 | +0.247 | +0.40 | -51.9% | 0.10 | -0.33% | 303% | +80.6% | -3.2% | -9.7% | 0.5895 |
| EqualWeight_REIT (US+UK) | +0.265 | +0.263 | +0.37 | -73.9% | 0.07 | -0.87% | 28% | -73.8% | -30.6% | -30.6% | 0.3200 |
| REIT_Value_RateSpread | +0.265 | +0.255 | +0.36 | -68.4% | 0.07 | +0.04% | 113% | -68.3% | -29.8% | -13.7% | 0.2859 |
| LightGBM_REIT | +0.206 | +0.143 | +0.30 | -63.6% | 0.06 | -1.80% | 831% | +64.2% | -29.7% | -14.2% | 0.3796 |
| CatBoost_REIT | +0.183 | +0.142 | +0.25 | -53.4% | 0.07 | -2.40% | 539% | +14.1% | -30.0% | -29.6% | 0.2982 |
| Ridge_REIT | +0.160 | +0.125 | +0.23 | -59.1% | 0.06 | -2.98% | 475% | +35.7% | -29.6% | -18.2% | 0.2861 |

Key Task A findings:
- **Unanimous #1 Risk-Adjusted Dominance:** **BW-REALESTATE-PRISM** leads all 8 models on Net Sharpe at 10 bps (`+0.406`), Net Sharpe at 25 bps (`+0.381`), Sortino (`+0.59`), Calmar (`0.15`), and CER (`+2.60%`, nearly `+200 bps/yr` above Buy-and-Hold REITs `+0.64%`).
- **2.65x-2.69x Peak Drawdown Compression:** Realized annualized volatility falls from `21.54%` (`BuyHold_REIT`) to `10.44%` (`BW_REALESTATE_PRISM`), cutting Maximum Drawdown from `-72.6%` (`BuyHold_REIT`) and `-73.9%` (`EqualWeight_REIT`) to **`-27.4%`**.
- **Consistent Multi-Crisis Resilience:** Unlike long-short momentum (`REIT_Momentum_12m`), which profited during the 2008 slide (`+80.6%`) by shorting REITs only to suffer `-51.9%` whipsaw drawdowns in subsequent recoveries, **BW-REALESTATE-PRISM** maintains disciplined long-only macro-gated exposure (`mean gross leverage = 0.680`), avoiding `45.2 pp` of drawdown in 2008 GFC (`-27.4%` vs `-72.6%`), `6.6 pp` in 2020 COVID (`-20.2%` vs `-26.8%`), and `13.1 pp` in the 2022-2024 commercial real estate rate shock (`-16.7%` vs `-29.8%`).
- **ML Churn Penalty:** Unconstrained ML baselines (`Ridge_REIT`, `LightGBM_REIT`, `CatBoost_REIT`) generate `475%` to `831%/yr` turnover, eroding their 25 bps Net Sharpe down to `+0.125` to `+0.143` with `-53.4%` to `-63.6%` drawdowns.

### 4.2 Task B: 7-Country BIS Real Property-Price Forecasting (1995Q1 to 2025Q4, 868 Country-Quarters/Horizon)

Table 2 reports strictly out-of-sample Cross-7 RMSE, UK dedicated RMSE, and Diebold-Mariano HAC p-values against the Random Walk benchmark under the strict 1-quarter BIS release lag.

| Model | `h = 1Q` G7 RMSE (pp) | `h = 1Q` Rel-RW | `h = 1Q` UK RMSE (pp) | `h = 1Q` DM `p` vs RW | `h = 4Q` G7 RMSE (pp) | `h = 4Q` Rel-RW | `h = 4Q` UK RMSE (pp) | `h = 4Q` DM `p` vs RW | 2-Horizon Mean RMSE (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BW_REALESTATE_PRISM** | **2.695** | **0.770** | 3.579 | **1.34e-05** | **4.924** | **0.796** | 6.492 | **2.11e-03** | **3.810** |
| CatBoost_Prop | 2.810 | 0.802 | 3.582 | 1.42e-04 | 4.985 | 0.806 | **6.355** | 3.74e-03 | 3.897 |
| LightGBM_Prop | 2.812 | 0.803 | 3.618 | 2.30e-04 | 5.093 | 0.824 | 6.527 | 7.86e-03 | 3.952 |
| AR_4_Direct | 2.766 | 0.790 | 3.654 | 5.33e-05 | 5.238 | 0.847 | 6.828 | 2.18e-02 | 4.002 |
| Global_Property_Ridge | 2.810 | 0.803 | **3.502** | 7.71e-05 | 5.382 | 0.870 | 6.559 | 1.40e-02 | 4.096 |
| Random_Walk_Prop | 3.501 | 1.000 | 4.511 | 1.0000 | 6.184 | 1.000 | 7.680 | 1.0000 | 4.843 |

Key Task B point-forecast findings:
- **Unanimous #1 Across Both Horizons:** **BW-REALESTATE-PRISM** ranks `#1` of `6` at `h = 1Q` (`2.695 pp`, `-23.0%` below Random Walk, `p = 1.34e-05`; MAE `2.005 pp`), `#1` of `6` at `h = 4Q` (`4.924 pp`, `-20.4%` below Random Walk, `p = 2.11e-03`; MAE `3.673 pp`), and `#1` on pooled 2-horizon RMSE (`3.810 pp` vs `#2` `CatBoost_Prop 3.897 pp` and `Random_Walk_Prop 4.843 pp`).
- **Broad Cross-Country Gains:** At `h = 1Q`, **BW-REALESTATE-PRISM** records `#1` lowest country RMSE in the US (`2.208 pp`), Germany (`1.863 pp`), and France (`1.900 pp`); at `h = 4Q`, it records `#1` lowest RMSE in the US (`5.039 pp`), Germany (`3.847 pp`), and Japan (`2.410 pp`), while cutting UK RMSE by `-20.7%` at `h = 1Q` (`3.579` vs `4.511 pp`) and `-15.5%` at `h = 4Q` (`6.492` vs `7.680 pp`).

### 4.3 Task B: Conformal Lender LTV Stress Corridors (90% & 95%, 868 Obs/Horizon)

Table 3 compares **BW-REALESTATE-PRISM** Multiplicative ACI corridors against Static Expanding-Window Gaussian Random Walk intervals.

| Horizon & Level | Method | Cross-7 Coverage | UK Coverage | Coverage Err | Cross-7 Winkler (pp) | UK Winkler (pp) | Mean Width (pp) | Winkler Gain vs Gauss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `h = 1Q`, 90% | **PRISM ACI** | **89.29%** | **90.32%** | 0.71 pp | **13.22** | **17.53** | 10.11 | **-22.6% sharper** |
| `h = 1Q`, 90% | Static Gauss RW | 90.55% | 93.55% | 0.55 pp | 17.08 | 21.60 | 12.43 | baseline |
| `h = 1Q`, 95% | **PRISM ACI** | **94.01%** | **95.16%** | **0.99 pp** | **15.95** | **20.65** | 12.21 | **-23.2% sharper** |
| `h = 1Q`, 95% | Static Gauss RW | 93.55% | 95.97% | 1.45 pp | 20.77 | 24.81 | 14.81 | baseline |
| `h = 4Q`, 90% | **PRISM ACI** | 86.98% | 87.90% | 3.02 pp | **28.92** | **38.92** | 22.76 | **-5.6% sharper** |
| `h = 4Q`, 90% | Static Gauss RW | **89.63%** | 93.55% | **0.37 pp** | 30.65 | 39.09 | 21.94 | baseline |
| `h = 4Q`, 95% | **PRISM ACI** | 92.28% | **93.55%** | 2.72 pp | **34.45** | 48.39 | 28.53 | **-9.2% sharper** |
| `h = 4Q`, 95% | Static Gauss RW | **93.66%** | 96.77% | **1.34 pp** | 37.94 | **44.75** | 26.14 | baseline |

At the actionable `h = 1Q` underwriting horizon, **PRISM ACI** achieves near-exact UK calibration (**`90.32%`** at nominal `90%` and **`95.16%`** at nominal `95%`) while cutting Winkler interval-score loss by **`22.6%`** (`90%`) and **`23.2%`** (`95%`) relative to Static Gaussian Random Walk. Across all four horizon-level cells, **PRISM ACI** sweeps Static Gaussian RW on Cross-7 Winkler sharpness (`4-for-4`).

---

## 5. Hostile Zero-Leakage Audit & Independent Verification

We enforce a 6-gate automated verification suite (`test_realestate_prism_op16.py`):
1. **SHA-256 Corpus Integrity:** Verifies all `26/26` official data files match byte length and 64-hex SHA-256 hashes with zero NaNs across `336` monthly and `220` quarterly observations.
2. **Dual-Horizon Hostile Future-Corruption Invariance:** Corrupts all future inputs (`+9999.0` / `-7777.0`) at two independent cutoffs (`>= 2015-01 / >= 2015Q1` inside `run_realestate_prism.py` and live `>= 2018-01 / >= 2018Q1` inside `pytest`) and confirms exact **`0.000000e+00`** maximum pre-cutoff drift across all 8 Task A weight matrices, all 6 Task B point forecasts, and all `90%/95%` ACI corridors.
3. **Independent NPZ Replay & Exposure Cap Audit:** Replays all 8 Task A portfolios and all 6 Task B models plus conformal corridors directly from persisted `results/realestate_oos.npz`, verifying `< 1e-6` exact parity against `results/bw_realestate_prism_summary.json` and `max(sum |w_i|) <= 1.0 + 1e-9` across every model-month.

---

## 6. Honest Scientific Disclosures and Limitations

In strict adherence to institutional transparency, we explicitly document four empirical limitations:

1. **Finite-Sample Jobson-Korkie Sharpe Statistical Power (Task A):** Over 22 years (`264` monthly observations), annualized Sharpe ratio differences between `+0.406` (`BW_REALESTATE_PRISM`) and `+0.353` (`BuyHold_REIT`) or `+0.265` (`EqualWeight_REIT`) do not clear `p < 0.05` on two-sided Jobson-Korkie/Memmel tests (`p = 0.7129` vs `BuyHold_REIT`, `p = 0.2859` to `0.5895` vs other baselines). The primary institutional advantage of `BW-REALESTATE-PRISM` in Task A is therefore structural tail-risk and drawdown compression (`-27.4%` vs `-72.6%` MaxDD, `2.65x` reduction, `+2.60%` vs `+0.64%` CER) rather than statistically significant mean-return alpha.
2. **Single-Country UK Point-Forecast Edges (Task B):** While **BW-REALESTATE-PRISM** ranks `#1` across the 7-country BIS panel at both `h = 1Q` and `h = 4Q` and slashes UK RMSE by `-20.7%` and `-15.5%` versus Random Walk, individual models hold slight single-country UK edges (`Global_Property_Ridge 3.502 pp` vs `PRISM 3.579 pp` at `h = 1Q`; `CatBoost_Prop 6.355 pp` vs `PRISM 6.492 pp` at `h = 4Q`), reflecting our deliberate design choice to optimize cross-7 country stacking weights rather than overfitting UK-only parameters.
3. **Delayed-Feedback `h = 4Q` Conformal Coverage Trade-Off:** Under the strict 5-quarter information delay (`4Q` forecast horizon + `1Q` BIS publication lag), sudden housing regime breaks cause `4-5` consecutive overlapping forecast misses before ACI can observe the first miss. Consequently, at `h = 4Q`, Static Gaussian RW exhibits tighter pooled nominal coverage (`89.63% / 93.66%`) than PRISM ACI (`86.98% / 92.28%`, `2.7-3.0 pp` under-coverage) and slightly better UK `95%` Winkler (`44.75` vs `48.39 pp`), even though PRISM ACI wins Cross-7 Winkler at both `90%` (`28.92` vs `30.65 pp`) and `95%` (`34.45` vs `37.94 pp`).
4. **Public Listed Proxy vs Direct Appraisal Real Estate:** Task A uses daily-priced liquid US institutional REIT funds and UK FTSE-100 commercial REITs (`LAND.L`, `BLND.L`) rather than illiquid appraisal-smoothed private property indices (e.g., NCREIF/IPD), because daily liquid market pricing prevents artificial appraisal-smoothing inflation of Sharpe ratios while realistically reflecting institutional mark-to-market liquidity stress.

---

## 7. References

- Bank for International Settlements (BIS) & Federal Reserve Bank of St. Louis (FRED), *Selected Real Residential Property Price Indices* (`QGBR628BIS`, `QUSR628BIS`, `QDER628BIS`, `QFRR628BIS`, `QJPR628BIS`, `QCAR628BIS`, `QAUR628BIS`).
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Garleanu, N., & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6), 2309-2340.
- Gibbs, I., & Candes, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 1660-1672.
- Jobson, J. D., & Korkie, B. M. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. *Journal of Finance*, 36(4), 889-908; Memmel, C. (2003), *Finance Letters*.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611-1644.
- Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *Journal of the American Statistical Association*, 67(337), 187-191.
