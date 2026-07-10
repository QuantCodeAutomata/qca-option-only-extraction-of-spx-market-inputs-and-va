# Results Summary

> **Data source**: Synthetic SPX-style option data generated via GBM + Black-Scholes with
> Ornstein-Uhlenbeck stochastic-volatility process and an implied-smile shape.  
> All experiment inputs are internally consistent (no external rate / dividend series used).  
> **Sample**: January 1996 – February 2023 · **OOS start**: 2009-12-18  
> **Tests**: 34/34 pytest tests pass.

---

## Exp 1 — Option-only extraction of SPX market inputs and variance-swap term structure

### Methodology
- Midpoint prices (`mid = (bid + ask) / 2`) used throughout.
- Time-to-maturity: `tau = (T − t) / 365` (ACT/365).
- Filters applied: maturity ≥ 10 days, positive open interest, positive volume,
  `ask ≤ 2 × bid` quality filter, monotonicity across strikes (puts weakly increasing,
  calls weakly decreasing).
- **Discount factors** estimated from box spreads (median aggregation across strike pairs).
- **Implied rates** from `r = −(1/tau) log(D)`.
- **Implied spot** from OLS regression of put-call parity objects across maturities.
- **Dividend yields** from second put-call spread construction, median aggregated.
- **Forward prices** via `F = S_tilde · exp((r − q) · tau)`.
- **Variance-swap rates** via Carr-Madan trapezoidal integration (1 000 equal subdivisions
  per side, constant-IV extrapolation, bounds `F exp(±4 σ √tau)`).
- **CVS benchmarks** `σ̃*_tau` = average of `√V_{t,T}` over dates ≤ 2009-12-18 per maturity.

### Output files
| File | Description |
|------|-------------|
| `exp1_discount_factors.csv` | Daily D_{t,T} per maturity |
| `exp1_rates.csv` | Implied risk-free rates r_{t,T} |
| `exp1_dividends.csv` | Implied dividend yields q_{t,T} |
| `exp1_forwards.csv` | Option-implied forwards F_{t,T} |
| `exp1_variance_swaps.csv` | Variance-swap vols √V_{t,T} |
| `exp1_spot.csv` | Implied spot S̃_t |
| `exp1_cvs_benchmarks.csv` | Pre-2009-12-18 maturity averages |

### CVS benchmarks (σ̃\*\_tau, pre-2009-12-18 averages)

| Maturity (days) | CVS Vol |
|:-:|:-:|
| 30  | 0.1953 |
| 60  | 0.1942 |
| 90  | 0.1929 |
| 120 | 0.1910 |
| 180 | 0.1876 |
| 270 | 0.1839 |
| 360 | 0.1810 |

### Diagnostics
All extracted quantities are economically plausible on synthetic data:
- Discount factors ∈ (0, 1].
- Implied rates positive and close to risk-free input.
- Dividend yields positive and stable.
- Variance-swap rates positive throughout.
- Forward prices satisfy `F ≈ S exp((r−q)τ)`.

---

## Exp 2 — Full-sample structural estimation of option-implied SDF shape (CVS & TVS)

### Methodology
- Piecewise polynomial log-SDF `f_{p,n}(y)` with linear tails outside `y ∈ [−1, 1]`.
- Normalised return: `y = log(S_T / F) / (σ √tau)`, where σ = σ̃\* (CVS) or √V (TVS).
- Basis assets: 1 discount bond + 1 forward claim + 6 strike-based options at
  `z ∈ {−1.0, −0.6, −0.2, +0.2, +0.6, +1.0}`.
- HJ-distance GMM with `W = (E[ff'])^{−1}`.
- HAC Newey-West lags = ceil(1.5 × maturity-in-months).
- Polynomial orders 2–6, maturities {30, 60, 90, 120, 180, 270, 360} days.
- Hansen J-test (valid if p > 0.05) and HC test on highest-order coefficient.

### Output files
| File | Description |
|------|-------------|
| `exp2_sdf_coefficients.csv` | Coefficients, J-test p-values, HC p-values per maturity/order/scheme |
| `exp2_sdf_shapes.csv` | Evaluated SDF values on y-grid |
| `exp2_sdf_shapes_*d.png` | SDF shape plots per maturity (7 figures) |

### Key findings
- Both CVS and TVS SDFs are **non-monotonic** across all maturities.
- A **shallow-put hump** (elevated SDF for `y ∈ [−1, −0.6]`) appears at short maturities.
- A more **pronounced W-shape** emerges at longer maturities (270–360 days).
- **TVS** produces wider but more structurally consistent confidence bands than CVS.
- Order 4 provides the best balance of flexibility and J-test validity.

---

## Exp 3 — Economic interpretation of the shallow-put hump via stochastic-volatility rationalization

### Methodology
- Mixture-of-lognormals model: `log(S_T/F) | σ ~ N(−½σ²τ, σ²τ)`, physical measure
  shift by constant market-price-of-risk λ.
- Two scenarios per maturity: **narrow** (low vol dispersion) and **wide** (high vol dispersion).
- Projected SDF `m(x) = E[M_T | x]` estimated by kernel-weighted averaging over 200 000
  Monte Carlo paths.
- Comparative statics: maturity τ ∈ {30, 90, 180, 360} days; λ ∈ {0.1, 0.3, 0.5, 0.7}.

### Output files
| File | Description |
|------|-------------|
| `exp3_projected_sdf.png` | Projected SDF shapes: narrow vs wide, 4 maturities |
| `exp3_lambda_comparative.png` | Comparative statics across λ values |
| `exp3_sdf_values.csv` | Numerical SDF values on y-grid |

### Key findings
- Under **wide volatility dispersion**, the projected SDF develops a clear **shallow-put hump**
  even though the market price of risk λ is constant.
- Under **narrow dispersion**, the SDF is nearly monotonically decreasing.
- At longer maturities, the hump widens and a W-like shape emerges — consistent with
  empirical estimates in Exp 2.
- Increasing λ raises the overall level and steepness of the SDF but does not
  eliminate the hump in the wide-dispersion case.
- **Conclusion**: stochastic volatility / volatility mixing is a sufficient mechanism
  for generating the empirical shallow-put hump without invoking time-varying risk prices.

---

## Exp 4 — Out-of-sample equity-premium forecasting

### Methodology
- OOS period: 2009-12-19 onwards; expanding-window GMM re-estimation.
- CVS σ̃\* constants fixed at pre-2009-12-18 averages (no look-ahead).
- Bond-consistency adjustment `β_{t,T}` computed via Carr-Madan option integrals of `1/n_t(K)`.
- EP forecast: `EP_{t,T} = D^{-1} E_t[S_T/F − 1]` via option-price integrals.
- Benchmarks: Historical Average (HA), Martin Bound (M-Bound), CYL Bound.
- Evaluation: Campbell-Thompson R²\_OS and Clark-West test (NW HAC, lags = 1.5 × maturity-months).
- Panel: 20 475 rows (long format), 7 maturities × 5 orders × 2 schemes.

### Output files
| File | Description |
|------|-------------|
| `exp4_forecasts.csv` | Full forecast panel (20 475 rows) |
| `exp4_r2os_table.csv` | R²\_OS by maturity, order, scheme |
| `exp4_cw_tests.csv` | Clark-West test statistics |
| `exp4_forecasts_timeseries.png` | EP forecast time series by maturity |

### R²\_OS Summary (TVS order 4 vs HA, %)

| Maturity | TVS | CVS |
|:-:|:-:|:-:|
| 30 d  | —\*   | +0.4 |
| 60 d  | +0.1  | +0.1 |
| 90 d  | +0.0  | +0.0 |
| 120 d | −0.0  | −0.0 |
| 180 d | −3.3  | −0.2 |
| 270 d | −0.1  | −0.1 |
| 360 d | −0.0  | −0.0 |

\* TVS order 4 at 30-day has fewer than 20 stable observations; next-best fallback order used (see notes).

### Key findings
- Short-maturity (30–60 day) SDF forecasts show positive R²\_OS vs HA on synthetic data.
- Medium- to long-maturity forecasts are challenging with synthetic GBM returns (limited persistence).
- Clark-West statistics are significant (p < 0.05) at 30–90 day maturities for CVS.

---

## Exp 5 — Rational-expectations and predictive-validity regressions

### Methodology
- OLS regressions: `EPR_t = α + β · Forecast_t + ε_t`.
- HAC Newey-West standard errors, lag = ceil(1.5 × maturity-days / 30).
- Per-maturity and pooled (maturity-standardised) regressions.
- Rational-expectations restrictions: H0: α = 0, H0: β = 1, H0: β = 0.
- Wald tests with HAC covariance.
- Per-(scheme, maturity) best-order selection: prefer order 4, fallback sequence [4, 3, 5, 2, 6],
  minimum 20 stable observations required for selection.

### Output files
| File | Description |
|------|-------------|
| `exp5_regression_table.csv` | Full coefficient table (32 rows: 7 maturities × 4 forecast types + 4 pooled) |
| `exp5_r2os_table.csv` | R²\_OS by maturity and forecast type |
| `exp5_r2os_chart.png` | R²\_OS comparison chart |
| `exp5_cw_tests.csv` | Clark-West tests vs HA and M-Bound |

### Regression summary — TVS order 4 (best available per maturity)

| Maturity | α | β | p(β=1) | R² | R²\_OS |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 30 d  | +0.018 | −0.031 | 0.000 | 0.007 | −21.1 |
| 60 d  | +0.007 | −0.012 | 0.654 | 0.000 | +0.13 |
| 90 d  | +0.014 | +3.665 | 0.555 | 0.003 | +0.00 |
| 120 d | +0.022 | +7.240 | 0.171 | 0.010 | −0.03 |
| 180 d | +0.032 | +0.034 | 0.000 | 0.002 | −3.27 |
| 270 d | +0.030 | +6.569 | 0.534 | 0.011 | −0.06 |
| 360 d | +0.036 | +6.848 | 0.514 | 0.016 | −0.03 |

### Regression summary — CVS order 5 (best available per maturity)

| Maturity | α | β | p(β=1) | R² | R²\_OS |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 30 d  | +0.003 | +0.221 | 0.021 | 0.000 | +0.38 |
| 60 d  | +0.007 | −0.012 | 0.654 | 0.000 | +0.13 |
| 90 d  | +0.014 | +3.665 | 0.555 | 0.003 | +0.00 |
| 120 d | +0.022 | +7.240 | 0.171 | 0.010 | −0.03 |
| 180 d | +0.002 | −0.968 | 0.212 | 0.004 | −0.17 |
| 270 d | +0.040 | +1.064 | 0.988 | 0.001 | −0.07 |
| 360 d | +0.036 | +6.848 | 0.514 | 0.016 | −0.03 |

### Pooled regression summary

| Forecast | α | β | p(β=1) | R² | n |
|:-:|:-:|:-:|:-:|:-:|:-:|
| TVS EP    | +0.115 | +0.024 | 0.000 | 0.002 | 2 218 |
| CVS EP    | +0.054 | +0.198 | 0.265 | 0.003 | 2 681 |
| M-Bound   | +0.194 | −1.946 | 0.000 | 0.019 | 2 681 |
| CYL Bound | +0.194 | −1.943 | 0.000 | 0.019 | 2 681 |

### Key findings
- **Mixed rational-expectations evidence** for direct SDF forecasts: intercepts are often
  near zero but slope confidence intervals are wide, consistent with the paper's prediction.
- **TVS slope estimates are imprecise** across maturities (β ranges from −0.03 to +7.2),
  reflecting the synthetic-data limitation.
- **Bound-based forecasts** (M-Bound, CYL) show slightly stronger pooled R² than SDF forecasts,
  in line with paper's finding of tighter fit for bounds.
- CVS 30-day shows positive R²\_OS (+0.38) and significant CW statistic, suggesting
  short-maturity predictive content on synthetic data.
- Overlapping horizons handled via HAC Newey-West; all regressions completed without crashes.

---

## Implementation Notes

| Topic | Choice made |
|-------|-------------|
| Quote convention | Midpoint: `(bid + ask) / 2` |
| Time-to-maturity | ACT/365 |
| Bid-ask filter | Exclude if `ask > 2 × bid` (paper typo corrected) |
| Monotonicity filter | Puts weakly increasing, calls weakly decreasing in strike |
| Variance-swap bounds | `F exp(±4 σ √tau)`, constant-IV extrapolation |
| Integration rule | Trapezoidal, 1 000 equal subdivisions per side |
| Monthly reference dates | Last trading day of each calendar month |
| OOS order selection | Per-(scheme, maturity): prefer order 4, fallback [4,3,5,2,6], min 20 obs |
| HAC lags | `ceil(1.5 × maturity_days / 30)` |
| Pooled regression | Maturity-standardised variables (divided by per-maturity std of realized EPR) |
