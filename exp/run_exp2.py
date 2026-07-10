"""
Experiment 2: HJ-distance GMM estimation of piecewise polynomial log-SDF
shapes for SPX options.

For each target maturity in [30, 60, 90, 120, 180, 270, 360] calendar days
and each volatility scheme (CVS / TVS), this script:

  1. Constructs normalised basis-asset payoffs (bond + forward + 6 options).
  2. Estimates the log-SDF polynomial of orders 2–6 via HJ-GMM.
  3. Computes the Hansen J over-identification test and the HC test for the
     highest-order coefficient.
  4. Saves coefficient tables and evaluation grids to results/.
  5. Plots the order-4 log-SDF shapes (CVS vs. TVS) across all maturities.

Data loading
------------
The script first tries to load exp1 outputs from results/.  If any file is
missing it falls back to fully synthetic SPX-like data so the pipeline can
be validated without prior experiment runs.

Outputs
-------
results/exp2_sdf_coefficients.csv
results/exp2_sdf_shapes.csv
results/exp2_sdf_shapes_<maturity>d.png  (one figure per maturity)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from sdf_spec import normalize_return, eval_log_sdf, eval_sdf
from basis_assets import construct_basis_payoffs, build_option_basis_strikes
from hj_gmm import (
    compute_W_matrix,
    estimate_sdf_gmm,
    compute_gmm_covariance,
    hansen_j_test,
    hc_test_highest_coeff,
    compute_confidence_bands,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results"
)
MATURITIES = [30, 60, 90, 120, 180, 270, 360]   # calendar days
POLY_ORDERS = [2, 3, 4, 5, 6]
Z_GRID = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
RISK_FREE = 0.02                                  # annual continuously-compounded
N_LAGS = 5                                        # Newey-West lags
Y_EVAL = np.linspace(-3.0, 3.0, 121)             # grid for SDF shape evaluation


# ---------------------------------------------------------------------------
# Black-Scholes pricing (forward-price form)
# ---------------------------------------------------------------------------

def _bs_price(
    F: float,
    K: float,
    D: float,
    sigma: float,
    tau: float,
    option_type: str = "C",
) -> float:
    """
    Black-Scholes option price using the forward-price formulation.

    Parameters
    ----------
    F : float
        Forward price.
    K : float
        Strike price.
    D : float
        Discount factor exp(-r * tau).
    sigma : float
        Annualised implied volatility.
    tau : float
        Time to maturity in years.
    option_type : str
        'C' for call, 'P' for put.

    Returns
    -------
    float
        Option price.  Clipped below at a small positive value to prevent
        division-by-zero when used as a basis-asset normaliser.
    """
    sigma = max(sigma, 0.01)
    sqrt_tau = np.sqrt(max(tau, 1e-6))
    atm_spread = sigma * sqrt_tau
    d1 = np.log(F / K) / atm_spread + 0.5 * atm_spread
    d2 = d1 - atm_spread
    if option_type.upper() == "C":
        price = D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return max(float(price), 1e-8)


# ---------------------------------------------------------------------------
# Data generation / loading
# ---------------------------------------------------------------------------

def _generate_synthetic_data() -> tuple:
    """
    Generate synthetic SPX-like data for exp2 when exp1 outputs are absent.

    Returns
    -------
    index_df : pd.DataFrame
        Business-day price series, index = date, column 'close'.
    sigma_cvs_dict : dict
        {tau_days: constant_vol} one constant vol per target maturity.
    sigma_tvs_df : pd.DataFrame
        Daily time-varying annualised volatility.  Index = date,
        columns = target maturity in days.
    """
    n_days = 700
    S0 = 5_000.0
    mu = 0.07          # annual drift
    sigma0 = 0.20      # annual base vol
    dt = 1.0 / 252.0

    rng = np.random.default_rng(seed=0)
    eps = rng.standard_normal(n_days)

    # Price series
    log_ret = (mu - 0.5 * sigma0 ** 2) * dt + sigma0 * np.sqrt(dt) * eps
    prices = S0 * np.exp(np.concatenate([[0.0], np.cumsum(log_ret[:-1])]))

    dates = pd.bdate_range("2018-01-02", periods=n_days)
    index_df = pd.DataFrame({"close": prices}, index=dates)

    # GARCH(1,1) volatility
    omega, alpha, beta = 1e-5, 0.10, 0.85
    var = np.full(n_days, sigma0 ** 2)
    daily_eps2 = (sigma0 * np.sqrt(dt) * eps) ** 2 / dt  # annualised squared shock
    for t in range(1, n_days):
        var[t] = omega + alpha * daily_eps2[t - 1] + beta * var[t - 1]
    sigma_daily = np.sqrt(var)

    # TVS: for each maturity use current daily vol (rolling average over
    # the horizon would be more realistic, but this is sufficient for testing)
    sigma_tvs_df = pd.DataFrame(
        {tau_d: sigma_daily for tau_d in MATURITIES},
        index=dates,
    )

    # CVS: flat vol with slight term structure (higher vol for short maturities)
    sigma_cvs_dict = {
        tau_d: sigma0 * (1.0 + 0.05 * (30.0 / tau_d) ** 0.5)
        for tau_d in MATURITIES
    }

    return index_df, sigma_cvs_dict, sigma_tvs_df


def _load_exp1_data() -> tuple:
    """
    Attempt to load exp1 outputs from results/.

    Returns (index_df, sigma_cvs_dict, sigma_tvs_df) on success, or
    raises FileNotFoundError so the caller can fall back to synthetic data.
    """
    # Look for common exp1 output file names
    candidates_index = [
        "exp1_index.csv",
        "exp1_prices.csv",
        "index_data.csv",
    ]
    candidates_params = [
        "exp1_vol_params.csv",
        "exp1_params.csv",
        "exp1_cvs.csv",
    ]

    idx_path = None
    for fn in candidates_index:
        p = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(p):
            idx_path = p
            break

    par_path = None
    for fn in candidates_params:
        p = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(p):
            par_path = p
            break

    if idx_path is None or par_path is None:
        raise FileNotFoundError("exp1 output files not found in results/")

    index_df = pd.read_csv(idx_path, parse_dates=["date"], index_col="date")
    if "close" not in index_df.columns:
        index_df.columns = ["close"]

    params_df = pd.read_csv(par_path, parse_dates=["date"])

    sigma_cvs_dict = {}
    sigma_tvs_records = {}
    for tau_d in MATURITIES:
        sub = params_df[params_df["maturity"] == tau_d]
        if sub.empty:
            raise FileNotFoundError(f"No params for maturity={tau_d} in {par_path}")
        sigma_cvs_dict[tau_d] = float(sub["sigma_cvs"].mean())
        sigma_tvs_records[tau_d] = sub.set_index("date")["sigma_tvs"]

    sigma_tvs_df = pd.DataFrame(sigma_tvs_records)

    return index_df, sigma_cvs_dict, sigma_tvs_df


# ---------------------------------------------------------------------------
# Observation construction for a single maturity
# ---------------------------------------------------------------------------

def _build_maturity_observations(
    tau_days: int,
    index_df: pd.DataFrame,
    sigma_cvs: float,
    sigma_tvs_series: pd.Series,
    r: float = RISK_FREE,
) -> dict:
    """
    Build paired (f_matrix, y_vector) for CVS and TVS schemes at a given maturity.

    For each observation date t we:
      1. Look up S_T at the nearest business day to t + tau_days.
      2. Compute F, D, tau.
      3. Select 6 standardised strikes and price them with Black-Scholes.
      4. Compute normalised basis payoffs (1 bond + 1 forward + 6 options = 8).
      5. Compute normalised returns y_CVS and y_TVS.

    Parameters
    ----------
    tau_days : int
        Target maturity in calendar days.
    index_df : pd.DataFrame
        Business-day price series with column 'close'.
    sigma_cvs : float
        Constant vol surface volatility for this maturity.
    sigma_tvs_series : pd.Series
        Time-varying daily vol aligned to index_df's business-day index.
    r : float
        Continuously-compounded risk-free rate.

    Returns
    -------
    dict with keys:
        'f_cvs'  : (n_obs, 8) normalised payoff matrix under CVS
        'y_cvs'  : (n_obs,) normalised returns under CVS
        'f_tvs'  : (n_obs, 8) normalised payoff matrix under TVS
        'y_tvs'  : (n_obs,) normalised returns under TVS
        'n_obs'  : int
    """
    tau_years = tau_days / 365.0
    sqrt_tau = np.sqrt(tau_years)
    dates = index_df.index
    prices = index_df["close"].values

    # Build a date-to-index lookup for fast maturity-date finding
    date_to_idx = {d: i for i, d in enumerate(dates)}

    rows_cvs, rows_tvs = [], []
    y_cvs_list, y_tvs_list = [], []

    for t_idx, t_date in enumerate(dates):
        # Target maturity date (calendar days forward)
        target_date = t_date + pd.Timedelta(days=tau_days)
        # Find nearest available business day at or after target
        future_dates = dates[dates >= target_date]
        if len(future_dates) == 0:
            continue
        T_date = future_dates[0]
        T_idx = date_to_idx[T_date]

        S_t = prices[t_idx]
        S_T = prices[T_idx]

        # Realised tau in years (use actual elapsed business days)
        actual_tau = max((T_date - t_date).days / 365.0, 1.0 / 365.0)
        D = np.exp(-r * actual_tau)
        F = S_t * np.exp(r * actual_tau)

        # Retrieve sigma for each scheme
        sigma_tvs_t = float(sigma_tvs_series.get(t_date, sigma_cvs))
        sigma_tvs_t = max(sigma_tvs_t, 0.01)
        sigma_cvs_t = sigma_cvs

        # Available strike grid (100 strikes between 0.5F and 1.5F)
        available_strikes = np.linspace(0.5 * F, 1.5 * F, 200)

        for sigma_t, rows_list, y_list in [
            (sigma_cvs_t, rows_cvs, y_cvs_list),
            (sigma_tvs_t, rows_tvs, y_tvs_list),
        ]:
            # Select standardised strikes
            selected_strikes = build_option_basis_strikes(
                F, sigma_t, actual_tau, Z_GRID, available_strikes
            )
            strikes_puts = selected_strikes[Z_GRID < 0]
            strikes_calls = selected_strikes[Z_GRID >= 0]

            # Black-Scholes prices at time t
            put_prices = np.array([
                _bs_price(F, K, D, sigma_t, actual_tau, "P")
                for K in strikes_puts
            ])
            call_prices = np.array([
                _bs_price(F, K, D, sigma_t, actual_tau, "C")
                for K in strikes_calls
            ])

            # Normalised payoffs at maturity T
            payoffs, _ = construct_basis_payoffs(
                S_T, F, D, strikes_puts, put_prices, strikes_calls, call_prices
            )
            rows_list.append(payoffs)

            # Normalised log-return
            y = normalize_return(np.array([S_T]), F, sigma_t, actual_tau)[0]
            y_list.append(y)

    if len(rows_cvs) < 2 * (max(POLY_ORDERS) + 1):
        return None

    return {
        "f_cvs": np.array(rows_cvs),
        "y_cvs": np.array(y_cvs_list),
        "f_tvs": np.array(rows_tvs),
        "y_tvs": np.array(y_tvs_list),
        "n_obs": len(rows_cvs),
    }


# ---------------------------------------------------------------------------
# GMM pipeline for a single (scheme, maturity, order) cell
# ---------------------------------------------------------------------------

def _run_single_gmm(
    f_matrix: np.ndarray,
    y_matrix: np.ndarray,
    n_order: int,
    tau_days: int,
) -> dict:
    """
    Run the full GMM estimation pipeline for one cell.

    Parameters
    ----------
    f_matrix : np.ndarray
        (T, n_assets) normalised basis payoffs.
    y_matrix : np.ndarray
        (T,) normalised returns.
    n_order : int
        Polynomial order.
    tau_days : int
        Calendar-day maturity (used to set HAC lag count).

    Returns
    -------
    dict with keys:
        'theta', 'obj', 'j_stat', 'j_pval', 'hc_coeff', 'hc_se',
        'hc_tstat', 'hc_pval', 'bands', 'cov', 'success'
    """
    null_result = {
        "theta": np.full(n_order + 1, np.nan),
        "obj": np.nan,
        "j_stat": np.nan, "j_pval": np.nan,
        "hc_coeff": np.nan, "hc_se": np.nan,
        "hc_tstat": np.nan, "hc_pval": np.nan,
        "bands": None, "cov": None, "success": False,
    }

    T, n_moments = f_matrix.shape
    n_params = n_order + 1

    if T < max(2 * n_moments, n_params + 2):
        return null_result

    # Adaptive HAC lags: scale with horizon length
    n_lags = max(N_LAGS, tau_days // 30)
    n_lags = min(n_lags, T // 4)

    try:
        gmm_res = estimate_sdf_gmm(f_matrix, y_matrix, n_order, n_starts=5)
    except Exception:
        return null_result

    if not np.all(np.isfinite(gmm_res["theta"])):
        return null_result

    theta = gmm_res["theta"]
    W = compute_W_matrix(f_matrix)

    # Covariance
    try:
        cov = compute_gmm_covariance(
            theta, f_matrix, y_matrix, W, n_order, n_lags
        )
    except Exception:
        cov = np.full((n_params, n_params), np.nan)

    # J-test
    try:
        j_res = hansen_j_test(theta, f_matrix, y_matrix, W, n_order, n_lags)
    except Exception:
        j_res = {"j_stat": np.nan, "df": n_moments - n_params, "p_value": np.nan}

    # HC test for highest-order coefficient
    if cov is not None and np.all(np.isfinite(cov)):
        hc_res = hc_test_highest_coeff(theta, cov)
    else:
        hc_res = {"coeff": float(theta[-1]), "se": np.nan,
                  "t_stat": np.nan, "p_value": np.nan}

    # Confidence bands
    try:
        bands = compute_confidence_bands(theta, cov, Y_EVAL, n_order)
    except Exception:
        bands = None

    return {
        "theta": theta,
        "obj": float(gmm_res["objective"]),
        "j_stat": j_res["j_stat"],
        "j_pval": j_res["p_value"],
        "hc_coeff": hc_res["coeff"],
        "hc_se": hc_res["se"],
        "hc_tstat": hc_res["t_stat"],
        "hc_pval": hc_res["p_value"],
        "bands": bands,
        "cov": cov,
        "success": gmm_res["success"],
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_sdf_shapes(
    shapes_by_maturity: dict,
    order: int = 4,
) -> None:
    """
    Plot the order-*order* log-SDF shapes (CVS vs. TVS) for every maturity.

    One PNG is saved per maturity to results/.

    Parameters
    ----------
    shapes_by_maturity : dict
        Nested dict: shapes_by_maturity[tau_days][scheme][order] = gmm_result.
    order : int
        Polynomial order to display.
    """
    for tau_days in MATURITIES:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plotted_any = False

        for scheme, colour in [("CVS", "#1f77b4"), ("TVS", "#d62728")]:
            res = shapes_by_maturity.get(tau_days, {}).get(scheme, {}).get(order)
            if res is None or res["bands"] is None:
                continue
            b = res["bands"]
            y = b["y"]
            ax.plot(y, b["f_hat"], color=colour, lw=1.8, label=f"{scheme} (order {order})")
            ax.fill_between(
                y, b["f_lower"], b["f_upper"],
                color=colour, alpha=0.15, linewidth=0,
            )
            plotted_any = True

        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.axvline(-1, color="gray", lw=0.6, ls=":")
        ax.axvline(1, color="gray", lw=0.6, ls=":")
        ax.set_xlabel("Normalised log-return  y", fontsize=10)
        ax.set_ylabel("Log-SDF  f(y)", fontsize=10)
        ax.set_title(
            f"Piecewise polynomial log-SDF  |  maturity = {tau_days} days",
            fontsize=10,
        )
        if plotted_any:
            ax.legend(fontsize=9)
        ax.set_xlim(Y_EVAL[[0, -1]])
        fig.tight_layout()
        out_path = os.path.join(RESULTS_DIR, f"exp2_sdf_shapes_{tau_days}d.png")
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment() -> None:
    """
    Execute experiment 2 end-to-end and write outputs to results/.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load or generate data
    # ------------------------------------------------------------------
    print("Loading data …")
    try:
        index_df, sigma_cvs_dict, sigma_tvs_df = _load_exp1_data()
        print("  Loaded exp1 results from results/")
    except FileNotFoundError as exc:
        print(f"  exp1 data not found ({exc}); using synthetic data.")
        index_df, sigma_cvs_dict, sigma_tvs_df = _generate_synthetic_data()

    # ------------------------------------------------------------------
    # 2. Iterate over maturities
    # ------------------------------------------------------------------
    coeff_rows = []
    shape_rows = []
    shapes_by_maturity: dict = {}   # for plotting

    print("\nEstimating SDFs …")
    for tau_days in MATURITIES:
        print(f"\n  Maturity = {tau_days} days")
        sigma_cvs = sigma_cvs_dict[tau_days]

        # TVS sigma series for this maturity
        if tau_days in sigma_tvs_df.columns:
            sigma_tvs_series = sigma_tvs_df[tau_days]
        else:
            # fallback: use first available column
            sigma_tvs_series = sigma_tvs_df.iloc[:, 0]
        sigma_tvs_series = sigma_tvs_series.reindex(index_df.index).fillna(sigma_cvs)

        obs = _build_maturity_observations(
            tau_days, index_df, sigma_cvs, sigma_tvs_series
        )
        if obs is None:
            print(f"    Insufficient observations; skipping maturity {tau_days}d.")
            continue

        n_obs = obs["n_obs"]
        print(f"    n_obs = {n_obs}")

        shapes_by_maturity[tau_days] = {}

        for scheme in ["CVS", "TVS"]:
            f_mat = obs["f_cvs"] if scheme == "CVS" else obs["f_tvs"]
            y_vec = obs["y_cvs"] if scheme == "CVS" else obs["y_tvs"]

            shapes_by_maturity[tau_days][scheme] = {}

            for order in POLY_ORDERS:
                print(f"    {scheme}  order={order} … ", end="", flush=True)
                res = _run_single_gmm(f_mat, y_vec, order, tau_days)
                shapes_by_maturity[tau_days][scheme][order] = res

                status = "OK" if res["success"] else "no-cvg"
                print(f"{status}  obj={res['obj']:.4g}  j_p={res['j_pval']:.3f}"
                      if np.isfinite(res.get("j_pval") or np.nan)
                      else f"{status}")

                # --- Coefficient row ---
                theta = res["theta"]
                row = {
                    "maturity": tau_days,
                    "scheme": scheme,
                    "order": order,
                }
                for k in range(7):
                    row[f"a{k}"] = float(theta[k]) if k < len(theta) else np.nan
                row["j_pval"] = res["j_pval"]
                row["hc_pval"] = res["hc_pval"]
                row["n_obs"] = n_obs
                coeff_rows.append(row)

                # --- Shape rows ---
                if res["bands"] is not None:
                    b = res["bands"]
                    for i, y_val in enumerate(b["y"]):
                        shape_rows.append({
                            "maturity": tau_days,
                            "scheme": scheme,
                            "order": order,
                            "y": round(float(y_val), 4),
                            "log_sdf": float(b["f_hat"][i]),
                            "sdf": float(b["sdf_hat"][i]),
                            "sdf_lower": float(b["sdf_lower"][i]),
                            "sdf_upper": float(b["sdf_upper"][i]),
                        })

    # ------------------------------------------------------------------
    # 3. Save results
    # ------------------------------------------------------------------
    print("\nSaving results …")
    coeff_path = os.path.join(RESULTS_DIR, "exp2_sdf_coefficients.csv")
    shapes_path = os.path.join(RESULTS_DIR, "exp2_sdf_shapes.csv")

    pd.DataFrame(coeff_rows).to_csv(coeff_path, index=False)
    pd.DataFrame(shape_rows).to_csv(shapes_path, index=False)
    print(f"  {coeff_path}")
    print(f"  {shapes_path}")

    # ------------------------------------------------------------------
    # 4. Plots
    # ------------------------------------------------------------------
    print("\nGenerating SDF shape plots …")
    _plot_sdf_shapes(shapes_by_maturity, order=4)

    # ------------------------------------------------------------------
    # 5. Summary table
    # ------------------------------------------------------------------
    _print_summary(coeff_rows)


def _print_summary(coeff_rows: list) -> None:
    """Print a formatted summary table of J-test and HC-test results."""
    if not coeff_rows:
        print("No results to summarise.")
        return

    df = pd.DataFrame(coeff_rows)
    print("\n" + "=" * 72)
    print("SUMMARY TABLE — J-test p-value  and  HC-test p-value (highest coeff)")
    print("=" * 72)

    col_width = 10
    header = f"{'Mat':>5}  {'Scheme':>5}  {'Ord':>3}"
    header += f"  {'J-pval':>{col_width}}  {'HC-pval':>{col_width}}"
    print(header)
    print("-" * 72)

    for _, row in df.iterrows():
        j_str = f"{row['j_pval']:.4f}" if pd.notna(row.get("j_pval")) else "   NaN  "
        hc_str = f"{row['hc_pval']:.4f}" if pd.notna(row.get("hc_pval")) else "   NaN  "
        line = (
            f"{int(row['maturity']):>5}  "
            f"{row['scheme']:>5}  "
            f"{int(row['order']):>3}  "
            f"{j_str:>{col_width}}  "
            f"{hc_str:>{col_width}}"
        )
        print(line)

    print("=" * 72)


if __name__ == "__main__":
    run_experiment()
