"""
Generate synthetic SPX options data simulating OptionMetrics format.

Since OptionMetrics SPX data is not available via the massive API, this module
generates realistic synthetic data using geometric Brownian motion for the index
and Black-Scholes pricing with an implied-vol smile for options.

Outputs
-------
data/spx_options.csv  : Option quotes with fields matching OptionMetrics schema
data/spx_index.csv    : Daily SPX index levels

Usage
-----
    python data/download_data.py
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

# ─── random seed for reproducibility ────────────────────────────────────────
RNG = np.random.default_rng(42)

# ─── GBM parameters ─────────────────────────────────────────────────────────
S0 = 1200.0
MU = 0.07
SIGMA = 0.18
DT = 1.0 / 252

# ─── smile parameters ───────────────────────────────────────────────────────
SMILE_SKEW = -0.1
SMILE_CURV = 0.05

# ─── vol process parameters (OU on log-vol) ──────────────────────────────────
VOL_KAPPA = 5.0        # mean-reversion speed
VOL_THETA = 0.20       # long-run ATM vol
VOL_XI = 0.80          # vol-of-vol
VOL0 = 0.20            # starting ATM vol

# ─── option grid parameters ─────────────────────────────────────────────────
MATURITIES_DAYS = [30, 60, 90, 120, 180, 270, 360, 450]
N_STRIKES = 15
MONEYNESS_MIN = 0.70
MONEYNESS_MAX = 1.30

# ─── date range ─────────────────────────────────────────────────────────────
START_DATE = "2005-01-03"
END_DATE = "2023-02-28"
STEP_BD = 9          # sample every 9 business days → ~500 unique dates


# ─────────────────────────────────────────────────────────────────────────────
# Black-Scholes pricing
# ─────────────────────────────────────────────────────────────────────────────

def _bs_price(S: float, K: float, r: float, q: float, tau: float,
              sigma: float, cp: str) -> float:
    """Black-Scholes price with continuous dividends."""
    if tau <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0) if cp == "C" else max(K - S, 0)
        return intrinsic
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    if cp == "C":
        return S * np.exp(-q * tau) * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    else:
        return K * np.exp(-r * tau) * norm.cdf(-d2) - S * np.exp(-q * tau) * norm.cdf(-d1)


# ─────────────────────────────────────────────────────────────────────────────
# Smile vol
# ─────────────────────────────────────────────────────────────────────────────

def _smile_vol(sigma_atm: float, S: float, K: float) -> float:
    """Quadratic smile in log-moneyness: σ(K) = σ_ATM + skew*m + curv*m²."""
    m = np.log(K / S)
    vol = sigma_atm + SMILE_SKEW * m + SMILE_CURV * m ** 2
    return max(vol, 0.01)   # floor at 1%


# ─────────────────────────────────────────────────────────────────────────────
# Simulate paths
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_gbm(dates: pd.DatetimeIndex) -> np.ndarray:
    """Simulate SPX index levels on all business days via GBM."""
    n = len(dates)
    eps = RNG.standard_normal(n)
    log_ret = (MU - 0.5 * SIGMA ** 2) * DT + SIGMA * np.sqrt(DT) * eps
    log_ret[0] = 0.0
    return S0 * np.exp(np.cumsum(log_ret))


def _simulate_vol_process(n: int) -> np.ndarray:
    """OU process on log-vol for the ATM volatility path."""
    log_vols = np.empty(n)
    log_vols[0] = np.log(VOL0)
    log_theta = np.log(VOL_THETA)
    eps = RNG.standard_normal(n)
    for t in range(1, n):
        log_vols[t] = (log_vols[t - 1]
                       + VOL_KAPPA * (log_theta - log_vols[t - 1]) * DT
                       + VOL_XI * np.sqrt(DT) * eps[t])
    return np.exp(log_vols)


# ─────────────────────────────────────────────────────────────────────────────
# Build risk-free rate (flat curve, mild time variation)
# ─────────────────────────────────────────────────────────────────────────────

def _rate_for_date(date: pd.Timestamp) -> float:
    """Return a stylised short rate (Fed-funds-like) for a given date."""
    yr = date.year + date.month / 12.0
    # Simple piecewise approximation: low post-GFC, rising post-2015
    if yr < 2007:
        return 0.045
    elif yr < 2009:
        return max(0.0025, 0.045 - 0.04 * (yr - 2007) / 2)
    elif yr < 2016:
        return 0.0025
    elif yr < 2019:
        return min(0.025, 0.0025 + 0.025 * (yr - 2016) / 3)
    elif yr < 2020.25:
        return 0.025
    elif yr < 2022:
        return 0.002
    else:
        return min(0.05, 0.002 + 0.04 * (yr - 2022))


# ─────────────────────────────────────────────────────────────────────────────
# Build option rows for one trading date
# ─────────────────────────────────────────────────────────────────────────────

def _build_option_rows(date: pd.Timestamp, S: float, sigma_atm: float,
                       r: float, q: float = 0.015) -> list:
    """Generate synthetic option quotes for a single trading date."""
    rows = []
    moneyness_grid = np.linspace(MONEYNESS_MIN, MONEYNESS_MAX, N_STRIKES)

    for mat_days in MATURITIES_DAYS:
        exdate = date + pd.offsets.BusinessDay(mat_days)   # approx calendar via BD
        # Recompute exdate as proper calendar offset for tau computation
        exdate_cal = date + pd.Timedelta(days=mat_days)
        tau = mat_days / 365.0

        for m in moneyness_grid:
            K = round(S * m / 5) * 5      # round to nearest 5 points
            K = max(K, 50.0)
            vol = _smile_vol(sigma_atm, S, K)

            c_mid = _bs_price(S, K, r, q, tau, vol, "C")
            p_mid = _bs_price(S, K, r, q, tau, vol, "P")

            # Add realistic bid-ask spread: 2–5% of mid price
            for cp, mid in [("C", c_mid), ("P", p_mid)]:
                if mid < 0.05:
                    continue          # skip near-zero prices
                spread_frac = RNG.uniform(0.02, 0.05)
                half = mid * spread_frac / 2
                bid = max(mid - half, 0.01)
                ask = mid + half
                oi = int(RNG.integers(50, 8000))
                vol_oi = int(RNG.integers(0, 500))
                rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "exdate": exdate_cal.strftime("%Y-%m-%d"),
                    "strike_price": K,
                    "cp_flag": cp,
                    "best_bid": round(bid, 4),
                    "best_offer": round(ask, 4),
                    "open_interest": oi,
                    "volume": vol_oi,
                    "index_level": round(S, 4),
                })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_data(output_dir: str = None) -> None:
    """Generate synthetic SPX options and index data and save to CSV."""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    print("Generating GBM index path …")
    all_bd = pd.bdate_range(START_DATE, END_DATE)
    index_levels = _simulate_gbm(all_bd)
    vol_path = _simulate_vol_process(len(all_bd))

    # Index DataFrame (all business days)
    index_df = pd.DataFrame({"date": all_bd, "index_level": index_levels})
    index_df["date"] = pd.to_datetime(index_df["date"])

    # Sample ~500 unique dates
    sampled_idx = np.arange(0, len(all_bd), STEP_BD)
    sampled_dates = all_bd[sampled_idx]
    print(f"Sampled {len(sampled_dates)} unique trading dates.")

    print("Building option rows …")
    all_rows = []
    for i, (date, idx_pos) in enumerate(zip(sampled_dates, sampled_idx)):
        S = index_levels[idx_pos]
        sigma_atm = vol_path[idx_pos]
        r = _rate_for_date(date)
        rows = _build_option_rows(pd.Timestamp(date), S, sigma_atm, r)
        all_rows.extend(rows)
        if (i + 1) % 100 == 0:
            print(f"  … {i + 1}/{len(sampled_dates)} dates processed")

    options_df = pd.DataFrame(all_rows)
    print(f"Total option rows: {len(options_df):,}")

    opts_path = os.path.join(output_dir, "spx_options.csv")
    idx_path = os.path.join(output_dir, "spx_index.csv")

    options_df.to_csv(opts_path, index=False)
    index_df.to_csv(idx_path, index=False)
    print(f"Saved options  → {opts_path}")
    print(f"Saved index    → {idx_path}")


if __name__ == "__main__":
    generate_synthetic_data()
