"""
Experiment 3: Economic interpretation of the shallow-put hump via stochastic
volatility — mixture-of-lognormals projected SDF.

Physical measure:
    log(S_T/F) | sigma ~ N( (lambda*sigma - 0.5*sigma^2)*tau,  sigma^2*tau )

Pricing kernel (constant market price of risk lambda):
    Z = (log_ret_P - (lambda*sigma - 0.5*sigma^2)*tau) / (sigma * sqrt(tau))
    M_T = exp( -lambda * Z * sqrt(tau) - 0.5 * lambda^2 * tau )
        = exp( -lambda * epsilon * sqrt(tau) - 0.5 * lambda^2 * tau )

Projected SDF:
    projected_SDF(x) = E[ M_T | log(S_T/F)/sqrt(tau) = x ]

estimated by kernel (histogram) regression on Monte Carlo simulated paths.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Bin grid
# ---------------------------------------------------------------------------
_BIN_EDGES = np.arange(-3.0, 3.05, 0.1)
_BIN_CENTERS = 0.5 * (_BIN_EDGES[:-1] + _BIN_EDGES[1:])


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_projected_sdf(
    sigma_mean: float,
    sigma_std: float,
    lambda_: float,
    tau: float,
    n_sim: int = 200000,
    narrow: bool = False,
) -> dict:
    """
    Simulate the projected stochastic discount factor under stochastic volatility.

    Under the physical measure, each path draws a random log-volatility sigma
    from a lognormal prior and then a standard-normal shock epsilon.  The
    pricing kernel on that path is

        M_T = exp( -lambda_ * epsilon * sqrt(tau) - 0.5 * lambda_^2 * tau )

    The *projected* SDF at normalised return x = log(S_T/F)/sqrt(tau) is
    estimated by averaging M_T within histogram bins of width 0.1 over
    x ∈ [-3, 3].

    Parameters
    ----------
    sigma_mean : float
        Median volatility (lognormal scale parameter, approximate mean for
        narrow distributions).
    sigma_std : float
        Log-space standard deviation of the volatility distribution.
        For narrow=True this is scaled down by a factor of 10.
    lambda_ : float
        Constant market price of risk (Sharpe ratio).
    tau : float
        Time to maturity in years.
    n_sim : int
        Number of Monte Carlo paths.
    narrow : bool
        If True, use sigma_std * 0.1 to represent near-constant volatility.

    Returns
    -------
    dict
        Keys:
          'x'              : np.ndarray of bin centres (shape (60,))
          'sdf'            : np.ndarray of projected SDF values (NaN where
                             insufficient observations)
          'counts'         : np.ndarray of path counts per bin
          'sigma_mean'     : float
          'sigma_std_use'  : float (effective log-space std used)
          'lambda_'        : float
          'tau'            : float
          'narrow'         : bool
    """
    sigma_std_use: float = sigma_std * 0.1 if narrow else sigma_std

    rng = np.random.default_rng(seed=42)

    # sigma ~ LogNormal( log(sigma_mean), sigma_std_use )
    sigma: np.ndarray = rng.lognormal(
        mean=np.log(sigma_mean), sigma=sigma_std_use, size=n_sim
    )
    epsilon: np.ndarray = rng.standard_normal(size=n_sim)

    # Physical-measure log return
    log_ret_P: np.ndarray = (
        (lambda_ * sigma - 0.5 * sigma ** 2) * tau
        + sigma * np.sqrt(tau) * epsilon
    )

    # Pricing kernel  (Z = epsilon, so M_T simplifies to:)
    M_T: np.ndarray = np.exp(
        -lambda_ * epsilon * np.sqrt(tau) - 0.5 * lambda_ ** 2 * tau
    )

    # Normalised return axis
    x_obs: np.ndarray = log_ret_P / np.sqrt(tau)

    # Histogram regression: average M_T within each x bin
    sdf_values = np.full(len(_BIN_CENTERS), np.nan)
    bin_counts = np.zeros(len(_BIN_CENTERS), dtype=np.int64)

    for i, (lo, hi) in enumerate(zip(_BIN_EDGES[:-1], _BIN_EDGES[1:])):
        mask = (x_obs >= lo) & (x_obs < hi)
        count = int(mask.sum())
        bin_counts[i] = count
        if count >= 10:
            sdf_values[i] = float(M_T[mask].mean())

    return {
        'x': _BIN_CENTERS.copy(),
        'sdf': sdf_values,
        'counts': bin_counts,
        'sigma_mean': sigma_mean,
        'sigma_std_use': sigma_std_use,
        'lambda_': lambda_,
        'tau': tau,
        'narrow': narrow,
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _is_hump_visible(
    x: np.ndarray,
    sdf: np.ndarray,
    x_min: float = -1.5,
    x_max: float = 0.5,
    min_bins: int = 5,
    rel_threshold: float = 0.02,
) -> bool:
    """
    Detect whether the projected SDF has a visible hump in [x_min, x_max].

    A hump is declared visible when, after 3-bin smoothing, the curve has a
    local maximum whose rising flank exceeds ``rel_threshold`` times the full
    SDF range within the region.

    Parameters
    ----------
    x : np.ndarray
        Bin centres.
    sdf : np.ndarray
        Projected SDF values (may contain NaN).
    x_min, x_max : float
        Region of interest (shallow-put to ATM zone).
    min_bins : int
        Minimum number of finite bins required for the test.
    rel_threshold : float
        Minimum relative height of the local maximum's rising flank.

    Returns
    -------
    bool
        True if a hump is detected.
    """
    region_mask = np.isfinite(sdf) & (x >= x_min) & (x <= x_max)
    if region_mask.sum() < min_bins:
        return False

    sdf_sub = sdf[region_mask]

    # 3-bin rolling average to reduce Monte Carlo noise
    if len(sdf_sub) >= 3:
        kernel = np.ones(3) / 3.0
        smoothed = np.convolve(sdf_sub, kernel, mode='valid')
    else:
        smoothed = sdf_sub

    if len(smoothed) < 3:
        return False

    sdf_range = float(np.nanmax(sdf_sub) - np.nanmin(sdf_sub))
    diffs = np.diff(smoothed)

    for i in range(len(diffs) - 1):
        if diffs[i] > 0 and diffs[i + 1] < 0:
            if sdf_range > 0 and diffs[i] > rel_threshold * sdf_range:
                return True
    return False


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _add_sdf_curve(
    ax: plt.Axes,
    result: dict,
    label: str,
    color: str,
    linestyle: str = '-',
    linewidth: float = 1.8,
    x_min: float = -2.0,
    x_max: float = 1.5,
) -> None:
    """Plot a single projected-SDF curve, clipped to [x_min, x_max]."""
    x = result['x']
    sdf = result['sdf']
    mask = np.isfinite(sdf) & (x >= x_min) & (x <= x_max)
    ax.plot(
        x[mask], sdf[mask],
        label=label, color=color,
        linestyle=linestyle, linewidth=linewidth,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run experiment 3: stochastic volatility rationalisation of the hump."""
    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results'
    )
    os.makedirs(results_dir, exist_ok=True)

    sigma_mean: float = 0.20
    sigma_std: float = 0.15
    lambda_: float = 0.5
    tau_values = [30 / 365, 90 / 365, 180 / 365, 360 / 365]
    tau_days_list = [30, 90, 180, 360]
    n_sim: int = 300000
    lambda_comp = [0.3, 0.5, 0.7]

    # ── Run all simulations ───────────────────────────────────────────────
    print('Running simulations …')
    sim_cache: dict = {}

    for tau, tau_days in zip(tau_values, tau_days_list):
        for narrow in (False, True):
            key = (tau_days, 'narrow' if narrow else 'wide')
            print(f'  tau={tau_days}d  {"narrow" if narrow else "wide "}', end='', flush=True)
            sim_cache[key] = simulate_projected_sdf(
                sigma_mean, sigma_std, lambda_, tau, n_sim, narrow
            )
            print('  done')

    for lam in lambda_comp:
        key = f'lambda_{lam}'
        print(f'  lambda={lam}  tau=180d  wide', end='', flush=True)
        sim_cache[key] = simulate_projected_sdf(
            sigma_mean, sigma_std, lam, 180 / 365, n_sim, narrow=False
        )
        print('  done')

    # ── Plot 1: narrow vs wide, 2×2 grid ─────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    axes_flat = axes.flatten()

    colors = {'narrow': 'steelblue', 'wide': 'firebrick'}
    linestyles = {'narrow': '--', 'wide': '-'}
    sigma_std_labels = {'narrow': f'σ_disp = {sigma_std * 0.1:.3f}',
                        'wide': f'σ_disp = {sigma_std:.2f}'}

    for ax_idx, (tau, tau_days) in enumerate(zip(tau_values, tau_days_list)):
        ax = axes_flat[ax_idx]
        for scenario in ('wide', 'narrow'):
            key = (tau_days, scenario)
            result = sim_cache[key]
            _add_sdf_curve(
                ax, result,
                label=f'{scenario} ({sigma_std_labels[scenario]})',
                color=colors[scenario],
                linestyle=linestyles[scenario],
            )
        ax.axhline(y=1.0, color='grey', linestyle=':', linewidth=0.8, alpha=0.7)
        ax.axvline(x=0.0, color='grey', linestyle=':', linewidth=0.8, alpha=0.4)
        ax.set_title(f'τ = {tau_days} days', fontsize=11)
        ax.set_xlim(-1.8, 1.5)
        ax.set_ylabel('Projected SDF', fontsize=9)
        ax.set_xlabel('x = log(S_T/F) / √τ', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        'Projected SDF under Stochastic Volatility: Narrow vs Wide Dispersion\n'
        f'(σ_mean={sigma_mean}, λ={lambda_}, n_sim={n_sim:,})',
        fontsize=12,
    )
    plt.tight_layout()
    out1 = os.path.join(results_dir, 'exp3_projected_sdf.png')
    plt.savefig(out1, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Plot 2: comparative statics for λ at τ = 180 days ────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    lambda_colors = {0.3: 'navy', 0.5: 'darkorange', 0.7: 'darkgreen'}

    for lam in lambda_comp:
        key = f'lambda_{lam}'
        result = sim_cache[key]
        _add_sdf_curve(
            ax, result,
            label=f'λ = {lam}',
            color=lambda_colors[lam],
        )

    ax.axhline(y=1.0, color='grey', linestyle=':', linewidth=0.8, alpha=0.7)
    ax.axvline(x=0.0, color='grey', linestyle=':', linewidth=0.8, alpha=0.4)
    ax.set_xlabel('x = log(S_T/F) / √τ', fontsize=11)
    ax.set_ylabel('Projected SDF', fontsize=11)
    ax.set_title(
        f'Comparative Statics: Market Price of Risk λ\n'
        f'(τ = 180 days, wide dispersion, σ_mean={sigma_mean}, σ_disp={sigma_std})',
        fontsize=11,
    )
    ax.set_xlim(-1.8, 1.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    out2 = os.path.join(results_dir, 'exp3_lambda_comparative.png')
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Summary print ─────────────────────────────────────────────────────
    print()
    print('=' * 68)
    print('Experiment 3 Summary: Hump Visibility in Projected SDF')
    print('=' * 68)
    print(f"{'tau (days)':<12}{'scenario':<10}{'hump_visible':<14}{'sigma_disp':<12}")
    print('-' * 50)
    for tau, tau_days in zip(tau_values, tau_days_list):
        for scenario in ('narrow', 'wide'):
            key = (tau_days, scenario)
            result = sim_cache[key]
            hump = _is_hump_visible(result['x'], result['sdf'])
            sig_use = result['sigma_std_use']
            print(f"{tau_days:<12}{scenario:<10}{str(hump):<14}{sig_use:.4f}")

    print()
    print(f"{'Comparative statics: tau=180d, wide dispersion':}")
    print(f"{'lambda':<10}{'hump_visible':<14}")
    print('-' * 26)
    for lam in lambda_comp:
        key = f'lambda_{lam}'
        result = sim_cache[key]
        hump = _is_hump_visible(result['x'], result['sdf'])
        print(f"{lam:<10.1f}{str(hump):<14}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    records = []
    for tau, tau_days in zip(tau_values, tau_days_list):
        for scenario in ('narrow', 'wide'):
            key = (tau_days, scenario)
            result = sim_cache[key]
            for xi, si in zip(result['x'], result['sdf']):
                if np.isfinite(si):
                    records.append({
                        'tau': tau_days,
                        'scenario': scenario,
                        'x': round(float(xi), 3),
                        'projected_sdf': round(float(si), 6),
                    })

    df = pd.DataFrame(records, columns=['tau', 'scenario', 'x', 'projected_sdf'])
    csv_path = os.path.join(results_dir, 'exp3_sdf_values.csv')
    df.to_csv(csv_path, index=False)

    print()
    print(f'Saved {out1}')
    print(f'Saved {out2}')
    print(f'Saved {csv_path}  ({len(df):,} rows)')


if __name__ == '__main__':
    main()
