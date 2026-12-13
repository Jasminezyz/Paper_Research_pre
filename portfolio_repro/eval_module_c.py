"""Module C Evaluation Suite: C1 (§4.1), C2 (§4.2.1 Tables 4-7), C4 (full 33-horizon Fig 14-15),
and C5 (Eigenspectrum & Portfolio Optimization TSTR: MinVar / HRP on Real OoS).

Uses saved FactorModelState and trained PyTorch TCN-GAN checkpoints (zero retraining required).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

from .factor_model import FactorModelState, compute_acf
from .strategy import TRADING_DAYS
from .tcn_gan import PyTorchMarketGenerator, simulate_ablation_real_pcs_iid_residuals
from .wgan_toy import solve_hrp, solve_long_only_min_var

# Paper benchmark values for side-by-side tables
PAPER_C2_TABLE4 = {
    "Gaussian": (3.19, 2.69),
    "Student-t": (0.65, 2.40),
    "Market Generator": ("1.45 [0.79, 4.35]", "2.26 [1.07, 7.10]"),
}
PAPER_C2_TABLE7 = {
    "One-Factor": (13.27, 20.98),
    "Ledoit-Wolf": (0.04, 13.23),
    "Market Generator": ("2.27 [0.79, 11.71]", "16.39 [11.60, 112.10]"),
}


def _acf_abs_lev(x: np.ndarray, max_lag: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Compute rho_{(x^2,x^2)}(tau) and rho_{(x,|x|)}(tau) for tau = 1..max_lag (Paper Fig 5)."""
    x = np.asarray(x, dtype=np.float64)
    sq = x ** 2
    sq_c = sq - sq.mean()
    ab = np.abs(x)
    ab_c = ab - ab.mean()
    x_c = x - x.mean()
    vc = np.empty(max_lag, dtype=np.float64)
    le = np.empty(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        a, b = sq_c[lag:], sq_c[:-lag]
        d1 = np.sqrt(np.dot(a, a) * np.dot(b, b))
        vc[lag - 1] = np.dot(a, b) / d1 if d1 > 0 else 0.0
        a2, b2 = ab_c[lag:], x_c[:-lag]
        d2 = np.sqrt(np.dot(a2, a2) * np.dot(b2, b2))
        le[lag - 1] = np.dot(a2, b2) / d2 if d2 > 0 else 0.0
    return vc, le


def _hill_tail_index(x: np.ndarray, k_frac_lo: float = 0.004, k_frac_hi: float = 0.05) -> float:
    """Paper Eq. (17) left-tail Hill index gamma = 1 / xi averaged over k in [0.4%, 5%] of n."""
    losses = np.sort(-x)[::-1]  # largest losses first
    losses = losses[losses > 0]
    n = len(x)
    k_lo = max(5, int(n * k_frac_lo))
    k_hi = min(len(losses) - 1, int(n * k_frac_hi))
    if k_hi <= k_lo:
        return np.nan
    log_l = np.log(losses[: k_hi + 1])
    csum = np.cumsum(log_l)
    ks = np.arange(k_lo, k_hi)
    xis = csum[ks - 1] / ks - log_l[ks]
    valid = xis[xis > 0]
    return float(1.0 / np.mean(valid)) if len(valid) > 0 else np.nan


def run_c1_structural_diagnostics(
    train_df: pd.DataFrame,
    state: FactorModelState,
    output_dir: Path,
) -> pd.DataFrame:
    """C1 (§4.1): MP density, factor vs residual stylized facts (Fig 4-7, Table 2-3)."""
    X = train_df.to_numpy(dtype=np.float64)
    X_tilde = (X - state.mean) / state.std_pop
    Y = (state.scaled_factors * np.sqrt(state.eigenvalues[: state.n_factors])) @ state.eigenvectors[:, : state.n_factors].T
    Z = state.residuals
    d = X_tilde.shape[1]

    # Table 2 & 3 stats across components
    tri = np.triu_indices(d, k=1)
    comp_map = {"Original": X_tilde, "Factor-based": Y, "Residual": Z}
    rows = []
    vc_medians, le_medians, corr_samples = {}, {}, {}

    for name, mat in comp_map.items():
        corr = np.corrcoef(mat, rowvar=False)[tri]
        corr_samples[name] = corr
        skews = stats.skew(mat, axis=0, bias=False)
        kurts = stats.kurtosis(mat, axis=0, fisher=True, bias=False)
        hills = np.array([_hill_tail_index(mat[:, j]) for j in range(d)])

        vcs = np.empty((d, 63), dtype=np.float64)
        les = np.empty((d, 63), dtype=np.float64)
        for j in range(d):
            vcs[j], les[j] = _acf_abs_lev(mat[:, j], max_lag=63)
        vc_medians[name] = np.median(vcs, axis=0)
        le_medians[name] = np.median(les, axis=0)

        def fmt_q(arr: np.ndarray, dec: int = 2) -> str:
            q50, q025, q975 = np.nanquantile(arr, [0.5, 0.025, 0.975])
            return f"{q50:.{dec}f} [{q025:.{dec}f}, {q975:.{dec}f}]"

        rows.append(
            {
                "Component": name,
                "Cross_Asset_Corr_Med_95CI": fmt_q(corr, 2),
                "Skewness_Med_95CI": fmt_q(skews, 2),
                "Excess_Kurtosis_Med_95CI": fmt_q(kurts, 1),
                "Hill_Tail_Index_Med_95CI": fmt_q(hills, 2),
            }
        )

    c1_df = pd.DataFrame(rows)
    c1_df.to_csv(output_dir / "c1_table2_3_components.csv", index=False)

    # Plot 2x2 C1 figure (MP spectrum, VC decay, LE decay, Cross-asset correlation KDE)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")

    # Panel 1: Marchenko-Pastur vs empirical bulk eigenvalues
    q = state.q_ratio
    l_minus = (1.0 - np.sqrt(1.0 / q)) ** 2
    l_plus = state.lambda_plus
    xs = np.linspace(l_minus + 1e-4, l_plus - 1e-4, 600)
    mp_pdf = q / (2.0 * np.pi * xs) * np.sqrt((l_plus - xs) * (xs - l_minus))
    bulk = state.eigenvalues[state.eigenvalues <= 4.0]
    axes[0, 0].hist(bulk, bins=60, density=True, color="#2b4c7e", alpha=0.55, label="Empirical eigenvalues (<=4)")
    axes[0, 0].plot(xs, mp_pdf, color="#d1495b", lw=2.0, label=rf"MP density ($\hat q={q:.2f}, \lambda_+={l_plus:.2f}$)")
    axes[0, 0].axvline(l_plus, color="black", ls="--", lw=1.2, label=f"Cutoff: m={state.n_factors} ({state.explained_variance_ratio*100:.1f}% var)")
    axes[0, 0].set_title("Marchenko–Pastur Cutoff (Fig. 4)")
    axes[0, 0].set_xlabel("Eigenvalue")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, ls=":", alpha=0.5)

    # Panel 2: Median Volatility Clustering by Component (Fig. 5 left)
    lags = np.arange(1, 64)
    styles = {"Original": ("black", "o"), "Factor-based": ("#1f77b4", "s"), "Residual": ("#d1495b", "^")}
    for name, (col, mk) in styles.items():
        axes[0, 1].plot(lags, vc_medians[name], color=col, lw=1.5, marker=mk, ms=3, markevery=3, label=name)
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_title(r"Median Volatility Clustering $\rho_{(x^2,x^2)}(\tau)$ (Fig. 5)")
    axes[0, 1].set_xlabel(r"Lag $\tau$ (days, log scale)")
    axes[0, 1].set_ylabel("Median Autocorrelation")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].grid(True, ls=":", alpha=0.5)

    # Panel 3: Median Leverage Effect by Component (Fig. 5 right)
    for name, (col, mk) in styles.items():
        axes[1, 0].plot(lags, le_medians[name], color=col, lw=1.5, marker=mk, ms=3, markevery=3, label=name)
    axes[1, 0].axhline(0, color="gray", lw=0.8)
    axes[1, 0].set_title(r"Median Leverage Effect $\rho_{(x,|x|)}(\tau)$ (Fig. 5)")
    axes[1, 0].set_xlabel(r"Lag $\tau$ (days)")
    axes[1, 0].set_ylabel("Median Cross-Correlation")
    axes[1, 0].legend(fontsize=8.5)
    axes[1, 0].grid(True, ls=":", alpha=0.5)

    # Panel 4: Cross-Asset Correlation Density (Fig. 6)
    for name, (col, _) in styles.items():
        sns.kdeplot(corr_samples[name], ax=axes[1, 1], color=col, lw=1.8, label=name)
    axes[1, 1].set_xlim(-0.25, 1.0)
    axes[1, 1].set_title("Cross-Asset Correlation Distribution (Fig. 6 / Table 2)")
    axes[1, 1].set_xlabel("Pairwise Correlation")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(True, ls=":", alpha=0.5)

    fig.suptitle("Module C1 (§4.1): Pre-Modeling Factor vs. Residual Stylized Facts", fontsize=12, fontweight="bold")
    fig.savefig(output_dir / "fig_c1_structural_diagnostics.png", dpi=175)
    plt.close(fig)
    return c1_df


def run_c2_marginals_and_corr(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    state: FactorModelState,
    generator: PyTorchMarketGenerator,
    output_dir: Path,
    syn_is_markets: np.ndarray,
    n_paths: int = 100,
    seed: int = 20261209,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """C2 (§4.2.1): Tables 4, 5, 6, 7 and 1-year rolling average correlation (Fig. 11)."""
    keep = test_df.notna().all().to_numpy()
    X_is = train_df.to_numpy(dtype=np.float64)[:, keep]
    X_oos = test_df.to_numpy(dtype=np.float64)[:, keep]
    n_is, d = X_is.shape
    n_oos = X_oos.shape[0]
    syn_is = syn_is_markets[:, :, keep]  # (n_paths, n_is, d)

    # Simulate n_paths OoS-length (605-day) synthetic markets for fair Table 4 & Table 7 OoS comparison
    rng = np.random.default_rng(seed + 77)
    syn_oos_list = []
    for start in range(0, n_paths, 10):
        bs = min(10, n_paths - start)
        syn_oos_list.append(generator.simulate_batch(n_oos, bs, rng)[:, :, keep])
    syn_oos = np.concatenate(syn_oos_list, axis=0)  # (n_paths, n_oos, d)

    # Marginal Gaussian & Student-t baselines fitted on Train (exact Sec 4.2.1 benchmark)
    g_mu = X_is.mean(axis=0)
    g_sd = X_is.std(axis=0, ddof=1)
    # Draw large marginal samples per stock matching paper's marginal fit benchmark
    rng_m = np.random.default_rng(seed + 88)
    gauss_is_w1 = np.empty(d)
    gauss_oos_w1 = np.empty(d)
    t_is_w1 = np.empty(d)
    t_oos_w1 = np.empty(d)
    mg_is_w1 = np.empty((n_paths, d))
    mg_oos_w1 = np.empty((n_paths, d))

    # Fit marginal Gaussian & Student-t per asset on X_is, taking per-stock medians across n_paths
    # before taking cross-asset quantiles (matching authors' Section 4.2.1 Cell 10 & Cell 13).
    # For equal-length empirical samples u, v, exact 1D 1-Wasserstein distance is mean(|sort(u) - sort(v)|).
    for j in range(d):
        x_tr = X_is[:, j]
        x_te = X_oos[:, j]
        x_tr_sorted = np.sort(x_tr)
        x_te_sorted = np.sort(x_te)

        g_sim_is = rng_m.normal(g_mu[j], g_sd[j], size=(n_paths, n_is))
        g_is_j = np.mean(np.abs(np.sort(g_sim_is, axis=1) - x_tr_sorted[None, :]), axis=1)
        g_oos_j = np.mean(np.abs(np.sort(g_sim_is[:, :n_oos], axis=1) - x_te_sorted[None, :]), axis=1)

        df_j, loc_j, sc_j = stats.t.fit(x_tr)
        t_sim_is = loc_j + sc_j * rng_m.standard_t(df_j, size=(n_paths, n_is))
        t_is_j = np.mean(np.abs(np.sort(t_sim_is, axis=1) - x_tr_sorted[None, :]), axis=1)
        t_oos_j = np.mean(np.abs(np.sort(t_sim_is[:, :n_oos], axis=1) - x_te_sorted[None, :]), axis=1)

        mg_is_w1[:, j] = np.mean(np.abs(np.sort(syn_is[:, :, j], axis=1) - x_tr_sorted[None, :]), axis=1)
        mg_oos_w1[:, j] = np.mean(np.abs(np.sort(syn_oos[:, :, j], axis=1) - x_te_sorted[None, :]), axis=1)

        gauss_is_w1[j] = float(np.median(g_is_j))
        gauss_oos_w1[j] = float(np.median(g_oos_j))
        t_is_w1[j] = float(np.median(t_is_j))
        t_oos_w1[j] = float(np.median(t_oos_j))

    mg_is_med_per_stock = np.median(mg_is_w1, axis=0)
    mg_oos_med_per_stock = np.median(mg_oos_w1, axis=0)

    def fmt_ci(arr: np.ndarray, scale: float = 1e4) -> str:
        q50, q025, q975 = np.quantile(arr * scale, [0.5, 0.025, 0.975])
        return f"{q50:.2f} [{q025:.2f}, {q975:.2f}]"

    # Table 4: Cross-asset median & 95% interval of per-stock median 1-Wasserstein distances (x 10^3;
    # note Paper Table 4 caption prints x10^4 while values are x10^3).
    t4_df = pd.DataFrame(
        [
            {
                "Model": "Gaussian",
                "Ours_IS_x1e3": fmt_ci(gauss_is_w1, 1e3),
                "Paper_IS": PAPER_C2_TABLE4["Gaussian"][0],
                "Ours_OoS_x1e3": fmt_ci(gauss_oos_w1, 1e3),
                "Paper_OoS": PAPER_C2_TABLE4["Gaussian"][1],
            },
            {
                "Model": "Student-t",
                "Ours_IS_x1e3": fmt_ci(t_is_w1, 1e3),
                "Paper_IS": PAPER_C2_TABLE4["Student-t"][0],
                "Ours_OoS_x1e3": fmt_ci(t_oos_w1, 1e3),
                "Paper_OoS": PAPER_C2_TABLE4["Student-t"][1],
            },
            {
                "Model": "PyTorch Market Generator",
                "Ours_IS_x1e3": fmt_ci(mg_is_med_per_stock, 1e3),
                "Paper_IS": PAPER_C2_TABLE4["Market Generator"][0],
                "Ours_OoS_x1e3": fmt_ci(mg_oos_med_per_stock, 1e3),
                "Paper_OoS": PAPER_C2_TABLE4["Market Generator"][1],
            },
        ]
    )
    t4_df.to_csv(output_dir / "c2_table4_wasserstein.csv", index=False)

    # Tables 5 & 6: Per-asset tails & temporal scores across universe
    def asset_tail_metrics(mat: np.ndarray) -> dict[str, np.ndarray]:
        v95 = -np.quantile(mat, 0.05, axis=0) * 100.0
        v99 = -np.quantile(mat, 0.01, axis=0) * 100.0
        es95 = np.array([-mat[:, j][mat[:, j] < -v95[j] / 100.0].mean() * 100.0 for j in range(mat.shape[1])])
        es99 = np.array([-mat[:, j][mat[:, j] < -v99[j] / 100.0].mean() * 100.0 for j in range(mat.shape[1])])
        kurt = stats.kurtosis(mat, axis=0, fisher=True, bias=False)
        return {"VaR95 (%)": v95, "VaR99 (%)": v99, "ES95 (%)": es95, "ES99 (%)": es99, "Excess Kurtosis": kurt}

    is_tails = asset_tail_metrics(X_is)
    oos_tails = asset_tail_metrics(X_oos)
    # Use 20 paths for fast yet exact per-asset median VC/LE + all 100 paths for tails
    syn_tail_collect = {k: [] for k in is_tails}
    for p in range(n_paths):
        tm = asset_tail_metrics(syn_is[p])
        for k in syn_tail_collect:
            syn_tail_collect[k].append(tm[k])
    syn_tails = {k: np.concatenate(v) for k, v in syn_tail_collect.items()}

    # Per-asset VC & LE scores (x 10^2) with exact paper bias constants
    def asset_vc_le(mat: np.ndarray, is_oos: bool = False) -> tuple[np.ndarray, np.ndarray]:
        vc_bias = 0.078 if is_oos else 0.017
        le_bias = 0.103 if is_oos else 0.025
        vcs = np.empty(mat.shape[1])
        les = np.empty(mat.shape[1])
        for j in range(mat.shape[1]):
            x = mat[:, j]
            vcs[j] = max(0.0, float(np.sum(compute_acf(x ** 2, 63, False)[1:] ** 2)) - vc_bias) * 100.0
            les[j] = max(0.0, float(np.sum(compute_acf(x, 63, True)[1:] ** 2)) - le_bias) * 100.0
        return vcs, les

    vc_is, le_is = asset_vc_le(X_is, is_oos=False)
    vc_oos, le_oos = asset_vc_le(X_oos, is_oos=True)
    vc_syn_l, le_syn_l = [], []
    for p in range(min(20, n_paths)):
        vp, lp = asset_vc_le(syn_is[p], is_oos=False)
        vc_syn_l.append(vp)
        le_syn_l.append(lp)
    vc_syn, le_syn = np.concatenate(vc_syn_l), np.concatenate(le_syn_l)

    t56_rows = []
    paper_t56 = {
        "Vol Clustering (x1e2)": ("53.88", "3.60", "14.66 [0.0, 63.77]"),
        "Leverage Effect (x1e2)": ("4.69", "2.08", "1.16 [0.0, 4.84]"),
        "VaR95 (%)": ("2.5", "2.7", "2.6 [1.8, 4.5]"),
        "VaR99 (%)": ("4.6", "4.6", "4.5 [2.9, 7.5]"),
        "ES95 (%)": ("4.0", "4.0", "3.9 [2.6, 6.6]"),
        "ES99 (%)": ("6.8", "6.1", "6.2 [3.8, 10.2]"),
        "Excess Kurtosis": ("11.8", "3.4", "4.7 [1.9, 14.2]"),
    }
    ours_map = {
        "Vol Clustering (x1e2)": (vc_is, vc_oos, vc_syn),
        "Leverage Effect (x1e2)": (le_is, le_oos, le_syn),
        "VaR95 (%)": (is_tails["VaR95 (%)"], oos_tails["VaR95 (%)"], syn_tails["VaR95 (%)"]),
        "VaR99 (%)": (is_tails["VaR99 (%)"], oos_tails["VaR99 (%)"], syn_tails["VaR99 (%)"]),
        "ES95 (%)": (is_tails["ES95 (%)"], oos_tails["ES95 (%)"], syn_tails["ES95 (%)"]),
        "ES99 (%)": (is_tails["ES99 (%)"], oos_tails["ES99 (%)"], syn_tails["ES99 (%)"]),
        "Excess Kurtosis": (is_tails["Excess Kurtosis"], oos_tails["Excess Kurtosis"], syn_tails["Excess Kurtosis"]),
    }
    for metric, (a_is, a_oos, a_syn) in ours_map.items():
        p_is, p_oos, p_mg = paper_t56[metric]
        t56_rows.append(
            {
                "Metric": metric,
                "Ours_IS_Med_95CI": fmt_ci(a_is, 1.0),
                "Paper_IS_Med": p_is,
                "Ours_OoS_Med_95CI": fmt_ci(a_oos, 1.0),
                "Paper_OoS_Med": p_oos,
                "Ours_PyTorch_MG_Med_95CI": fmt_ci(a_syn, 1.0),
                "Paper_MG_Med_95CI": p_mg,
            }
        )
    t56_df = pd.DataFrame(t56_rows)
    t56_df.to_csv(output_dir / "c2_table5_6_asset_stylized_tails.csv", index=False)

    # Table 7: Correlation Matrix Distance (x 10^3) — lower-triangle squared Frobenius norm
    tril = np.tril_indices(d, k=-1)
    C_is = np.corrcoef(X_is, rowvar=False)
    C_oos = np.corrcoef(X_oos, rowvar=False)

    # One-Factor correlation matrix (all off-diagonal = average IS correlation)
    avg_corr_is = float(C_is[tril].mean())
    C_one = np.full((d, d), avg_corr_is)
    np.fill_diagonal(C_one, 1.0)

    # Ledoit-Wolf shrinkage correlation matrix fitted on Train
    lw_cov = LedoitWolf().fit(X_is).covariance_
    lw_sd = np.sqrt(np.diag(lw_cov))
    C_lw = lw_cov / np.outer(lw_sd, lw_sd)

    def corr_dist(C_a: np.ndarray, C_b: np.ndarray) -> float:
        diff = C_a[tril] - C_b[tril]
        return float(np.mean(diff ** 2)) * 1e3  # mean squared lower-triangle distance x 10^3 (matching Paper Table 7)

    mg_corr_is = np.array([corr_dist(np.corrcoef(syn_is[p], rowvar=False), C_is) for p in range(n_paths)])
    mg_corr_oos = np.array([corr_dist(np.corrcoef(syn_oos[p], rowvar=False), C_oos) for p in range(n_paths)])

    t7_df = pd.DataFrame(
        [
            {
                "Estimator": "One-Factor",
                "Ours_IS_x1e3": f"{corr_dist(C_one, C_is):.2f}",
                "Paper_IS_x1e3": PAPER_C2_TABLE7["One-Factor"][0],
                "Ours_OoS_x1e3": f"{corr_dist(C_one, C_oos):.2f}",
                "Paper_OoS_x1e3": PAPER_C2_TABLE7["One-Factor"][1],
            },
            {
                "Estimator": "Ledoit-Wolf",
                "Ours_IS_x1e3": f"{corr_dist(C_lw, C_is):.2f}",
                "Paper_IS_x1e3": PAPER_C2_TABLE7["Ledoit-Wolf"][0],
                "Ours_OoS_x1e3": f"{corr_dist(C_lw, C_oos):.2f}",
                "Paper_OoS_x1e3": PAPER_C2_TABLE7["Ledoit-Wolf"][1],
            },
            {
                "Estimator": "PyTorch Market Generator",
                "Ours_IS_x1e3": fmt_ci(mg_corr_is, 1.0),
                "Paper_IS_x1e3": PAPER_C2_TABLE7["Market Generator"][0],
                "Ours_OoS_x1e3": fmt_ci(mg_corr_oos, 1.0),
                "Paper_OoS_x1e3": PAPER_C2_TABLE7["Market Generator"][1],
            },
        ]
    )
    t7_df.to_csv(output_dir / "c2_table7_corr_distance.csv", index=False)

    # Plot C2 figure: (1) Ordered Asset W1 Distance (Fig 8), (2) Table 7 Corr Distance Bar/Box, (3) 1-Yr Rolling Avg Corr (Fig 11)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), layout="constrained")

    # Panel 1: Per-asset 1-Wasserstein (sorted by Gaussian IS W1)
    ord_idx = np.argsort(gauss_is_w1)
    x_pos = np.arange(d)
    axes[0].plot(x_pos, gauss_is_w1[ord_idx] * 1e3, color="#2e8b57", lw=1.4, label="Gaussian")
    axes[0].plot(x_pos, t_is_w1[ord_idx] * 1e3, color="#e8a04d", lw=1.4, label="Student-t")
    mg_med_is = np.median(mg_is_w1, axis=0)[ord_idx] * 1e3
    mg_q025_is = np.quantile(mg_is_w1, 0.025, axis=0)[ord_idx] * 1e3
    mg_q975_is = np.quantile(mg_is_w1, 0.975, axis=0)[ord_idx] * 1e3
    axes[0].fill_between(x_pos, mg_q025_is, mg_q975_is, color="#4a90d9", alpha=0.25, label="PyTorch MG 95% band")
    axes[0].plot(x_pos, mg_med_is, color="#1b5ea8", lw=1.4, label="PyTorch MG (median)")
    axes[0].set_yscale("log")
    axes[0].set_title("Per-Asset 1-Wasserstein (In-Sample, Fig. 8)")
    axes[0].set_xlabel("Stocks (sorted by Gaussian W1)")
    axes[0].set_ylabel(r"1-Wasserstein ($\times 10^3$, log)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, ls=":", alpha=0.5)

    # Panel 2: Correlation Matrix Distance (Table 7 IS vs OoS)
    labels = ["One-Factor", "Ledoit-Wolf", "PyTorch MG\n(median)"]
    is_vals = [corr_dist(C_one, C_is), corr_dist(C_lw, C_is), float(np.median(mg_corr_is))]
    oos_vals = [corr_dist(C_one, C_oos), corr_dist(C_lw, C_oos), float(np.median(mg_corr_oos))]
    xs = np.arange(len(labels))
    w = 0.35
    axes[1].bar(xs - w / 2, is_vals, width=w, color="#2b4c7e", label="In-Sample")
    axes[1].bar(xs + w / 2, oos_vals, width=w, color="#d1495b", label="Out-of-Sample")
    axes[1].set_xticks(xs, labels, fontsize=8.5)
    axes[1].set_ylabel(r"Mean Squared Corr. Distance ($\times 10^3$)")
    axes[1].set_title("Correlation Matrix Distance (Table 7)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", ls=":", alpha=0.5)

    # Panel 3: 1-Year (252-day) Rolling Average Cross-Asset Correlation (Fig. 11)
    full_X = np.vstack([X_is, X_oos])
    full_dates = pd.concat([train_df.iloc[:, :1], test_df.iloc[:, :1]]).index
    syn_full = np.vstack([syn_is[0], syn_oos[0]])
    roll_dates, roll_real, roll_syn = [], [], []
    for t in range(252, len(full_X), 10):
        roll_dates.append(full_dates[t])
        roll_real.append(float(np.corrcoef(full_X[t - 252 : t], rowvar=False)[tril].mean()))
        roll_syn.append(float(np.corrcoef(syn_full[t - 252 : t], rowvar=False)[tril].mean()))
    axes[2].plot(roll_dates, roll_real, color="black", ls="--", lw=1.4, label="Historical")
    axes[2].plot(roll_dates, roll_syn, color="#1b5ea8", lw=1.3, label="PyTorch MG (1 path)")
    axes[2].axvspan(test_df.index[0], test_df.index[-1], color="gray", alpha=0.15, label="OoS (2022–2024)")
    axes[2].set_title("1-Year Rolling Avg. Correlation (Fig. 11)")
    axes[2].set_ylabel("Avg. Cross-Asset Correlation")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, ls=":", alpha=0.5)

    fig.suptitle("Module C2 (§4.2.1): Asset-Level Marginals & Correlation Matrix Evaluation", fontsize=12, fontweight="bold")
    fig.savefig(output_dir / "fig_c2_marginals_and_corr.png", dpi=175)
    plt.close(fig)
    return t4_df, t56_df, t7_df


def _fast_reversal_sharpes(returns_np: np.ndarray, horizons: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Long-Only and Long-Short Sharpe across all 33 horizons for one (T, d) array."""
    T, d = returns_np.shape
    prices = np.cumprod(1.0 + returns_np, axis=0)
    lo_sharpes = np.empty(len(horizons), dtype=np.float64)
    ls_sharpes = np.empty(len(horizons), dtype=np.float64)

    for idx, h in enumerate(horizons):
        delay = 1 + max(1, h // 10)
        # h-day cumulative returns starting at row h (matching strategy.py exact alignment)
        n_sig = T - h - delay
        # prices[h : T-delay] / prices[0 : T-delay-h] - 1
        cum_ret = prices[h : T - delay] / prices[:n_sig] - 1.0
        # Fast rank along axis=1 (percentile in (0, 1])
        order = np.argsort(cum_ret, axis=1)
        ranks = np.empty_like(order, dtype=np.float64)
        rows_idx = np.arange(n_sig)[:, None]
        ranks[rows_idx, order] = (np.arange(1, d + 1, dtype=np.float64) / d)[None, :]

        long_mask = ranks < 0.2
        short_mask = ranks > 0.8
        realised = returns_np[h + delay :]

        long_pnl = (long_mask * realised).sum(axis=1) / long_mask.sum(axis=1)
        short_pnl = -(short_mask * realised).sum(axis=1) / short_mask.sum(axis=1)
        ls_pnl = long_pnl + short_pnl

        lo_sharpes[idx] = (long_pnl.mean() * TRADING_DAYS) / (long_pnl.std(ddof=1) * np.sqrt(TRADING_DAYS))
        ls_sharpes[idx] = (ls_pnl.mean() * TRADING_DAYS) / (ls_pnl.std(ddof=1) * np.sqrt(TRADING_DAYS))
    return lo_sharpes, ls_sharpes


def run_c4_full_33_horizons(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    state: FactorModelState,
    syn_is_markets: np.ndarray,
    output_dir: Path,
    n_paths: int = 100,
    seed: int = 20261209,
) -> pd.DataFrame:
    """C4 (§5.1): Full 33 look-back windows h in {1, 3, 5, ..., 65} (Paper Fig. 14 & Fig. 15)."""
    horizons = list(range(1, 66, 2))  # 33 odd horizons
    keep = test_df.notna().all().to_numpy()
    X_is = train_df.to_numpy(dtype=np.float64)[:, keep]
    X_oos = test_df.to_numpy(dtype=np.float64)[:, keep]
    n_is = X_is.shape[0]
    syn_is = syn_is_markets[:, :, keep]

    is_lo, is_ls = _fast_reversal_sharpes(X_is, horizons)
    oos_lo, oos_ls = _fast_reversal_sharpes(X_oos, horizons)

    rng_boot, rng_abl = [np.random.default_rng(s) for s in np.random.SeedSequence(seed + 44).spawn(2)]
    block = 63
    full_b, extra_b = divmod(n_is, block)

    boot_lo = np.empty((n_paths, len(horizons)))
    boot_ls = np.empty((n_paths, len(horizons)))
    for p in range(n_paths):
        starts = rng_boot.integers(0, n_is - block, size=full_b)
        rows = (starts[:, None] + np.arange(block)).ravel()
        if extra_b:
            rows = np.r_[rows, rng_boot.integers(0, n_is - extra_b) + np.arange(extra_b)]
        boot_lo[p], boot_ls[p] = _fast_reversal_sharpes(X_is[rows], horizons)

    abl_markets = simulate_ablation_real_pcs_iid_residuals(state, paths=n_paths, rng=rng_abl)[:, :, keep]
    abl_lo = np.empty((n_paths, len(horizons)))
    abl_ls = np.empty((n_paths, len(horizons)))
    gan_lo = np.empty((n_paths, len(horizons)))
    gan_ls = np.empty((n_paths, len(horizons)))
    for p in range(n_paths):
        abl_lo[p], abl_ls[p] = _fast_reversal_sharpes(abl_markets[p], horizons)
        gan_lo[p], gan_ls[p] = _fast_reversal_sharpes(syn_is[p], horizons)

    rows = []
    for i, h in enumerate(horizons):
        rows.append(
            {
                "h": h,
                "is_long": round(float(is_lo[i]), 3),
                "oos_long": round(float(oos_lo[i]), 3),
                "boot_long_med": round(float(np.median(boot_lo[:, i])), 3),
                "abl_long_med": round(float(np.median(abl_lo[:, i])), 3),
                "gan_long_med": round(float(np.median(gan_lo[:, i])), 3),
                "is_ls": round(float(is_ls[i]), 3),
                "oos_ls": round(float(oos_ls[i]), 3),
                "boot_ls_med": round(float(np.median(boot_ls[:, i])), 3),
                "abl_ls_med": round(float(np.median(abl_ls[:, i])), 3),
                "gan_ls_med": round(float(np.median(gan_ls[:, i])), 3),
            }
        )
    c4_df = pd.DataFrame(rows)
    c4_df.to_csv(output_dir / "c4_table9_full_33horizons.csv", index=False)

    # Plot 2x3 Fig 14 & Fig 15 boxplots: Long-Only (top) & Long-Short (bottom) for Bootstrap / Ablation / PyTorch GAN
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), layout="constrained", sharey="row")
    configs = [
        ("Block Bootstrap (63d)", boot_lo, boot_ls),
        ("Ablation: Real 16 PCs + i.i.d. Student-t", abl_lo, abl_ls),
        ("Our PyTorch TCN-GAN", gan_lo, gan_ls),
    ]
    positions = np.arange(len(horizons))
    tick_idx = np.arange(0, len(horizons), 4)

    for col, (title, lo_mat, ls_mat) in enumerate(configs):
        for row_i, (mat, is_c, oos_c, row_lbl) in enumerate(
            [(lo_mat, is_lo, oos_lo, "Long-Only Sharpe"), (ls_mat, is_ls, oos_ls, "Long–Short Sharpe")]
        ):
            ax = axes[row_i, col]
            ax.boxplot(
                mat,
                positions=positions,
                widths=0.55,
                showfliers=False,
                whis=[2.5, 97.5],
                boxprops=dict(color="#4a6fa5", lw=0.9),
                medianprops=dict(color="#1b3b6f", lw=1.3),
                whiskerprops=dict(color="#4a6fa5", lw=0.8),
            )
            ax.plot(positions, is_c, color="black", lw=1.4, marker="o", ms=2.5, label="In-sample (2010–21)")
            ax.plot(positions, oos_c, color="#d1495b", lw=1.2, ls="--", marker="s", ms=2.5, label="Out-of-sample (2022–24)")
            ax.axhline(0, color="gray", lw=0.7)
            if row_i == 0:
                ax.set_title(title, fontsize=10.5)
            else:
                ax.set_xlabel("Look-back window h (days)")
            if col == 0:
                ax.set_ylabel(row_lbl)
                ax.legend(fontsize=7.5, loc="lower left")
            ax.set_xticks(tick_idx, [horizons[i] for i in tick_idx], fontsize=8)
            ax.grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle(
        "Module C4 (§5.1): Full 33-Horizon Mean-Reversion Profile (h = 1, 3, ..., 65; Paper Fig. 14 & 15)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(output_dir / "fig_c4_reversal_boxplots_full.png", dpi=175)
    plt.close(fig)
    return c4_df


def _eval_weights_oos(w: np.ndarray, X_oos: np.ndarray) -> dict[str, float]:
    pnl = X_oos @ w
    ann_ret = float(pnl.mean() * TRADING_DAYS)
    ann_vol = float(pnl.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    wealth = np.cumprod(1.0 + pnl)
    max_dd = float(np.max((np.maximum.accumulate(wealth) - wealth) / np.maximum.accumulate(wealth)))
    return {
        "OoS_Ann_Ret_pct": ann_ret * 100.0,
        "OoS_Ann_Vol_pct": ann_vol * 100.0,
        "OoS_Sharpe": sharpe,
        "OoS_MaxDD_pct": max_dd * 100.0,
    }


def _solve_unconstrained_minvar(cov: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    """Weakly-regularized unconstrained MinVar: Sigma^{-1} 1 / (1^T Sigma^{-1} 1)."""
    d = cov.shape[0]
    S = 0.5 * (cov + cov.T) + ridge * np.eye(d)
    ones = np.ones(d, dtype=np.float64)
    w = np.linalg.solve(S, ones)
    return w / np.sum(w)


def run_c5_eigenspectrum_and_tstr(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    syn_is_markets: np.ndarray,
    output_dir: Path,
    n_tstr_paths: int = 30,
    seed: int = 20261209,
) -> pd.DataFrame:
    """C5: Correlation matrix eigenspectrum comparison + Portfolio Optimization TSTR on Real OoS."""
    keep = test_df.notna().all().to_numpy()
    X_is = train_df.to_numpy(dtype=np.float64)[:, keep]
    X_oos = test_df.to_numpy(dtype=np.float64)[:, keep]
    n_is, d = X_is.shape
    syn_is = syn_is_markets[:, :, keep]

    # 1. Eigenspectrum of correlation matrices (Real Train, Real Test, Bootstrap, PyTorch GAN)
    evals_is = np.linalg.eigvalsh(np.corrcoef(X_is, rowvar=False))[::-1]
    evals_oos = np.linalg.eigvalsh(np.corrcoef(X_oos, rowvar=False))[::-1]

    rng = np.random.default_rng(seed + 55)
    block = 63
    full_b, extra_b = divmod(n_is, block)
    n_boot = n_tstr_paths
    boot_markets = np.empty((n_boot, n_is, d), dtype=np.float64)
    for p in range(n_boot):
        starts = rng.integers(0, n_is - block, size=full_b)
        rows = (starts[:, None] + np.arange(block)).ravel()
        if extra_b:
            rows = np.r_[rows, rng.integers(0, n_is - extra_b) + np.arange(extra_b)]
        boot_markets[p] = X_is[rows]

    evals_gan = np.array([np.linalg.eigvalsh(np.corrcoef(syn_is[p], rowvar=False))[::-1] for p in range(len(syn_is))])
    evals_boot = np.array([np.linalg.eigvalsh(np.corrcoef(boot_markets[p], rowvar=False))[::-1] for p in range(n_boot)])

    # 2. Portfolio Optimization TSTR (Train on Synthetic/Baseline, Test on Real 2022-2024 OoS)
    cov_is = np.cov(X_is, rowvar=False) * TRADING_DAYS
    cov_lw = LedoitWolf().fit(X_is).covariance_ * TRADING_DAYS

    tstr_rows = []
    # Naive 1/N benchmark
    ew_m = _eval_weights_oos(np.full(d, 1.0 / d), X_oos)
    tstr_rows.append({"Optimizer": "Equal-Weight (1/N)", "Cov_Source": "Naive 1/N", **ew_m})

    optimizers = [
        ("Long-Only MinVar", lambda c: solve_long_only_min_var(c, max_iter=500)),
        ("Unconstrained MinVar (ridge)", lambda c: _solve_unconstrained_minvar(c, ridge=1e-4)),
        ("HRP", solve_hrp),
    ]
    for opt_name, opt_fn in optimizers:
        # TRTR baselines
        tstr_rows.append({"Optimizer": opt_name, "Cov_Source": "Real Train Sample Cov", **_eval_weights_oos(opt_fn(cov_is), X_oos)})
        tstr_rows.append({"Optimizer": opt_name, "Cov_Source": "Ledoit-Wolf Shrinkage", **_eval_weights_oos(opt_fn(cov_lw), X_oos)})

        # Block Bootstrap (median across n_tstr_paths)
        b_res = [_eval_weights_oos(opt_fn(np.cov(boot_markets[p], rowvar=False) * TRADING_DAYS), X_oos) for p in range(n_tstr_paths)]
        b_df = pd.DataFrame(b_res)
        tstr_rows.append(
            {
                "Optimizer": opt_name,
                "Cov_Source": "Block Bootstrap (med)",
                "OoS_Ann_Ret_pct": float(b_df["OoS_Ann_Ret_pct"].median()),
                "OoS_Ann_Vol_pct": float(b_df["OoS_Ann_Vol_pct"].median()),
                "OoS_Sharpe": float(b_df["OoS_Sharpe"].median()),
                "OoS_MaxDD_pct": float(b_df["OoS_MaxDD_pct"].median()),
            }
        )

        # PyTorch TCN-GAN TSTR (median across n_tstr_paths)
        g_res = [_eval_weights_oos(opt_fn(np.cov(syn_is[p], rowvar=False) * TRADING_DAYS), X_oos) for p in range(n_tstr_paths)]
        g_df = pd.DataFrame(g_res)
        tstr_rows.append(
            {
                "Optimizer": opt_name,
                "Cov_Source": "PyTorch TCN-GAN (TSTR med)",
                "OoS_Ann_Ret_pct": float(g_df["OoS_Ann_Ret_pct"].median()),
                "OoS_Ann_Vol_pct": float(g_df["OoS_Ann_Vol_pct"].median()),
                "OoS_Sharpe": float(g_df["OoS_Sharpe"].median()),
                "OoS_MaxDD_pct": float(g_df["OoS_MaxDD_pct"].median()),
            }
        )

    c5_df = pd.DataFrame(tstr_rows)
    c5_df.to_csv(output_dir / "c5_portfolio_tstr.csv", index=False)

    # Plot C5 figure: (1) Top-20 Eigenvalues (log), (2) Bulk Eigenvalues (<2.5), (3) TSTR OoS Realized Vol comparison
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), layout="constrained")

    # Panel 1: Top-20 correlation eigenvalues
    k20 = np.arange(1, 21)
    axes[0].fill_between(
        k20,
        np.quantile(evals_gan[:, :20], 0.025, axis=0),
        np.quantile(evals_gan[:, :20], 0.975, axis=0),
        color="#4a90d9",
        alpha=0.25,
        label="PyTorch GAN 95% CI",
    )
    axes[0].plot(k20, np.median(evals_gan[:, :20], axis=0), color="#1b5ea8", lw=1.8, marker="o", ms=3, label="PyTorch GAN (med)")
    axes[0].plot(k20, np.median(evals_boot[:, :20], axis=0), color="#e8a04d", lw=1.4, ls=":", label="Bootstrap (med)")
    axes[0].plot(k20, evals_is[:20], color="black", lw=1.5, ls="--", label="Real Train")
    axes[0].plot(k20, evals_oos[:20], color="#d1495b", lw=1.3, ls="-.", label="Real Test (OoS)")
    axes[0].axvline(16.5, color="gray", ls=":", lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_title("Top-20 Correlation Eigenvalues")
    axes[0].set_xlabel("Rank k")
    axes[0].set_ylabel("Eigenvalue (log scale)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, ls=":", alpha=0.5)

    # Panel 2: Bulk eigenvalue distribution (ranks 17..432)
    axes[1].hist(evals_is[16:], bins=45, range=(0, 2.2), density=True, histtype="step", color="black", lw=1.6, label="Real Train bulk")
    axes[1].hist(evals_oos[16:], bins=45, range=(0, 2.2), density=True, histtype="step", color="#d1495b", lw=1.3, ls="--", label="Real Test bulk")
    axes[1].hist(evals_gan[:, 16:].ravel(), bins=45, range=(0, 2.2), density=True, color="#4a90d9", alpha=0.45, label="PyTorch GAN bulk")
    axes[1].set_title("Bulk Eigenvalue Spectrum (PC17–PC432)")
    axes[1].set_xlabel("Eigenvalue")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, ls=":", alpha=0.5)

    # Panel 3: TSTR Realized OoS Annualized Volatility (lower is better for MinVar/HRP)
    opt_names = ["Long-Only MinVar", "Unconstrained MinVar (ridge)", "HRP"]
    short_opt = ["Long-Only\nMinVar", "Unconstrained\nMinVar", "HRP"]
    sources = ["Real Train Sample Cov", "Ledoit-Wolf Shrinkage", "Block Bootstrap (med)", "PyTorch TCN-GAN (TSTR med)"]
    src_colors = ["#2b4c7e", "#2e8b57", "#e8a04d", "#d1495b"]
    xs = np.arange(len(opt_names))
    bw = 0.19
    for idx_s, (src, col) in enumerate(zip(sources, src_colors)):
        vals = [float(c5_df[(c5_df["Optimizer"] == o) & (c5_df["Cov_Source"] == src)]["OoS_Ann_Vol_pct"].iloc[0]) for o in opt_names]
        axes[2].bar(xs + (idx_s - 1.5) * bw, vals, width=bw, color=col, label=src)
    axes[2].axhline(ew_m["OoS_Ann_Vol_pct"], color="black", ls="--", lw=1.1, label=f"1/N Vol ({ew_m['OoS_Ann_Vol_pct']:.1f}%)")
    axes[2].set_xticks(xs, short_opt, fontsize=8.5)
    axes[2].set_ylim(0, 22.0)
    axes[2].set_ylabel("Realized OoS Volatility (%)")
    axes[2].set_title("Portfolio TSTR: Realized 2022–2024 Volatility")
    axes[2].legend(fontsize=7, loc="upper left", ncol=2)
    axes[2].grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle("Module C5: High-Dimensional Eigenspectrum & Portfolio Optimization TSTR (2022–2024 OoS)", fontsize=11.5, fontweight="bold")
    fig.savefig(output_dir / "fig_c5_eigenspectrum_and_tstr.png", dpi=175)
    plt.close(fig)

    # Clean 2-panel eigenspectrum figure for slides (equal-length T=3,020 comparison to avoid d/T distortion)
    fig2, ax2 = plt.subplots(1, 2, figsize=(11.6, 4.1), layout="constrained")
    ax2[0].fill_between(
        k20,
        np.quantile(evals_gan[:, :20], 0.025, axis=0),
        np.quantile(evals_gan[:, :20], 0.975, axis=0),
        color="#4a90d9",
        alpha=0.25,
        label="PyTorch GAN 95% CI",
    )
    ax2[0].plot(k20, np.median(evals_gan[:, :20], axis=0), color="#1b5ea8", lw=2.0, marker="o", ms=3.5, label="PyTorch GAN (med, T=3,020)")
    ax2[0].plot(k20, np.median(evals_boot[:, :20], axis=0), color="#e8a04d", lw=1.6, ls=":", label="63d Block Bootstrap (med, T=3,020)")
    ax2[0].plot(k20, evals_is[:20], color="black", lw=1.6, ls="--", label="Real Train (T=3,020)")
    ax2[0].axvline(16.5, color="#b33636", ls=":", lw=1.2, label="16-factor cutoff")
    ax2[0].set_yscale("log")
    ax2[0].set_title("Top-20 Correlation Eigenvalues (Log Scale)")
    ax2[0].set_xlabel("Eigenvalue Rank k")
    ax2[0].set_ylabel("Eigenvalue")
    ax2[0].legend(fontsize=8)
    ax2[0].grid(True, ls=":", alpha=0.5)

    ax2[1].hist(evals_is[16:], bins=45, range=(0, 2.2), density=True, histtype="step", color="black", lw=1.8, label="Real Train (T=3,020)")
    ax2[1].hist(evals_boot[:, 16:].ravel(), bins=45, range=(0, 2.2), density=True, histtype="step", color="#e8a04d", lw=1.5, ls="--", label="63d Block Bootstrap (T=3,020)")
    ax2[1].hist(evals_gan[:, 16:].ravel(), bins=45, range=(0, 2.2), density=True, color="#4a90d9", alpha=0.45, label="PyTorch GAN (T=3,020)")
    ax2[1].set_title("Small Eigenvalue Distribution (Ranks 17–432)")
    ax2[1].set_xlabel("Eigenvalue")
    ax2[1].set_ylabel("Density")
    ax2[1].legend(fontsize=8)
    ax2[1].grid(True, ls=":", alpha=0.5)

    fig2.suptitle("Correlation Matrix Eigenspectrum: Equal-Length Comparison (d = 432, T = 3,020)", fontsize=11.5, fontweight="bold")
    fig2.savefig(output_dir / "fig_c5_eigenspectrum.png", dpi=180)
    plt.close(fig2)
    return c5_df


def run_all_module_c(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    state: FactorModelState,
    generator: PyTorchMarketGenerator,
    output_dir: Path,
    n_paths: int = 100,
    seed: int = 20261209,
) -> dict[str, pd.DataFrame]:
    """Run C1, C2, C4 (33 horizons), and C5 sharing one batch of n_paths synthetic markets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("\n--- [C1] Pre-Modeling Structural Diagnostics (§4.1) ---", flush=True)
    c1_df = run_c1_structural_diagnostics(train_df, state, output_dir)
    print(c1_df.to_string(index=False), flush=True)

    # Simulate n_paths Train-length synthetic markets once, shared across C2, C4, and C5
    print(f"\n--- Simulating {n_paths} PyTorch TCN-GAN markets for C2/C4/C5 ---", flush=True)
    rng = np.random.default_rng(seed + 101)
    syn_list = []
    for start in range(0, n_paths, 10):
        bs = min(10, n_paths - start)
        syn_list.append(generator.simulate_batch(len(train_df), bs, rng))
    syn_is_markets = np.concatenate(syn_list, axis=0)

    print("\n--- [C2] Asset-Level Marginals & Correlation Matrix (§4.2.1 Tables 4-7) ---", flush=True)
    t4_df, t56_df, t7_df = run_c2_marginals_and_corr(
        train_df, test_df, state, generator, output_dir, syn_is_markets, n_paths=n_paths, seed=seed
    )
    print("Table 4 (1-Wasserstein x1e3):\n", t4_df.to_string(index=False), flush=True)
    print("Table 5 & 6 (Asset Tails & Stylized Facts):\n", t56_df.to_string(index=False), flush=True)
    print("Table 7 (Correlation Matrix Distance x1e3):\n", t7_df.to_string(index=False), flush=True)

    print("\n--- [C4] Full 33-Horizon Mean-Reversion Sweep (h=1..65) ---", flush=True)
    c4_df = run_c4_full_33_horizons(train_df, test_df, state, syn_is_markets, output_dir, n_paths=n_paths, seed=seed)
    print(c4_df[c4_df["h"].isin([1, 5, 17, 21, 45, 61])].to_string(index=False), flush=True)

    print("\n--- [C5] Eigenspectrum & Portfolio Optimization TSTR (MinVar / HRP) ---", flush=True)
    c5_df = run_c5_eigenspectrum_and_tstr(
        train_df, test_df, syn_is_markets, output_dir, n_tstr_paths=min(30, n_paths), seed=seed
    )
    print(c5_df.round(3).to_string(index=False), flush=True)
    print(f"\nModule C complete in {time.time() - t0:.1f}s!", flush=True)
    return {"c1": c1_df, "t4": t4_df, "t56": t56_df, "t7": t7_df, "c4": c4_df, "c5": c5_df}
