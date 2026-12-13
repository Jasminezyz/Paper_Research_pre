"""Core empirical critique diagnostics for Cetingoz & Lehalle (2025).

Two lightweight, zero-training diagnostics backing the presentation's Critique section:
1. Static PCA Subspace & Eigenvector Drift (2010–2024): shows PC1 is stable while PC2–PC16
   rotate heavily and out-of-sample variance explained by frozen P_train decays.
2. Independent Factor Co-Volatility & Non-i.i.d. Residual Test: shows real factors exhibit
   strong crisis volatility co-movement (Corr(F_i^2, F_j^2)) missing from independently
   sampled GAN factors, and Ljung-Box tests reject i.i.d. residuals for most stocks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from .factor_model import FactorModelState


def _top_m_pca(X: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (top-m eigenvalues, top-m eigenvectors, variance explained ratio)."""
    std = np.clip(X.std(axis=0, ddof=0), 1e-12, None)
    X_std = (X - X.mean(axis=0)) / std
    corr = np.cov(X_std, rowvar=False)
    evals, evecs = np.linalg.eigh(corr)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    if evecs[:, 0].sum() < 0:
        evecs[:, 0] = -evecs[:, 0]
    var_exp = float(evals[:m].sum() / evals.sum())
    return evals[:m], evecs[:, :m], var_exp


def run_critique_diagnostics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    state: FactorModelState,
    syn_factors: np.ndarray,
    output_dir: Path,
) -> dict:
    """Compute Static PCA Drift, Cross-Factor Co-Volatility, and Residual Ljung-Box diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    keep = test_df.notna().all()
    full_df = pd.concat([train_df.loc[:, keep], test_df.loc[:, keep]], axis=0)
    m = state.n_factors

    # Recompute frozen training PCA on the common 432-stock universe for exact consistency
    train_432 = train_df.loc[:, keep].to_numpy(dtype=np.float64)
    _, P_train, train_var_exp = _top_m_pca(train_432, m)

    # --- 1A. Rolling 3-year window subspace drift (step = 63 trading days ~ quarterly) ---
    win_len = 756
    step = 63
    X_full = full_df.to_numpy(dtype=np.float64)
    dates_full = full_df.index

    drift_rows = []
    for end in range(win_len, len(X_full) + 1, step):
        X_w = X_full[end - win_len : end]
        _, P_w, local_ve = _top_m_pca(X_w, m)
        # Subspace overlap = mean over i=1..m of per-factor projection energy ||P_train^T P_{w,:,i}||_2^2 in [0, 1]
        M_sq = (P_w.T @ P_train) ** 2
        per_factor_subspace = M_sq.sum(axis=1)  # (m,)
        overlap = float(per_factor_subspace.mean())
        overlap_se = float(per_factor_subspace.std(ddof=1) / np.sqrt(m))
        pc1_cos = float(abs(np.dot(P_w[:, 0], P_train[:, 0])))
        pc2_m_vals = np.array([abs(np.dot(P_w[:, k], P_train[:, k])) for k in range(1, m)], dtype=np.float64)
        pc2_m_cos = float(pc2_m_vals.mean())
        pc2_m_se = float(pc2_m_vals.std(ddof=1) / np.sqrt(m - 1))
        drift_rows.append(
            {
                "window_end": dates_full[end - 1],
                "subspace_overlap": overlap,
                "subspace_overlap_se": overlap_se,
                "pc1_cosine": pc1_cos,
                "pc2_to_m_mean_cosine": pc2_m_cos,
                "pc2_to_m_se": pc2_m_se,
                "local_var_explained": local_ve,
            }
        )
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(output_dir / "critique_pca_rolling_drift.csv", index=False)

    # --- 1B. Non-overlapping period variance explained: Frozen P_train vs Local PCA ---
    periods = [
        ("2010–2013", "2010-01-01", "2013-12-31"),
        ("2014–2017", "2014-01-01", "2017-12-31"),
        ("2018–2021", "2018-01-01", "2021-12-31"),
        ("2022–2024\n(OoS)", "2022-01-01", "2024-06-30"),
    ]
    period_rows = []
    for label, start, end in periods:
        sub = full_df.loc[start:end].to_numpy(dtype=np.float64)
        std = np.clip(sub.std(axis=0, ddof=0), 1e-12, None)
        sub_std = (sub - sub.mean(axis=0)) / std
        corr_sub = np.cov(sub_std, rowvar=False)
        total_var = float(np.trace(corr_sub))
        frozen_var = float(np.trace(P_train.T @ corr_sub @ P_train)) / total_var
        _, _, local_var = _top_m_pca(sub, m)
        period_rows.append(
            {
                "period": label.replace("\n", " "),
                "period_label": label,
                "n_days": len(sub),
                "frozen_P_train_ve": frozen_var,
                "local_pca_ve": local_var,
                "gap_pp": (local_var - frozen_var) * 100.0,
            }
        )
    period_df = pd.DataFrame(period_rows)
    period_df.to_csv(output_dir / "critique_pca_period_variance.csv", index=False)
    plot_pca_drift(drift_df, period_df, output_dir / "fig_critique_pca_drift.png")

    # --- 2A. Cross-Factor Squared-Return Correlation Corr(F_i^2, F_j^2) ---
    real_f = state.scaled_factors  # (n_days, m)
    real_covol = np.corrcoef((real_f ** 2).T)

    # Average Corr(F_i^2, F_j^2) across simulated paths
    syn_covols = np.array([np.corrcoef((syn_factors[p] ** 2).T) for p in range(len(syn_factors))])
    syn_covol_mean = syn_covols.mean(axis=0)

    off_idx = np.triu_indices(m, k=1)
    real_off_mean = float(real_covol[off_idx].mean())
    syn_off_mean = float(syn_covol_mean[off_idx].mean())

    # Crisis co-exceedance: daily fraction of days where >= 3 PCs simultaneously breach |F_k| > 2 sigma
    real_co_2s = float(np.mean((np.abs(real_f) > 2.0).sum(axis=1) >= 3))
    syn_co_2s = float(np.mean([(np.abs(syn_factors[p]) > 2.0).sum(axis=1) >= 3 for p in range(len(syn_factors))]))
    real_co_3s = float(np.mean((np.abs(real_f) > 3.0).sum(axis=1) >= 2))
    syn_co_3s = float(np.mean([(np.abs(syn_factors[p]) > 3.0).sum(axis=1) >= 2 for p in range(len(syn_factors))]))

    # --- 2B. Ljung-Box test on squared residuals Z_{i,t}^2 across all stocks ---
    Z = state.residuals
    lb_p5 = np.empty(Z.shape[1], dtype=np.float64)
    lb_p10 = np.empty(Z.shape[1], dtype=np.float64)
    for j in range(Z.shape[1]):
        res_lb = acorr_ljungbox(Z[:, j] ** 2, lags=[5, 10], return_df=True)
        lb_p5[j] = float(res_lb.loc[5, "lb_pvalue"])
        lb_p10[j] = float(res_lb.loc[10, "lb_pvalue"])

    reject_5_005 = float(np.mean(lb_p5 < 0.05) * 100.0)
    reject_10_005 = float(np.mean(lb_p10 < 0.05) * 100.0)
    reject_10_001 = float(np.mean(lb_p10 < 0.01) * 100.0)

    plot_covol_and_ljungbox(
        real_covol,
        syn_covol_mean,
        real_off_mean,
        syn_off_mean,
        lb_p10,
        reject_10_005,
        output_dir / "fig_critique_factor_covol_and_residuals.png",
    )

    summary = {
        "pca_train_var_explained": round(train_var_exp, 4),
        "pca_oos_frozen_var_explained": round(float(period_df.iloc[-1]["frozen_P_train_ve"]), 4),
        "pca_oos_local_var_explained": round(float(period_df.iloc[-1]["local_pca_ve"]), 4),
        "pca_oos_gap_pp": round(float(period_df.iloc[-1]["gap_pp"]), 2),
        "rolling_last_subspace_overlap": round(float(drift_df["subspace_overlap"].iloc[-1]), 4),
        "rolling_last_pc1_cosine": round(float(drift_df["pc1_cosine"].iloc[-1]), 4),
        "rolling_last_pc2_to_16_mean_cosine": round(float(drift_df["pc2_to_m_mean_cosine"].iloc[-1]), 4),
        "real_factor_covol_offdiag_mean": round(real_off_mean, 4),
        "syn_factor_covol_offdiag_mean": round(syn_off_mean, 4),
        "real_crisis_coexceed_ge3_2sigma_pct": round(real_co_2s * 100.0, 2),
        "syn_crisis_coexceed_ge3_2sigma_pct": round(syn_co_2s * 100.0, 2),
        "real_crisis_coexceed_ge2_3sigma_pct": round(real_co_3s * 100.0, 2),
        "syn_crisis_coexceed_ge2_3sigma_pct": round(syn_co_3s * 100.0, 2),
        "ljungbox_lag5_reject_p005_pct": round(reject_5_005, 1),
        "ljungbox_lag10_reject_p005_pct": round(reject_10_005, 1),
        "ljungbox_lag10_reject_p001_pct": round(reject_10_001, 1),
    }
    (output_dir / "critique_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot_pca_drift(drift_df: pd.DataFrame, period_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")

    # Left: Rolling 3-year eigenvector & subspace drift (with +-1 SE bands across factors)
    dates = pd.to_datetime(drift_df["window_end"])
    axes[0].plot(dates, drift_df["pc1_cosine"], color="#1f77b4", lw=2.0, label="PC1 Cosine Similarity (single vector)")
    if "subspace_overlap_se" in drift_df.columns:
        axes[0].fill_between(
            dates,
            np.clip(drift_df["subspace_overlap"] - drift_df["subspace_overlap_se"], 0.0, 1.0),
            np.clip(drift_df["subspace_overlap"] + drift_df["subspace_overlap_se"], 0.0, 1.0),
            color="#2e8b57",
            alpha=0.18,
        )
    axes[0].plot(dates, drift_df["subspace_overlap"], color="#2e8b57", lw=2.0, ls="--", label="16D Subspace Overlap (mean ± 1 SE)")
    if "pc2_to_m_se" in drift_df.columns:
        axes[0].fill_between(
            dates,
            np.clip(drift_df["pc2_to_m_mean_cosine"] - drift_df["pc2_to_m_se"], 0.0, 1.0),
            np.clip(drift_df["pc2_to_m_mean_cosine"] + drift_df["pc2_to_m_se"], 0.0, 1.0),
            color="#d1495b",
            alpha=0.18,
        )
    axes[0].plot(dates, drift_df["pc2_to_m_mean_cosine"], color="#d1495b", lw=2.0, ls="-.", label="PC2–PC16 Index Cosine (mean ± 1 SE)")
    axes[0].axvline(pd.Timestamp("2022-01-03"), color="black", ls=":", lw=1.2, label="OoS Split (2022)")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Rolling 3-Year PCA Drift vs Frozen 2010–2021 Loadings")
    axes[0].set_ylabel("432-Stock Loading Alignment (1.0 = identical)")
    axes[0].set_xlabel("3-Year Window End Date")
    axes[0].legend(fontsize=7.6, loc="lower left")
    axes[0].grid(True, ls=":", alpha=0.5)

    # Right: Non-overlapping period variance explained decay
    x = np.arange(len(period_df))
    axes[1].plot(x, period_df["local_pca_ve"] * 100.0, marker="o", lw=2.0, color="#1f77b4", label="Local Period PCA (top 16)")
    axes[1].plot(x, period_df["frozen_P_train_ve"] * 100.0, marker="s", lw=2.0, color="#d1495b", ls="--", label="Frozen Train PCA (2010–2021)")
    axes[1].fill_between(
        x,
        period_df["frozen_P_train_ve"] * 100.0,
        period_df["local_pca_ve"] * 100.0,
        color="#d1495b",
        alpha=0.15,
        label="Static-Projection Variance Loss",
    )
    for i, row in period_df.iterrows():
        axes[1].annotate(
            f"-{row['gap_pp']:.1f} pp",
            (i, row["frozen_P_train_ve"] * 100.0 - 2.3),
            ha="center",
            fontsize=8.5,
            color="#9e2a2b",
            fontweight="bold",
        )
    axes[1].set_xticks(x, period_df["period_label"])
    axes[1].set_ylabel("Variance Explained (%)")
    axes[1].set_title("16-Factor Variance Explained Across Regimes")
    axes[1].set_ylim(38, 72)
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Static PCA Loadings Drift Outside PC1 & Across Regimes (d = 432 Stocks)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_covol_and_ljungbox(
    real_covol: np.ndarray,
    syn_covol: np.ndarray,
    real_off: float,
    syn_off: float,
    lb_p10: np.ndarray,
    reject_pct: float,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout="constrained")

    # Mask diagonal for cleaner visual comparison of off-diagonal co-volatility
    real_disp = real_covol.copy()
    syn_disp = syn_covol.copy()
    np.fill_diagonal(real_disp, np.nan)
    np.fill_diagonal(syn_disp, np.nan)
    vmax = max(0.55, float(np.nanmax(real_disp)))
    # Anchor white strictly at 0.0 so zero co-volatility never appears blue
    norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=vmax)
    syn_off_disp = 0.0 if abs(syn_off) < 5e-4 else syn_off
    ticks = [0, 3, 7, 11, 15]
    tick_labels = ["1", "4", "8", "12", "16"]

    im0 = axes[0].imshow(real_disp, cmap="RdBu_r", norm=norm)
    axes[0].set_title(f"Real Market: Corr($F_i^2, F_j^2$)\nMean off-diag = {real_off:.3f}")
    axes[0].set_xlabel("PC Index")
    axes[0].set_ylabel("PC Index")
    axes[0].set_xticks(ticks, tick_labels)
    axes[0].set_yticks(ticks, tick_labels)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(syn_disp, cmap="RdBu_r", norm=norm)
    axes[1].set_title(f"Synthetic GAN: Corr($F_i^2, F_j^2$)\nMean off-diag = {syn_off_disp:.3f} (Indep. Sampling)")
    axes[1].set_xlabel("PC Index")
    axes[1].set_ylabel("PC Index")
    axes[1].set_xticks(ticks, tick_labels)
    axes[1].set_yticks(ticks, tick_labels)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].hist(lb_p10, bins=25, range=(0, 1), color="#33658a", edgecolor="white", alpha=0.85)
    axes[2].axvline(0.05, color="#d1495b", ls="--", lw=1.6, label=f"p = 0.05 ({reject_pct:.1f}% reject i.i.d.)")
    axes[2].set_title("Ljung-Box Test on Squared Residuals $Z_{i,t}^2$\n(Lag 10, All 433 Stocks)")
    axes[2].set_xlabel("p-value")
    axes[2].set_ylabel("Number of Stocks")
    axes[2].legend(fontsize=8.5, loc="upper right")
    axes[2].grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Critique 2: Independent Factor Sampling Loses Crisis Co-Volatility & Residuals Are Not i.i.d.",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
