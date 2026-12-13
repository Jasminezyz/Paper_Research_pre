"""PCA factor extraction, Marchenko-Pastur cutoff, Ward clustering, and Student-t residual MLE.

Clean-room implementation of Section 3.2.1, 3.2.3, and 3.2.4 of:
Cetingoz & Lehalle (2025), "Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance".
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler


def compute_acf(x: np.ndarray, max_lag: int = 63, leverage: bool = False) -> np.ndarray:
    """Compute autocorrelation rho_{(x, x)}(tau) or leverage rho_{(x, x^2)}(tau) for tau = 0..max_lag."""
    x = np.asarray(x, dtype=np.float64)
    x_c = x - x.mean()
    acorr = np.empty(max_lag + 1, dtype=np.float64)
    if leverage:
        y = x ** 2
        y_c = y - y.mean()
        denom0 = np.sqrt(np.dot(y_c, y_c) * np.dot(x_c, x_c))
        acorr[0] = np.dot(y_c, x_c) / denom0 if denom0 > 0 else 0.0
        for lag in range(1, max_lag + 1):
            a = y_c[lag:]
            b = x_c[:-lag]
            denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
            acorr[lag] = np.dot(a, b) / denom if denom > 0 else 0.0
    else:
        acorr[0] = 1.0
        for lag in range(1, max_lag + 1):
            a = x_c[lag:]
            b = x_c[:-lag]
            denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
            acorr[lag] = np.dot(a, b) / denom if denom > 0 else 0.0
    return acorr


def volatility_clustering_score(x: np.ndarray, max_lag: int = 63) -> float:
    """Eq. (18) volatility clustering score: sum_{tau=1}^{L} rho_{(x^2, x^2)}(tau)^2."""
    acf_sq = compute_acf(np.asarray(x, dtype=np.float64) ** 2, max_lag=max_lag, leverage=False)[1:]
    return float(np.sum(acf_sq ** 2))


def leverage_effect_score(x: np.ndarray, max_lag: int = 63, signed: bool = True) -> float:
    """Eq. (18) & Footnote 22 leverage effect score over lags 1..max_lag."""
    acf_lev = compute_acf(np.asarray(x, dtype=np.float64), max_lag=max_lag, leverage=True)[1:]
    score = float(np.sum(acf_lev ** 2))
    if signed:
        # Footnote 22: adjust sign based on the linear slope of the leverage curve
        # (a negative leverage curve starts negative at lag 1 and slopes upward toward 0, so sign = -sign(slope))
        lags = np.arange(1, max_lag + 1, dtype=np.float64)
        slope = float(np.polyfit(lags, acf_lev, 1)[0])
        if slope != 0.0:
            score *= -float(np.sign(slope))
    return score


@dataclass
class FactorModelState:
    """Fitted parameters of the PCA + Ward clustering + Student-t residual model."""

    columns: list[str]
    n_samples: int
    n_assets: int
    q_ratio: float
    lambda_plus: float
    n_factors: int
    explained_variance_ratio: float
    mean: np.ndarray                 # (d,)
    std_pop: np.ndarray              # (d,) ddof=0 used for standardization
    std_sample: np.ndarray           # (d,) ddof=1 used for final rescaling
    eigenvalues: np.ndarray          # (d,)
    eigenvectors: np.ndarray         # (d, d)
    scaled_factors: np.ndarray       # (n, m) unit-variance factors F / sqrt(lambda)
    residuals: np.ndarray            # (n, d) standardized residuals Z
    cluster_features: pd.DataFrame   # (m, 5) features used for Ward clustering
    clusters: dict[int, list[int]]   # cluster_id (1..3) -> sorted 0-based factor indices
    residual_df: np.ndarray          # (d,) Student-t degrees of freedom
    residual_loc: np.ndarray         # (d,) Student-t location
    residual_scale: np.ndarray       # (d,) Student-t scale

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "FactorModelState":
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_factor_model(
    returns_df: pd.DataFrame,
    n_clusters: int = 3,
    acf_window: int = 63,
) -> FactorModelState:
    """Fit PCA, Marchenko-Pastur cutoff, Ward factor clustering, and per-asset Student-t MLE.

    Note on paper typo (Sec 3.2.3 & Eq. 16):
    The paper text writes F_bar = (1/lambda_k) * F and rescales by lambda_k,
    whereas Var(F_k) = lambda_k so unit variance requires dividing/multiplying by sqrt(lambda_k)
    (consistent with the authors' code in market_generator.py).
    """
    X = returns_df.to_numpy(dtype=np.float64)
    n_samples, n_assets = X.shape

    mu_hat = X.mean(axis=0)
    sigma_pop = X.std(axis=0, ddof=0)
    sigma_sample = X.std(axis=0, ddof=1)
    X_tilde = (X - mu_hat) / sigma_pop

    corr_mat = np.cov(X_tilde, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(corr_mat)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Deterministic eigenvector sign convention:
    # Make PC1 (market mode) positively loaded so positive PC1 = market rally.
    if eigenvectors[:, 0].sum() < 0:
        eigenvectors[:, 0] = -eigenvectors[:, 0]
    # For remaining eigenvectors, fix largest-magnitude entry to be positive for reproducibility.
    for k in range(1, n_assets):
        idx = int(np.argmax(np.abs(eigenvectors[:, k])))
        if eigenvectors[idx, k] < 0:
            eigenvectors[:, k] = -eigenvectors[:, k]

    q_ratio = n_samples / n_assets
    lambda_plus = (1.0 + np.sqrt(1.0 / q_ratio)) ** 2
    m = int(np.sum(eigenvalues > lambda_plus))
    explained_var = float(eigenvalues[:m].sum() / eigenvalues.sum())

    loadings = eigenvectors[:, :m]
    factors = X_tilde @ loadings
    # Unit-variance scaled factors: divide by sqrt(lambda_k) (fixing paper Eq. 16 typo)
    scaled_factors = factors / np.sqrt(eigenvalues[:m])
    residuals = X_tilde - factors @ loadings.T

    # 5-feature Ward clustering (Section 3.2.3 & Section 4.1)
    feat_rows = []
    for k in range(m):
        fk = scaled_factors[:, k]
        feat_rows.append(
            {
                "pc": k + 1,
                "eigenvalue": float(eigenvalues[k]),
                "skewness": float(stats.skew(fk, bias=False)),
                "excess_kurtosis": float(stats.kurtosis(fk, fisher=True, bias=False)),
                "vol_clustering": volatility_clustering_score(fk, max_lag=acf_window),
                "leverage_effect": leverage_effect_score(fk, max_lag=acf_window, signed=False),
            }
        )
    feat_df = pd.DataFrame(feat_rows).set_index("pc")
    X_feat = StandardScaler().fit_transform(feat_df.to_numpy(dtype=np.float64))
    raw_labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_feat)

    # Order clusters canonically to match paper Table 12:
    # Cluster 1 = cluster containing PC1 (index 0); remaining clusters sorted by descending size.
    grouped: dict[int, list[int]] = {}
    for idx, lbl in enumerate(raw_labels):
        grouped.setdefault(int(lbl), []).append(idx)

    pc1_label = int(raw_labels[0])
    other_groups = sorted(
        [sorted(v) for k, v in grouped.items() if k != pc1_label],
        key=lambda grp: (-len(grp), grp[0]),
    )
    clusters: dict[int, list[int]] = {1: sorted(grouped[pc1_label])}
    for cid, grp in enumerate(other_groups, start=2):
        clusters[cid] = grp

    feat_df["cluster"] = 0
    for cid, idxs in clusters.items():
        for idx in idxs:
            feat_df.loc[idx + 1, "cluster"] = cid

    # Per-asset univariate Student-t MLE on standardized residuals Z (Section 3.2.4, p=1)
    res_df_arr = np.empty(n_assets, dtype=np.float64)
    res_loc_arr = np.empty(n_assets, dtype=np.float64)
    res_scale_arr = np.empty(n_assets, dtype=np.float64)
    for j in range(n_assets):
        df_j, loc_j, scale_j = stats.t.fit(residuals[:, j])
        res_df_arr[j] = df_j
        res_loc_arr[j] = loc_j
        res_scale_arr[j] = scale_j

    return FactorModelState(
        columns=list(returns_df.columns),
        n_samples=n_samples,
        n_assets=n_assets,
        q_ratio=q_ratio,
        lambda_plus=lambda_plus,
        n_factors=m,
        explained_variance_ratio=explained_var,
        mean=mu_hat,
        std_pop=sigma_pop,
        std_sample=sigma_sample,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        scaled_factors=scaled_factors,
        residuals=residuals,
        cluster_features=feat_df,
        clusters=clusters,
        residual_df=res_df_arr,
        residual_loc=res_loc_arr,
        residual_scale=res_scale_arr,
    )


def summarize_factor_model(state: FactorModelState, output_dir: Path) -> dict:
    """Save factor clustering table and summary JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    state.cluster_features.to_csv(output_dir / "factor_clusters.csv")
    summary = {
        "n_samples": state.n_samples,
        "n_assets": state.n_assets,
        "q_ratio": round(float(state.q_ratio), 4),
        "lambda_plus": round(float(state.lambda_plus), 4),
        "n_factors": state.n_factors,
        "explained_variance_ratio": round(state.explained_variance_ratio, 5),
        "clusters_1based": {str(k): [i + 1 for i in v] for k, v in state.clusters.items()},
        "median_residual_df": round(float(np.median(state.residual_df)), 3),
        "min_residual_df": round(float(np.min(state.residual_df)), 3),
    }
    (output_dir / "factor_model_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
