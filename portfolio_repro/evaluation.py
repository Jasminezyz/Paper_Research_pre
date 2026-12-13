"""Paper Table 8 (Equal-Weighted Portfolio) and Table 9 (Mean-Reversion + Short-Leg + Ablation) evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .factor_model import FactorModelState, compute_acf
from .strategy import TRADING_DAYS, backtest, statistics
from .tcn_gan import PyTorchMarketGenerator, simulate_ablation_real_pcs_iid_residuals

# Paper reported benchmarks (Cetingoz & Lehalle 2025)
PAPER_TABLE8 = {
    "Ann. return (%)": ("19.86 [14.73, 26.19]", 19.90, 5.98),
    "Ann. volatility (%)": ("18.53 [15.19, 22.52]", 18.50, 17.97),
    "Sharpe ratio": ("1.09 [0.70, 1.61]", 1.08, 0.33),
    "Skewness": ("-0.45 [-0.95, 0.23]", -0.57, 0.02),
    "Excess kurtosis": ("11.40 [2.33, 30.78]", 15.89, 1.59),
    "Max drawdown (%)": ("29.48 [15.45, 44.09]", 38.00, 19.45),
    "VaR95 daily (%)": ("1.71 [1.39, 2.06]", 1.66, 1.67),
    "VaR95 weekly (%)": ("3.75 [2.96, 4.50]", 3.50, 4.10),
    "VaR95 monthly (%)": ("5.87 [3.75, 8.34]", 5.52, 8.09),
    "VaR99 daily (%)": ("3.32 [2.63, 4.13]", 3.19, 3.06),
    "VaR99 weekly (%)": ("7.10 [5.28, 8.68]", 6.67, 6.64),
    "VaR99 monthly (%)": ("12.90 [7.72, 20.15]", 13.09, 10.39),
    "ES95 daily (%)": ("2.80 [2.23, 3.47]", 2.77, 2.42),
    "ES95 weekly (%)": ("5.90 [4.43, 7.20]", 5.77, 5.78),
    "ES95 monthly (%)": ("10.16 [6.13, 14.73]", 10.54, 9.54),
    "ES99 daily (%)": ("4.75 [3.43, 6.54]", 4.80, 3.47),
    "ES99 weekly (%)": ("9.50 [6.83, 12.71]", 10.25, 8.72),
    "ES99 monthly (%)": ("17.32 [9.81, 27.50]", 21.96, 11.66),
    "Vol clustering score": ("1.26 [0.34, 2.42]", 1.69, 0.43),
    "Leverage effect score": ("0.11 [0.06, 0.19]", 0.15, 0.11),
}

PAPER_TABLE9 = {
    1: {"bb_long": 0.99, "bb_ls": 0.11, "mg_long": 1.09, "mg_ls": 0.38, "is_long": 0.98, "is_ls": 0.08, "oos_long": 0.53, "oos_ls": 0.77},
    5: {"bb_long": 1.09, "bb_ls": 0.70, "mg_long": 1.02, "mg_ls": 0.08, "is_long": 1.15, "is_ls": 0.75, "oos_long": 0.67, "oos_ls": 0.77},
    21: {"bb_long": 1.10, "bb_ls": 0.56, "mg_long": 1.03, "mg_ls": 0.03, "is_long": 1.13, "is_ls": 0.60, "oos_long": 0.64, "oos_ls": 0.45},
    61: {"bb_long": 0.99, "bb_ls": 0.11, "mg_long": 0.98, "mg_ls": -0.29, "is_long": 1.01, "is_ls": 0.20, "oos_long": 0.53, "oos_ls": 0.58},
}


def compute_ew_stats(ret_series: pd.Series, is_oos: bool = False, window_len: int = 63) -> dict[str, float]:
    """Compute exact Section 4.2.2 / Table 8 equal-weighted portfolio statistics."""
    r = ret_series.dropna()
    idx = (1.0 + r).cumprod()
    weekly = idx.pct_change(5).dropna()
    monthly = idx.pct_change(22).dropna()

    ann_ret = float(r.mean() * TRADING_DAYS)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    max_dd = float(((idx.cummax() - idx) / idx.cummax()).max())

    def var_es(s: pd.Series, alpha: float) -> tuple[float, float]:
        q = float(s.quantile(1.0 - alpha))
        tail = s[s < q]
        es = float(-tail.mean()) if len(tail) > 0 else float(-q)
        return float(-q), es

    var95_d, es95_d = var_es(r, 0.95)
    var95_w, es95_w = var_es(weekly, 0.95)
    var95_m, es95_m = var_es(monthly, 0.95)
    var99_d, es99_d = var_es(r, 0.99)
    var99_w, es99_w = var_es(weekly, 0.99)
    var99_m, es99_m = var_es(monthly, 0.99)

    # Finite-sample white-noise null bias subtraction constants verbatim from authors'
    # notebooks/_Section 4.2.2 - Evaluation based on linear combinations.ipynb (T=3020 IS vs T=605 OoS).
    vc_bias = 0.078 if is_oos else 0.017
    le_bias = 0.103 if is_oos else 0.025
    vc_acf = compute_acf(r.to_numpy() ** 2, max_lag=window_len, leverage=False)[1:]
    le_acf = compute_acf(r.to_numpy(), max_lag=window_len, leverage=True)[1:]
    vc_score = max(0.0, float(np.sum(vc_acf ** 2)) - vc_bias)
    le_score = max(0.0, float(np.sum(le_acf ** 2)) - le_bias)

    return {
        "Ann. return (%)": ann_ret * 100.0,
        "Ann. volatility (%)": ann_vol * 100.0,
        "Sharpe ratio": sharpe,
        "Skewness": float(r.skew()),
        "Excess kurtosis": float(r.kurt()),
        "Max drawdown (%)": max_dd * 100.0,
        "VaR95 daily (%)": var95_d * 100.0,
        "VaR95 weekly (%)": var95_w * 100.0,
        "VaR95 monthly (%)": var95_m * 100.0,
        "VaR99 daily (%)": var99_d * 100.0,
        "VaR99 weekly (%)": var99_w * 100.0,
        "VaR99 monthly (%)": var99_m * 100.0,
        "ES95 daily (%)": es95_d * 100.0,
        "ES95 weekly (%)": es95_w * 100.0,
        "ES95 monthly (%)": es95_m * 100.0,
        "ES99 daily (%)": es99_d * 100.0,
        "ES99 weekly (%)": es99_w * 100.0,
        "ES99 monthly (%)": es99_m * 100.0,
        "Vol clustering score": vc_score,
        "Leverage effect score": le_score,
    }


def block_sample_overlapping(returns: pd.DataFrame, rng: np.random.Generator, block: int = 63) -> pd.DataFrame:
    """Overlapping 63-day block bootstrap matching Paper Table 9."""
    n = len(returns)
    full, extra = divmod(n, block)
    starts = rng.integers(0, n - block, size=full)
    rows = (starts[:, None] + np.arange(block)).ravel()
    if extra:
        last_start = rng.integers(0, n - extra)
        rows = np.r_[rows, last_start + np.arange(extra)]
    return pd.DataFrame(returns.to_numpy()[rows], columns=returns.columns, index=returns.index)


def run_full_evaluation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    state: FactorModelState,
    generator: PyTorchMarketGenerator,
    output_dir: Path,
    n_paths: int = 100,
    windows: tuple[int, ...] = (1, 5, 21, 61),
    seed: int = 20261209,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run Table 8, Table 9 + Short-Leg + Real-PCs-Plus-iid-Residuals ablation, and return synthetic factors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    keep = test_df.notna().all()
    trade_train = train_df.loc[:, keep]
    trade_test = test_df.loc[:, keep]

    rng_boot, rng_gan, rng_ablation = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]

    # 1. Simulate n_paths markets from our PyTorch TCN-GAN (batch size 10 matching authors)
    ew_syn_series = []
    syn_factors_list = []
    gan_quality = []
    rev_records = []

    # Historical baselines
    for source, frame in [("train", trade_train), ("test", trade_test)]:
        for h in windows:
            rev_records.append(dict(source=source, path=0, h=h, **statistics(backtest(frame, h))))

    # Overlapping 63-day block bootstrap
    for p in range(n_paths):
        sample = block_sample_overlapping(trade_train, rng_boot, block=63)
        for h in windows:
            rev_records.append(dict(source="bootstrap", path=p, h=h, **statistics(backtest(sample, h))))

    # Causal ablation: Exact real 16 PCs + i.i.d. Student-t residuals
    ablation_markets = simulate_ablation_real_pcs_iid_residuals(state, paths=n_paths, rng=rng_ablation)
    ablation_quality = []
    for p in range(n_paths):
        vals = ablation_markets[p][:, keep.to_numpy()]
        ablation_quality.append(
            dict(
                path=p,
                minimum_return=float(vals.min()),
                at_or_below_minus_one=int((vals <= -1.0).sum()),
            )
        )
        frame = pd.DataFrame(vals, columns=trade_train.columns, index=trade_train.index)
        for h in windows:
            rev_records.append(dict(source="ablation_real_pc_iid_res", path=p, h=h, **statistics(backtest(frame, h))))
    pd.DataFrame(ablation_quality).to_csv(output_dir / "ablation_return_checks.csv", index=False)

    # Our PyTorch TCN-GAN
    for start in range(0, n_paths, 10):
        bs = min(10, n_paths - start)
        markets, factors = generator.simulate_batch(len(train_df), bs, rng_gan, return_factors=True)
        syn_factors_list.append(factors)
        for j in range(bs):
            vals = markets[j][:, keep.to_numpy()]
            gan_quality.append(
                dict(
                    path=start + j,
                    minimum_return=float(vals.min()),
                    at_or_below_minus_one=int((vals <= -1.0).sum()),
                )
            )
            frame = pd.DataFrame(vals, columns=trade_train.columns, index=trade_train.index)
            ew_syn_series.append(frame.mean(axis=1))
            for h in windows:
                rev_records.append(dict(source="pytorch_tcn_gan", path=start + j, h=h, **statistics(backtest(frame, h))))

    syn_factors_all = np.concatenate(syn_factors_list, axis=0)  # (n_paths, n_days, m)
    save_factor_acf_diagnostics(state, syn_factors_all, output_dir / "factor_acf_diagnostics.csv", max_lag=5)
    gan_quality_df = pd.DataFrame(gan_quality)
    gan_quality_df.to_csv(output_dir / "pytorch_gan_return_checks.csv", index=False)

    # 2. Build Table 8 (Equal-Weighted Portfolio)
    ew_train = trade_train.mean(axis=1)
    ew_test = trade_test.mean(axis=1)
    is_stats = compute_ew_stats(ew_train, is_oos=False)
    oos_stats = compute_ew_stats(ew_test, is_oos=True)
    syn_stats_df = pd.DataFrame([compute_ew_stats(s, is_oos=False) for s in ew_syn_series])

    t8_rows = []
    for metric, (paper_mg, paper_is, paper_oos) in PAPER_TABLE8.items():
        m_val = float(syn_stats_df[metric].mean())
        q025 = float(syn_stats_df[metric].quantile(0.025))
        q975 = float(syn_stats_df[metric].quantile(0.975))
        t8_rows.append(
            {
                "Metric": metric,
                "Paper_MG_95CI": paper_mg,
                "PyTorch_GAN_mean": round(m_val, 2),
                "PyTorch_GAN_p025": round(q025, 2),
                "PyTorch_GAN_p975": round(q975, 2),
                "PyTorch_GAN_95CI": f"{m_val:.2f} [{q025:.2f}, {q975:.2f}]",
                "In_Sample": round(is_stats[metric], 2),
                "Paper_IS": paper_is,
                "Out_of_Sample": round(oos_stats[metric], 2),
                "Paper_OoS": paper_oos,
            }
        )
    table8_df = pd.DataFrame(t8_rows)
    table8_df.to_csv(output_dir / "table8_ew_portfolio.csv", index=False)
    plot_ew_diagnostics(ew_train, ew_test, ew_syn_series, output_dir / "fig_ew_portfolio_diagnostics.png")

    # 3. Build Table 9 + Short-Leg + Ablation comparison
    rev_df = pd.DataFrame(rev_records)
    rev_df.to_csv(output_dir / "pytorch_path_metrics.csv", index=False)

    # Load teammate's archived frozen-GAN summary if present for side-by-side comparison
    frozen_leg_path = output_dir / "leg_diagnostics.csv"
    frozen_h5_path = output_dir / "table9_h5.csv"
    frozen_h5 = None
    if frozen_leg_path.exists() and frozen_h5_path.exists():
        fl = pd.read_csv(frozen_leg_path)
        ft = pd.read_csv(frozen_h5_path)
        fl5 = fl[(fl["source"] == "gan") & (fl["h"] == 5)]
        if len(fl5) == 1:
            row_l = fl5.iloc[0]
            ft_map = {r["leg"]: r for _, r in ft[ft["source"] == "gan"].iterrows()}
            frozen_h5 = {
                "source": "authors_frozen_gan",
                "long_sharpe_med": float(ft_map["long"]["sharpe"]),
                "short_sharpe_med": float(ft_map["short"]["sharpe"]),
                "ls_sharpe_med": float(ft_map["long_short"]["sharpe"]),
                "ls_sharpe_p025": float(ft_map["long_short"]["p025"]),
                "ls_sharpe_p975": float(ft_map["long_short"]["p975"]),
                "long_mean_pct": float(row_l["long_mean"] * 100.0),
                "short_mean_pct": float(row_l["short_mean"] * 100.0),
                "ls_mean_pct": float(row_l["long_short_mean"] * 100.0),
                "ls_vol_pct": float(row_l["long_short_vol"] * 100.0),
            }

    h5_rows = []
    for src in ["train", "test", "bootstrap", "ablation_real_pc_iid_res", "pytorch_tcn_gan"]:
        sub = rev_df[(rev_df["source"] == src) & (rev_df["h"] == 5)]
        h5_rows.append(
            {
                "source": src,
                "long_sharpe_med": float(sub["long_sharpe"].median()),
                "short_sharpe_med": float(sub["short_sharpe"].median()),
                "ls_sharpe_med": float(sub["long_short_sharpe"].median()),
                "ls_sharpe_p025": float(sub["long_short_sharpe"].quantile(0.025)) if len(sub) > 1 else np.nan,
                "ls_sharpe_p975": float(sub["long_short_sharpe"].quantile(0.975)) if len(sub) > 1 else np.nan,
                "long_mean_pct": float(sub["long_mean"].mean() * 100.0),
                "short_mean_pct": float(sub["short_mean"].mean() * 100.0),
                "ls_mean_pct": float(sub["long_short_mean"].mean() * 100.0),
                "ls_vol_pct": float(sub["long_short_vol"].mean() * 100.0),
            }
        )
    if frozen_h5 is not None:
        h5_rows.insert(4, frozen_h5)

    table9_h5_df = pd.DataFrame(h5_rows)
    table9_h5_df.to_csv(output_dir / "table9_h5_ablation.csv", index=False)

    # Full multi-horizon summary (h = 1, 5, 21, 61)
    multi_rows = []
    for h in windows:
        row = {"h": h}
        ref = PAPER_TABLE9.get(h, {})
        for k, v in ref.items():
            row[f"paper_{k}"] = v
        for src in ["train", "test", "bootstrap", "ablation_real_pc_iid_res", "pytorch_tcn_gan"]:
            sub = rev_df[(rev_df["source"] == src) & (rev_df["h"] == h)]
            row[f"{src}_long_sharpe"] = round(float(sub["long_sharpe"].median()), 3)
            row[f"{src}_ls_sharpe"] = round(float(sub["long_short_sharpe"].median()), 3)
        multi_rows.append(row)
    pd.DataFrame(multi_rows).to_csv(output_dir / "table9_multi_horizon.csv", index=False)

    # Impossible return summary JSON
    imp_summary = {
        "pytorch_gan_paths_with_le_minus100": int((gan_quality_df["at_or_below_minus_one"] > 0).sum()),
        "pytorch_gan_total_le_minus100_obs": int(gan_quality_df["at_or_below_minus_one"].sum()),
        "pytorch_gan_min_single_day_return": float(gan_quality_df["minimum_return"].min()),
        "ablation_paths_with_le_minus100": int((pd.DataFrame(ablation_quality)["at_or_below_minus_one"] > 0).sum()),
        "ablation_min_single_day_return": float(pd.DataFrame(ablation_quality)["minimum_return"].min()),
    }
    (output_dir / "impossible_returns_summary.json").write_text(json.dumps(imp_summary, indent=2))

    plot_reversal_ablation(table9_h5_df, rev_df, output_dir / "fig_reversal_ablation.png")
    return table8_df, table9_h5_df, syn_factors_all


def save_factor_acf_diagnostics(
    state: FactorModelState,
    syn_factors_all: np.ndarray,
    out_path: Path,
    max_lag: int = 5,
) -> pd.DataFrame:
    """Log lag 1..max_lag linear autocorrelations of real vs. synthetic factors by Ward cluster."""
    rows = []
    for cid, idxs in sorted(state.clusters.items()):
        real_acfs = np.array([compute_acf(state.scaled_factors[:, k], max_lag=max_lag, leverage=False)[1:] for k in idxs])
        syn_acfs = np.array(
            [
                compute_acf(syn_factors_all[p, :, k], max_lag=max_lag, leverage=False)[1:]
                for p in range(syn_factors_all.shape[0])
                for k in idxs
            ]
        )
        row: dict[str, float | int] = {"cluster": cid, "n_factors": len(idxs)}
        for lag in range(1, max_lag + 1):
            row[f"real_acf_lag{lag}"] = round(float(real_acfs[:, lag - 1].mean()), 4)
            row[f"syn_acf_lag{lag}"] = round(float(syn_acfs[:, lag - 1].mean()), 4)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def plot_ew_diagnostics(
    ew_train: pd.Series,
    ew_test: pd.Series,
    ew_syn_list: list[pd.Series],
    out_path: Path,
    window_len: int = 63,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    syn_df = pd.concat(ew_syn_list, axis=1)
    syn_cum = (1.0 + syn_df).cumprod()
    train_cum = (1.0 + ew_train).cumprod()

    train_vc = compute_acf(ew_train.to_numpy() ** 2, max_lag=window_len, leverage=False)[1:]
    test_vc = compute_acf(ew_test.to_numpy() ** 2, max_lag=window_len, leverage=False)[1:]
    syn_vcs = np.array([compute_acf(s.to_numpy() ** 2, max_lag=window_len, leverage=False)[1:] for s in ew_syn_list])

    train_le = compute_acf(ew_train.to_numpy(), max_lag=window_len, leverage=True)[1:]
    test_le = compute_acf(ew_test.to_numpy(), max_lag=window_len, leverage=True)[1:]
    syn_les = np.array([compute_acf(s.to_numpy(), max_lag=window_len, leverage=True)[1:] for s in ew_syn_list])

    lags = np.arange(1, window_len + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")

    # Panel 1: Cumulative return fan (Fig 12 left)
    axes[0].plot(syn_cum.index, syn_cum.values, color="#4a90d9", alpha=0.12, lw=0.6)
    axes[0].plot(syn_cum.index, syn_cum.median(axis=1), color="#1b5ea8", lw=1.6, label="PyTorch GAN (median)")
    axes[0].plot(train_cum.index, train_cum.values, color="black", lw=1.5, ls="--", label="Historical Train")
    axes[0].set_yscale("log")
    axes[0].set_title("EW Portfolio Cumulative Return")
    axes[0].set_ylabel("Wealth Index (log scale)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, ls=":", alpha=0.5)

    # Panel 2: Volatility clustering (Fig 13 left)
    axes[1].fill_between(
        lags,
        np.quantile(syn_vcs, 0.025, axis=0),
        np.quantile(syn_vcs, 0.975, axis=0),
        color="#4a90d9",
        alpha=0.22,
        label="PyTorch GAN 95% band",
    )
    axes[1].plot(lags, syn_vcs.mean(axis=0), color="#1b5ea8", lw=1.5, label="PyTorch GAN mean")
    axes[1].scatter(lags, train_vc, facecolors="none", edgecolors="black", s=16, lw=1.1, label="In-sample")
    axes[1].scatter(lags, test_vc, facecolors="none", edgecolors="#d1495b", s=14, lw=0.8, label="Out-of-sample")
    axes[1].set_title(r"EW Volatility Clustering $\rho_{(x^2,x^2)}(\tau)$")
    axes[1].set_xlabel(r"Lag $\tau$ (days)")
    axes[1].set_ylabel("Autocorrelation")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, ls=":", alpha=0.5)

    # Panel 3: Leverage effect (Fig 13 right)
    axes[2].fill_between(
        lags,
        np.quantile(syn_les, 0.025, axis=0),
        np.quantile(syn_les, 0.975, axis=0),
        color="#4a90d9",
        alpha=0.22,
        label="PyTorch GAN 95% band",
    )
    axes[2].plot(lags, syn_les.mean(axis=0), color="#1b5ea8", lw=1.5, label="PyTorch GAN mean")
    axes[2].scatter(lags, train_le, facecolors="none", edgecolors="black", s=16, lw=1.1, label="In-sample")
    axes[2].scatter(lags, test_le, facecolors="none", edgecolors="#d1495b", s=14, lw=0.8, label="Out-of-sample")
    axes[2].axhline(0, color="gray", lw=0.7)
    axes[2].set_title(r"EW Leverage Effect $\rho_{(x,x^2)}(\tau)$")
    axes[2].set_xlabel(r"Lag $\tau$ (days)")
    axes[2].set_ylabel("Cross-correlation")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Section 4.2.2 Reproduction: Equal-Weighted Portfolio (PyTorch TCN-GAN vs Real)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_reversal_ablation(h5_df: pd.DataFrame, rev_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_map = {
        "train": "Real\nTrain",
        "test": "Real\nTest",
        "bootstrap": "Block\nBoot.",
        "ablation_real_pc_iid_res": "Ablation:\nReal PC+\ni.i.d. t",
        "authors_frozen_gan": "Authors'\nFrozen\nGAN",
        "pytorch_tcn_gan": "Our\nPyTorch\nTCN-GAN",
    }
    colors = {
        "train": "#2b4c7e",
        "test": "#567ebb",
        "bootstrap": "#e8a04d",
        "ablation_real_pc_iid_res": "#d1495b",
        "authors_frozen_gan": "#8b638d",
        "pytorch_tcn_gan": "#2e8b57",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), layout="constrained")
    xs = np.arange(len(h5_df))
    labels = [label_map.get(s, s) for s in h5_df["source"]]
    bar_colors = [colors.get(s, "#666666") for s in h5_df["source"]]

    # Panel 1: Long-Short Sharpe (median + 95% path interval)
    axes[0].bar(xs, h5_df["ls_sharpe_med"], color=bar_colors, alpha=0.9)
    for i, row in h5_df.iterrows():
        if np.isfinite(row["ls_sharpe_p025"]):
            axes[0].vlines(i, row["ls_sharpe_p025"], row["ls_sharpe_p975"], color="#222", lw=1.2)
            axes[0].hlines([row["ls_sharpe_p025"], row["ls_sharpe_p975"]], i - 0.12, i + 0.12, color="#222", lw=1.2)
    axes[0].axhline(0, color="#444", lw=0.8)
    axes[0].set_title("5-Day Long–Short Sharpe\n(Median & 95% Path Interval)")
    axes[0].set_ylabel("Annualized Sharpe")
    axes[0].set_xticks(xs, labels, fontsize=8)
    axes[0].grid(True, axis="y", ls=":", alpha=0.5)

    # Panel 2: Long-Only vs Short-Only Annualized Return Decomposition
    w = 0.36
    axes[1].bar(xs - w / 2, h5_df["long_mean_pct"], width=w, color="#2e8b57", alpha=0.85, label="Long leg")
    axes[1].bar(xs + w / 2, h5_df["short_mean_pct"], width=w, color="#c0392b", alpha=0.85, label="Short leg (signed)")
    axes[1].axhline(0, color="#444", lw=0.8)
    axes[1].set_title("5-Day Return Attribution\n(Long vs Signed Short Leg)")
    axes[1].set_ylabel("Mean Annualized Return (%)")
    axes[1].set_xticks(xs, labels, fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", ls=":", alpha=0.5)

    # Panel 3: Multi-horizon Long-Short Sharpe profile (h = 1, 5, 21, 61)
    horizons = sorted(rev_df["h"].unique())
    for src, style, mk in [
        ("train", "-", "o"),
        ("test", "--", "s"),
        ("bootstrap", ":", "^"),
        ("ablation_real_pc_iid_res", "-.", "D"),
        ("pytorch_tcn_gan", "-", "P"),
    ]:
        sub = rev_df[rev_df["source"] == src]
        meds = [sub[sub["h"] == h]["long_short_sharpe"].median() for h in horizons]
        axes[2].plot(
            horizons,
            meds,
            ls=style,
            marker=mk,
            lw=1.8,
            color=colors[src],
            label=label_map[src].replace("\n", " "),
        )
    axes[2].axhline(0, color="#444", lw=0.8)
    axes[2].set_title("Long–Short Sharpe Across Look-Back h")
    axes[2].set_xlabel("Look-back window h (days)")
    axes[2].set_ylabel("Median Annualized Sharpe")
    axes[2].set_xticks(horizons)
    axes[2].legend(fontsize=7.5, loc="best")
    axes[2].grid(True, ls=":", alpha=0.5)

    fig.suptitle(
        "Section 5.1 Reproduction & Ablation: L/S Reversion Halves Under PCA+i.i.d. Residuals & Swings Wildly Across GAN Runs",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
