"""Single reproducible entry point for our PyTorch reproduction and critique of
Cetingoz & Lehalle (2025), 'Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance'.

Stages:
  1. Factor Model (Sec 3.2.1 / 3.2.3 / 3.2.4): PCA, Marchenko-Pastur cutoff, Ward 3-clustering, Student-t MLE.
  2. Toy MLP WGAN (Sec 2.2 / Fig 2): Covariance vs HRP vs MinVar paradox (fixing authors' 90%/100% Subset bug).
  3. 1D Dilated Causal TCN-GANs (Sec 3.2.2): PyTorch training of 3 cluster generators from scratch.
  4. Evaluation (Table 8, Table 9 + Short-Leg + Real-PCs-Plus-i.i.d.-Residuals Ablation + <=-100% check).
  5. Extended Module C Evaluation (C1 §4.1 stylized facts, C2 Tables 4–7, C4 33 horizons, C5 eigenspectrum & TSTR).
  6. Core Empirical Critique (Static PCA Drift + 16x16 Cross-Factor Co-Volatility + Residual Ljung-Box).
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "portfolio-repro-mpl"))

from portfolio_repro.critique import run_critique_diagnostics
from portfolio_repro.eval_module_c import run_all_module_c
from portfolio_repro.evaluation import run_full_evaluation
from portfolio_repro.factor_model import FactorModelState, fit_factor_model, summarize_factor_model
from portfolio_repro.tcn_gan import (
    PyTorchMarketGenerator,
    load_cluster_generators,
    plot_tcn_training_logs,
    train_cluster_tcn_gan,
)
from portfolio_repro.wgan_toy import run_sec22_wgan


def resolve_data_dir(requested: Path) -> Path:
    if (requested / "returns_df.csv").exists() and (requested / "test_data.csv").exists():
        return requested
    fallback = Path(__file__).resolve().parent.parent / "synthetic_data_for_portfolios" / "data"
    if (fallback / "returns_df.csv").exists() and (fallback / "test_data.csv").exists():
        print(f"Note: '{requested}' not found; using sibling reference data at '{fallback}'.", flush=True)
        return fallback
    raise FileNotFoundError(
        f"Data directory '{requested}' missing returns_df.csv / test_data.csv. "
        "Run `sh fetch_data.sh` first."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".reference/data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--paths", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--wgan-epochs", type=int, default=500)
    parser.add_argument("--tcn-steps-c1", type=int, default=8000, help="Steps for Cluster 1 (market/high-VC cluster)")
    parser.add_argument("--tcn-steps-multi", type=int, default=6000, help="Steps for Clusters 2 & 3")
    parser.add_argument("--skip-wgan", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="Reload saved factor state and TCN-GAN checkpoints")
    parser.add_argument("--skip-module-c", action="store_true", help="Skip extended C1/C2/C4-full/C5 diagnostics")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test run (few steps/paths)")
    args = parser.parse_args()

    if args.quick:
        args.wgan_epochs = 20
        args.tcn_steps_c1 = 200
        args.tcn_steps_multi = 200
        args.paths = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}", flush=True)

    data_dir = resolve_data_dir(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "returns_df.csv", index_col=0, parse_dates=True)
    test_df = pd.read_csv(data_dir / "test_data.csv", index_col=0, parse_dates=True)
    pd.testing.assert_index_equal(train_df.columns, test_df.columns)
    print(f"Loaded Train {train_df.shape} ({train_df.index[0].date()}..{train_df.index[-1].date()}), "
          f"Test {test_df.shape} ({test_df.index[0].date()}..{test_df.index[-1].date()})", flush=True)

    # Stage 1: Factor Model (PCA + MP + Ward Clustering + Student-t Residuals)
    state_path = args.checkpoints / "factor_model_state.pkl"
    if args.skip_train and state_path.exists():
        print("\n=== Stage 1: Loading saved FactorModelState ===", flush=True)
        state = FactorModelState.load(state_path)
    else:
        print("\n=== Stage 1: Fitting PCA + Marchenko-Pastur + Ward Clustering + Student-t MLE ===", flush=True)
        state = fit_factor_model(train_df, n_clusters=3, acf_window=63)
        state.save(state_path)
    fm_summary = summarize_factor_model(state, args.output)
    print("Factor Model Summary:", fm_summary, flush=True)

    # Stage 2: Section 2.2 Toy MLP WGAN (Figure 2 Paradox)
    if not args.skip_wgan:
        print("\n=== Stage 2: Training Section 2.2 Toy MLP WGAN (Figure 2) ===", flush=True)
        run_sec22_wgan(
            returns_df=train_df,
            output_dir=args.output,
            n_epochs=args.wgan_epochs,
            seed=2611,
        )

    # Stage 3: Section 3.2 PyTorch 1D Dilated Causal TCN-GANs
    if args.skip_train:
        print("\n=== Stage 3: Loading saved PyTorch TCN-GAN checkpoints ===", flush=True)
        generators = load_cluster_generators(args.checkpoints, device=device)
    else:
        print("\n=== Stage 3: Training 3 PyTorch 1D Dilated Causal TCN-GANs ===", flush=True)
        generators = {}
        log_every = 100 if args.quick else 500
        for cid in (1, 2, 3):
            ids = state.clusters[cid]
            n_steps = args.tcn_steps_c1 if cid == 1 else args.tcn_steps_multi
            series = state.scaled_factors[:, ids]
            gen, _ = train_cluster_tcn_gan(
                cluster_series=series,
                cluster_id=cid,
                n_steps=n_steps,
                checkpoint_path=args.checkpoints / f"tcn_gan_cluster_{cid}.pt",
                log_path=args.output / f"tcn_train_log_cluster_{cid}.csv",
                log_every=log_every,
                seed=args.seed,
            )
            generators[cid] = gen
        plot_tcn_training_logs(args.output, args.output / "fig_tcn_training_logs.png")

    # Stage 4: Evaluation (Table 8, Table 9 + Short-Leg + Real-PCs-Plus-iid-Residuals Ablation)
    print("\n=== Stage 4: Running Table 8, Table 9 + Ablation Evaluation ===", flush=True)
    market_gen = PyTorchMarketGenerator(state=state, generators=generators, device=device)
    table8_df, table9_h5_df, syn_factors = run_full_evaluation(
        train_df=train_df,
        test_df=test_df,
        state=state,
        generator=market_gen,
        output_dir=args.output,
        n_paths=args.paths,
        windows=(1, 5, 21, 61),
        seed=args.seed,
    )
    print("\n--- Table 8 Headline (Equal-Weighted Portfolio) ---")
    print(table8_df[["Metric", "Paper_MG_95CI", "PyTorch_GAN_95CI", "In_Sample", "Out_of_Sample"]].head(10).to_string(index=False))
    print("\n--- Table 9 Headline (h = 5 Mean-Reversion + Short-Leg + Ablation) ---")
    print(table9_h5_df[["source", "long_sharpe_med", "short_sharpe_med", "ls_sharpe_med", "long_mean_pct", "short_mean_pct", "ls_mean_pct", "ls_vol_pct"]].round(3).to_string(index=False))

    # Stage 5: Extended Module C Evaluation (C1, C2 Tables 4-7, C4 33-horizon boxplots, C5 Eigenspectrum & TSTR)
    if not args.skip_module_c:
        print("\n=== Stage 5: Running Extended Module C Suite (C1, C2, C4-33h, C5) ===", flush=True)
        run_all_module_c(
            train_df=train_df,
            test_df=test_df,
            state=state,
            generator=market_gen,
            output_dir=args.output,
            n_paths=args.paths,
            seed=args.seed,
        )

    # Stage 6: Core Empirical Critique Diagnostics
    print("\n=== Stage 6: Running Core Empirical Critique Diagnostics ===", flush=True)
    critique_summary = run_critique_diagnostics(
        train_df=train_df,
        test_df=test_df,
        state=state,
        syn_factors=syn_factors,
        output_dir=args.output,
    )
    print("Critique Summary:", critique_summary, flush=True)
    print("\nAll stages complete!", flush=True)


if __name__ == "__main__":
    main()
