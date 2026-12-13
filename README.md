# Synthetic Data for Portfolios — PyTorch Reproduction & Empirical Critique

**Group 5 (Generative Adversarial Networks)** · Deep Learning in Finance (Baruch MFE, Fall 2026)

> **Reference Paper**: Adil Rengim Cetingoz and Charles-Albert Lehalle (2025/2026), *"Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance"*, [arXiv:2501.03993v6](https://arxiv.org/abs/2501.03993v6).
> **Authors' Official Repository (reference & data source only)**: [`rengimcetingoz/synthetic_data_for_portfolios`](https://github.com/rengimcetingoz/synthetic_data_for_portfolios)

This repository provides a **clean-room PyTorch implementation** of the core generative models and evaluation mechanisms from Cetingoz & Lehalle (2025), combined with a short-leg return attribution, a causal factor/residual ablation, and empirical critique diagnostics on the S&P 500 daily equity universe (`2010–2024`).

[Presentation slides (PDF)](slides/Group5_Synthetic_Data_for_Portfolios.pdf) · [Beamer source](slides/Group5_Synthetic_Data_for_Portfolios.tex)

---

## 1. Scope: What We Implemented vs. Deliberately Left Out

### Implemented from scratch (PyTorch + NumPy/SciPy)
- **Section 2.2 Toy MLP WGAN (`portfolio_repro/wgan_toy.py`)**: 4-layer MLP WGAN with weight clipping reproducing **Figure 2** (Covariance MSE vs. HRP and Long-Only MinVar weights MSE) on the 2010–2021 `returns_df.csv` training returns (reduced span vs. authors' 2010–2023 `data_SP500stocks.csv` notebook), while **fixing the authors' `Subset` slicing bug** so in-sample targets are strictly computed on the 90% training split.
- **Section 3.2 Factor Decomposition & Residual Calibration (`portfolio_repro/factor_model.py`)**: Standardization, correlation eigendecomposition, Marchenko-Pastur cutoff ($\lambda_+ = 1.90 \Rightarrow m = 16$ factors explaining `58.97%` of variance), 5-feature Ward 3-clustering, and per-asset univariate Student-$t$ MLE ($p=1$ in Eq. 15).
- **Section 3.2 1D Dilated Causal TCN-GAN (`portfolio_repro/tcn_gan.py`)**: Clean-room PyTorch implementation of the 6-block causal dilated TCN (receptive field $s=63$, hidden channels `100`, dilations `(1,1,2,4,8,16)`, Spectral Normalization, PReLU, BatchNorm in Generator only, skip + residual connections; discriminator trained with real/fake `BCEWithLogitsLoss`, generator trained with the standard non-saturating loss $-\mathbb{E}[\log D(G(\epsilon))]$ matching authors' `gan.py`), trained from scratch on CUDA across all 3 factor clusters and reconstructed into 100 synthetic 3,020-day markets.
- **Sections 4.2.2 & 5.1 Evaluation + Attribution + Residual Ablation (`portfolio_repro/evaluation.py`, `portfolio_repro/strategy.py`)**:
  - **Table 8**: Equal-Weighted portfolio risk profile (Ann. return, volatility, Sharpe, skewness, excess kurtosis, MaxDD, daily/weekly/monthly 95%/99% VaR & ES, plus volatility clustering & leverage scores using the authors' verbatim finite-sample null bias subtraction constants `0.017/0.078` and `0.025/0.103` from `notebooks/_Section 4.2.2 - Evaluation based on linear combinations.ipynb`).
  - **Table 9**: Multi-horizon ($h \in \{1, 5, 21, 61\}$) cross-sectional mean-reversion strategy with **separate signed short-leg attribution**, **63-day block bootstrap**, side-by-side comparison against the **authors' archived frozen TF GAN** outputs (`results/table9_h5.csv`, `results/leg_diagnostics.csv`), and a **residual ablation (`Real 16 PCs + i.i.d. Student-t residuals`)** isolating residual modeling with zero GAN error.
- **Core Empirical Critique (`portfolio_repro/critique.py`)**:
  - Rolling 3-year **Static PCA eigenvector & subspace drift** + Train-to-OoS variance-explained decay.
  - $16 \times 16$ **cross-factor co-volatility** $\mathrm{Corr}(F_i^2, F_j^2)$ & multi-factor crisis co-exceedances (Real vs. Synthetic).
  - **Ljung-Box test** on squared residuals $Z_{i,t}^2$ across all 433 stocks.

- **Extended Evaluation Suite (`portfolio_repro/eval_module_c.py`)**:
  - **C1 (§4.1)**: Marchenko-Pastur eigenvalue density, factor vs. residual volatility clustering / leverage effect, cross-asset correlation distribution (Table 2), and skewness/kurtosis/Hill tail index (Table 3).
  - **C2 (§4.2.1)**: Per-asset 1-Wasserstein distance (Table 4, per-stock medians across 100 paths), asset-level stylized facts & tails (Tables 5–6, pooled stock $\times$ path quantiles), lower-triangle correlation matrix distance vs. One-Factor & Ledoit-Wolf (Table 7), and 1-year rolling average correlation (Fig. 11).
  - **C4 Full Sweep (§5.1)**: All 33 odd look-back windows $h \in \{1, 3, \dots, 65\}$ (Paper Figs. 14–15) for Block Bootstrap, Real-PC+i.i.d.-Residual Ablation, and our PyTorch TCN-GAN.
  - **C5 (High-Dimensional Standard)**: Correlation eigenspectrum comparison (top-20 & bulk) and **Portfolio Optimization TSTR** (Long-Only MinVar, Unconstrained Ridge MinVar, HRP trained on synthetic covariances and tested on real 2022–2024 OoS returns).

### Deliberately Left Out (Scope Cuts)
- **Section 5.2 Regurgitative Training**: In the paper, the authors retrain a second generator on one synthetic sample drawn from the first generator and compare strategy risk-return curves against the known first generator as a *necessary* identifiability check (not sufficient for real-market fidelity). We omitted this stage to focus single-GPU compute on full §5.1 reproduction, ablation, and empirical critique.
- **Custom GAN Stopping Rules / Post-2024 Universe Expansion**: We use a fixed training-step schedule (scaled LR `2e-5 / 2e-4` for `8k / 6k / 6k` steps vs. authors' `params.txt` `5e-6 / 5e-5` for `25k / 50k / 25k` steps where `50k` is the PC1 cluster) and retain the exact paper splits (`2010-01-05` to `2021-12-31` Train, `2022-01-03` to `2024-05-30` Test) for apples-to-apples comparison.

---

## 2. Installation & Reproducibility

Tested with Python 3.12 and PyTorch CUDA (RTX 4060 Laptop GPU, 8 GB VRAM). All random seeds are fixed (`--seed 20261209`, Sec 2.2 WGAN seed `2611`). Large vendor extracts are **not** committed; `fetch_data.sh` fetches the exact reference CSVs into `.reference/` (gitignored).

```bash
# 1. Create an isolated environment (conda example)
conda create -y -n dl_fin python=3.12
conda activate dl_fin
pip install -r requirements.txt

# 2. Fetch the paper's reference data into .reference/ (not committed)
sh fetch_data.sh

# 3. Single entry point: run all 6 stages end-to-end (WGAN + 3 TCN-GANs + eval + Module C + critique)
python run_all.py

# Fast smoke test (~2 minutes on RTX 4060 GPU; slower on CPU)
python run_all.py --quick --output /tmp/repro_smoke --checkpoints /tmp/repro_ckpt

# Local re-runs ONLY (after checkpoints/ has been generated by run_all.py above; checkpoints/ is gitignored)
python run_all.py --skip-train --skip-wgan
```

*(Note on reproducibility boundary: `run_all.py` regenerates all PyTorch WGAN/TCN-GAN, block-bootstrap, ablation, Module C, and critique outputs from scratch. The side-by-side `"Authors' Frozen GAN"` reference row in `results/table9_h5_ablation.csv` is loaded from archived outputs `results/table9_h5.csv` and `results/leg_diagnostics.csv` when present in `--output`; those archived CSVs were produced by legacy scripts `reproduce.py` and `compare_peak.py` against the authors' frozen TensorFlow SavedModels and require TensorFlow 2.18 to re-run.)*

### Build the presentation

From the repository root, run the following with `latexmk`, XeLaTeX, and the Metropolis Beamer theme installed. The deck uses the figures already committed in `results/`.

```bash
cd slides
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build Group5_Synthetic_Data_for_Portfolios.tex
cp build/Group5_Synthetic_Data_for_Portfolios.pdf .
```

---

## 3. Headline Results

### 3.1 Section 2.2 Paradox (Figure 2 Reproduction)
![Section 2.2 WGAN Paradox](results/fig2_wgan_paradox.png)
- After fixing the authors' 90%/100% `Subset` bug, Covariance MSE drops rapidly (`1.69e-3 -> 2.05e-4` at epoch 100 and `3.49e-5` by epoch 200, ~48× reduction) and HRP weights MSE decays cleanly (`2.26e-6 -> 8.93e-7`), while **Long-Only MinVar weights MSE degrades during epochs 100–300** (`1.21e-4 -> 1.97e-4`) before descending to `8.66e-5` — confirming that generic distribution-matching GANs prioritize high-variance PCs rather than the low-variance directions amplified by $\Sigma^{-1}$.

### 3.2 Section 4.2.2 Equal-Weighted Portfolio (Table 8 Side-by-Side)
![Equal-Weighted Portfolio Diagnostics](results/fig_ew_portfolio_diagnostics.png)

| Metric | Paper Table 8 (Authors' MG) | Our PyTorch TCN-GAN (95% CI) | Real In-Sample (2010–21) | Real OoS (2022–24) |
|---|---:|---:|---:|---:|
| Ann. return (%) | 19.86 [14.73, 26.19] | **19.92 [14.96, 26.69]** | 19.92 | 5.98 |
| Ann. volatility (%) | 18.53 [15.19, 22.52] | **18.51 [17.04, 20.31]** | 18.50 | 17.97 |
| Sharpe ratio | 1.09 [0.70, 1.61] | **1.08 [0.76, 1.47]** | 1.08 | 0.33 |
| Skewness | -0.45 [-0.95, 0.23] | **-0.31 [-0.55, 0.02]** | -0.57 | 0.02 |
| Excess kurtosis | 11.40 [2.33, 30.78] | **2.64 [1.44, 4.68]** | 15.83 | 1.59 |
| Max drawdown (%) | 29.48 [15.45, 44.09] | **23.96 [14.86, 41.05]** | 37.98 | 19.45 |
| VaR 99% daily (%) | 3.32 [2.63, 4.13] | **3.10 [2.75, 3.53]** | 3.18 | 3.06 |
| ES 99% daily (%) | 4.75 [3.43, 6.54] | **4.03 [3.60, 4.88]** | 4.79 | 3.47 |
| Vol clustering score | 1.26 [0.34, 2.42] | **0.28 [0.08, 0.86]** | 1.69 | 0.43 |
| Leverage effect score | 0.11 [0.06, 0.19] | **0.03 [0.00, 0.06]** | 0.15 | 0.11 |

Full 20-row comparison is saved in [`results/table8_ew_portfolio.csv`](results/table8_ew_portfolio.csv).

### 3.3 Section 5.1 Mean-Reversion ($h = 5$), Short-Leg Attribution & Causal Ablation
![Section 5.1 Reversal & Ablation](results/fig_reversal_ablation.png)

| Source ($h=5$, 432 stocks) | Long Sharpe | Short Sharpe | L/S Sharpe (Med. [95% CI]) | Long Ret (%) | Short Ret (%) | L/S Ret (%) | L/S Vol (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real Train (Paper: 1.15 / 0.75) | 1.152 | -0.780 | **0.749** | 25.97 | -14.77 | 11.20 | 14.95 |
| Real Test (Paper: 0.67 / 0.77) | 0.669 | -0.168 | **0.773** | 15.02 | -3.17 | 11.85 | 15.32 |
| Block Bootstrap (Paper: 1.09 / 0.70) | 1.182 | -0.828 | **0.678** [0.17, 1.30] | 25.83 | -15.30 | 10.53 | 14.57 |
| **Ablation: Real 16 PCs + i.i.d. $t$** | 1.021 | -0.927 | **0.362** [0.21, 0.49] | 22.88 | -17.59 | 5.30 | 14.74 |
| Authors' Frozen GAN (Paper: 1.02 / 0.08) | 1.014 | -1.031 | **0.102** [-0.47, 0.51] | 20.84 | -19.90 | 0.95 | 11.91 |
| **Our PyTorch TCN-GAN (6k–8k steps)** | 1.323 | -0.717 | **1.288** [0.54, 1.79] | 26.83 | -14.23 | 12.59 | 10.07 |

**Key findings**:
1. **Return attribution**: On the authors' frozen GAN, L/S Sharpe collapses because mean L/S return drops from `11.20%` (Train) to `0.95%` (despite lower volatility `11.91%`). Against the apples-to-apples 2010–21 Train baseline, long (`-5.13` pp) and short (`-5.13` pp) legs contribute equally; Test Short (`-3.17%`) is higher only because 2022–24 was a flat/bear market regime.
2. **Residual ablation**: Keeping the **exact real 16 PCs** (zero GAN error) and replacing the stock-level residuals with independent i.i.d. Student-$t$ draws **cuts 5-day L/S Sharpe in half (`0.749 -> 0.362`, L/S return `11.20% -> 5.30%`)**, isolating the i.i.d. residual model as a major error source alongside GAN factor dynamics.

### 3.4 Extended Module C Evaluation (Tables 2–7, 33-Horizon Boxplots, Eigenspectrum & TSTR)
![Module C1 Structural Diagnostics](results/fig_c1_structural_diagnostics.png)
![Module C2 Asset Marginals & Correlation](results/fig_c2_marginals_and_corr.png)
![Module C4 Full 33-Horizon Boxplots](results/fig_c4_reversal_boxplots_full.png)
![Module C5 Eigenspectrum & Portfolio TSTR](results/fig_c5_eigenspectrum_and_tstr.png)

- **C1 (Tables 2–3)**: Exact match to paper — median cross-asset correlation `0.39` (Original), `0.69` (Factor-based), `0.00` (Residual); Hill tail index `2.83 / 2.89 / 2.67` (Paper: `2.84 / 2.91 / 2.68`).
- **C2 (Tables 4 & 7)**: Using the paper's per-stock median aggregation across 100 paths, our PyTorch Market Generator achieves **OoS 1-Wasserstein `2.21`** (Paper `2.26`, beating Gaussian `2.68` and Student-$t$ `2.43`; note Paper Table 4 caption prints $\times 10^4$ while values are $\times 10^3$) and **mean squared correlation distance `1.12` IS / `15.79` OoS** (Paper `2.27 / 16.39`, vs. Ledoit-Wolf `0.04 / 13.23` and One-Factor `13.28 / 21.07`).
- **C4 (All 33 horizons $h=1 \dots 65$)**: Across the entire term structure, the `Real 16 PCs + i.i.d. Student-t` ablation collapses well below historical Long-Short Sharpes.
- **C5 (Eigenspectrum & Portfolio TSTR on Real 2022–2024 OoS)**: Truncating at $m=16$ creates a sharp spectral cliff between rank 16 and 17 (`results/fig_c5_eigenspectrum.png`, strictly equal-length $T=3{,}020$). In supplementary static-weight TSTR tests (`results/c5_portfolio_tstr.csv`), **HRP** (`16.05%` vol / `0.277` Sharpe) and **Long-Only MinVar** (`13.05%` vol / `0.228` Sharpe) trained on PyTorch GAN covariances track Ledoit-Wolf (`16.13%` / `12.97%` vol), whereas **Unconstrained Ridge MinVar** (inverting $\Sigma$) suffers higher OoS volatility (`14.15%` vs. Ledoit-Wolf `12.12%`) and deeper drawdown (`19.3%` vs. `12.4%`).

### 3.5 Core Empirical Critique Diagnostics
![Critique 1: Static PCA Drift](results/fig_critique_pca_drift.png)
![Critique 2: Factor Co-Volatility & Residuals](results/fig_critique_factor_covol_and_residuals.png)

1. **Static PCA Subspace Drift**: Across all 46 rolling 3-year windows (`2010–2024`), PC1 stays stable (`mean cosine = 0.992`, final 2024-04 window `0.988`), while **PC2–PC16 index cosine averages `0.325` (`0.344` in 2024) and rotation-invariant 16D subspace overlap spans `0.628–0.783` (mean `0.692`, `0.652` in 2024)**. Out-of-sample (`2022–2024`), frozen training PCA explains `54.3%` vs. local PCA `60.7%` (**`-6.33` pp variance loss**).
2. **Independent Factor Sampling Loses Crisis Co-Volatility**: PCA ensures linear uncorrelatedness, not statistical independence. Real PCs exhibit strong squared-return co-movement (`mean off-diag Corr(F_i^2, F_j^2) = 0.320`), whereas independently sampled synthetic factors give **`-0.0002`**, erasing joint multi-factor volatility spikes during crises.
3. **Residuals Are Not i.i.d.**: Ljung-Box tests on squared residuals $Z_{i,t}^2$ reject the temporal i.i.d. null at $p < 0.05$ for **`73.9%`** of stocks at lag 5 and **`69.5%`** at lag 10 (`65.1%` even at $p < 0.01$).

---

## 4. What Didn't Work (Honest Accounting of Gaps, Failures & Paper Discrepancies)

1. **Our PyTorch TCN-GAN overshot 5-day L/S Sharpe (`1.288` vs. Real `0.749` and Authors' `0.102`)**:
   - **Diagnostic clue**: Even though our PyTorch TCN-GAN closely matches Table 8 first/second moments and daily VaR, its 5-day L/S mean return reached `12.59%` over lower L/S volatility (`10.07%` vs. Real `14.95%` and Authors' `11.91%` / `0.95%` return). Weak negative short-lag autocorrelation across synthetic factor clusters (`results/factor_acf_diagnostics.csv`: e.g., Cluster 1 lags 1–4 `-0.015` to `-0.042`, Cluster 2 lags 2–5 `-0.009` to `-0.028`, Cluster 3 lags 1–2 `-0.031 / -0.035`) combined with a smaller volatility denominator is a plausible driver (untested via controlled causal intervention) — **confirming that two GANs passing the exact same conventional checks can diverge by $>10\times$ on long-short Sharpe**.
2. **Impossible single-day simple returns $\le -100\%$ across ALL models in this pipeline**:
   - Because Eq. (12)/(16) linearly adds unbounded factor projections and heavy-tailed Student-$t$ residuals (median $\hat{\nu} = 3.40$, min $\hat{\nu} = 1.55$) directly in **simple return space**, **47/100** of our PyTorch GAN paths (62 obs, min **`-517.2%`**), **38/100** of the authors' frozen GAN paths (52 obs, min **`-518.0%`**), and **42/100** of the Real-PC + i.i.d. Student-$t$ ablation paths (min **`-180.7%`**) generate non-tradable daily returns below `-100%`. (Our primary backtests keep all paths unfiltered to mirror authors' exact protocol; excluding paths with $r \le -100\%$ leaves median 5-day L/S Sharpes virtually unchanged: `1.288 -> 1.273` for PyTorch GAN and `0.362 -> 0.368` for ablation.)
3. **Under-fitted Volatility Clustering & Non-Monotonic GAN Training (`results/fig_tcn_training_logs.png`)**:
   - Under our 6k–8k step budget (`lr_G=2e-5, lr_D=2e-4`), Cluster 2 matched real VC closely (`0.33` vs `0.41`), while Cluster 1 (`[PC1, PC4]`) plateaued at `VC=0.19–0.28` vs real `1.66` (yielding EW portfolio VC `0.28` vs real `1.69` and excess kurtosis `2.64` vs `15.83`). Moreover, adversarial BCE losses oscillated non-monotonically throughout training (amplified by our $4\times$ learning rate), confirming the lack of a reliable loss-based stopping criterion.
4. **PCA Eigenvector Sign Indeterminacy Breaks Ward Clustering Reproducibility**:
   - Because PCA eigenvectors $\pm \mathbf{p}_k$ are only defined up to a sign, factor **skewness** flips with arbitrary LAPACK sign choices (our `factor_model.py` uses unsigned squared leverage scores `signed=False`). Using Eq. (18) features produced clusters `{1, 4}`, `{2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16}`, `{10, 14}` rather than the paper's `{1}`, `{3, 6, 12, 14, 15}`, `{2, 4, 5, 7, 8, 9, 10, 11, 13, 16}` (where PC4 carried the opposite sign).
5. **Forensic Paper-vs-Code Discrepancies Found**:
   - **Eq. (16) & Sec 3.2.3 scaling typo**: The paper writes $\bar{\mathbf{F}}_{:,k} = \frac{1}{\lambda_k}\mathbf{F}_{:,k}$ and rescales by $\lambda_k$, whereas $\mathrm{Var}(F_k)=\lambda_k$ requires $\sqrt{\lambda_k}$ (confirmed in authors' `market_generator.py`).
   - **Sec 2.2 `Subset` bug**: Authors' notebook computed target covariances/portfolios on `train_dataset.dataset.data` (100% of data) rather than the 90% training split, and Fig 2's caption says *returns* MSE while the code plots *Long-Only weights* MSE.
   - **Training steps & universe inconsistencies**: Table 12 states 50,000 steps for all clusters, whereas `params.txt` uses `25k / 50k / 25k`; `PEAK` is completely missing in `test_data.csv` (432 vs. 433 stocks; verified via `compare_peak.py` to shift GAN L/S Sharpe by only `0.0002`).

---

## 5. Repository Structure

```text
├── README.md                  # Project overview, results, and "What didn't work"
├── AI_USAGE.md                # Disclosure of AI tools used
├── requirements.txt           # Reproducible PyTorch + scientific Python dependencies
├── fetch_data.sh              # Fetches paper reference CSVs into .reference/ (gitignored)
├── run_all.py                 # Single reproducible entry point (Stages 1–6)
├── reproduce.py               # Legacy audit of authors' frozen TF SavedModels (§5.1)
├── compare_peak.py            # Paired 432 vs. 433 (PEAK) sensitivity test
├── portfolio_repro/
│   ├── factor_model.py        # PCA, Marchenko-Pastur cutoff, Ward clustering, Student-t MLE
│   ├── wgan_toy.py            # Sec 2.2 PyTorch MLP WGAN + FISTA MinVar + HRP
│   ├── tcn_gan.py             # Sec 3.2 PyTorch 1D Dilated Causal TCN-GAN + market simulator
│   ├── evaluation.py          # Table 8 EW portfolio + Table 9 reversal + ablation + plots
│   ├── eval_module_c.py       # Extended Module C: C1 (§4.1), C2 (Tables 4-7), C4 (33h), C5 (TSTR)
│   ├── critique.py            # Static PCA drift + 16x16 co-volatility + Ljung-Box test
│   ├── strategy.py            # Equal-weight contrarian backtest & block bootstrap
│   └── markets.py             # Legacy wrapper for authors' frozen TF SavedModels
├── results/                   # Generated CSV tables (incl. factor_acf_diagnostics.csv) & figures
└── slides/                    # Beamer presentation source (.tex) and compiled deck (.pdf)
```

---

## 6. AI Usage

See [`AI_USAGE.md`](AI_USAGE.md) for full disclosure of AI tools used during implementation and verification.
