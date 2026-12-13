"""Section 3.2 1D Dilated Causal TCN-GAN in PyTorch and Market Generator reconstruction.

Clean-room PyTorch implementation matching Table 12 and tcn.py of Cetingoz & Lehalle (2025):
- 6 temporal blocks, 2 causal dilated Conv1d layers per block
- Hidden channels = 100, dilations = (1, 1, 2, 4, 8, 16), kernel sizes = (1, 2, 2, 2, 2, 2)
  => exact receptive field s = 63 days (left crop = 62)
- Spectral Normalization, PReLU, BatchNorm in Generator (False in Discriminator)
- Skip connections + residual connections, 1x1 output convolutions
- Non-saturating BCEWithLogitsLoss, Adam (default lr_G=2e-5, lr_D=2e-4, i.e., 4x paper's 5e-6/5e-5; betas=(0.0, 0.9), eps=1e-8)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance
from torch.nn.utils.parametrizations import spectral_norm

from .factor_model import FactorModelState, leverage_effect_score, volatility_clustering_score

RECEPTIVE_FIELD = 63
LEFT_PAD_CONTEXT = RECEPTIVE_FIELD - 1  # 62


class TemporalBlock1D(nn.Module):
    """Single causal dilated temporal block with residual and skip connections."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation: int,
        use_batchnorm: bool,
        is_first: bool,
    ):
        super().__init__()
        self.drop_left = 2 * (kernel_size - 1) * dilation

        layers = []
        ch_in = in_channels
        for _ in range(2):
            layers.append(
                spectral_norm(
                    nn.Conv1d(ch_in, hidden_channels, kernel_size=kernel_size, dilation=dilation)
                )
            )
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_channels, eps=1e-5, momentum=0.1))
            layers.append(nn.PReLU(num_parameters=1))
            ch_in = hidden_channels
        self.conv_path = nn.Sequential(*layers)

        self.res_proj = nn.Conv1d(in_channels, hidden_channels, kernel_size=1) if is_first else None
        self.skip_conv = spectral_norm(nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1))
        self.out_act = nn.PReLU(num_parameters=1)

    def forward(
        self, x: torch.Tensor, skip_sum: torch.Tensor | None, remaining_crop: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv_path(x)
        res = self.res_proj(x) if self.res_proj is not None else x
        if self.drop_left > 0:
            res = res[:, :, self.drop_left :]
        out = res + h

        skip_slice = out[:, :, remaining_crop:] if remaining_crop > 0 else out
        skip_out = self.skip_conv(skip_slice)
        if skip_sum is not None:
            skip_out = skip_sum + skip_out
        return self.out_act(out), skip_out


class CausalTCN(nn.Module):
    """6-block causal dilated TCN (receptive field = 63) used for both Generator and Discriminator."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 100,
        dilations: tuple[int, ...] = (1, 1, 2, 4, 8, 16),
        kernel_sizes: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        use_batchnorm: bool = False,
    ):
        super().__init__()
        assert len(dilations) == len(kernel_sizes)
        self.blocks = nn.ModuleList()
        self.remaining_crops: list[int] = []

        total_drop = sum(2 * (k - 1) * d for k, d in zip(kernel_sizes, dilations))
        assert total_drop == LEFT_PAD_CONTEXT, f"Expected receptive field drop 62, got {total_drop}"

        cum_drop = 0
        for idx, (k, d) in enumerate(zip(kernel_sizes, dilations)):
            ch_in = in_channels if idx == 0 else hidden_channels
            self.blocks.append(
                TemporalBlock1D(
                    in_channels=ch_in,
                    hidden_channels=hidden_channels,
                    kernel_size=k,
                    dilation=d,
                    use_batchnorm=use_batchnorm,
                    is_first=(idx == 0),
                )
            )
            cum_drop += 2 * (k - 1) * d
            self.remaining_crops.append(total_drop - cum_drop)

        self.head = nn.Sequential(
            nn.PReLU(num_parameters=1),
            spectral_norm(nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1)),
            nn.PReLU(num_parameters=1),
            spectral_norm(nn.Conv1d(hidden_channels, 1, kernel_size=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        skip_sum = None
        for block, rem_crop in zip(self.blocks, self.remaining_crops):
            h, skip_sum = block(h, skip_sum, rem_crop)
        return self.head(skip_sum)


def build_sliding_windows(series_2d: np.ndarray, window: int = RECEPTIVE_FIELD) -> np.ndarray:
    """Slice (T, C) factor array into pooled overlapping windows of shape (C * (T - window + 1), 1, window)."""
    T, C = series_2d.shape
    n_win = T - window + 1
    windows = np.empty((C * n_win, 1, window), dtype=np.float32)
    pos = 0
    for c in range(C):
        col = series_2d[:, c]
        for t in range(n_win):
            windows[pos, 0, :] = col[t : t + window]
            pos += 1
    return windows


def train_cluster_tcn_gan(
    cluster_series: np.ndarray,
    cluster_id: int,
    n_steps: int,
    checkpoint_path: Path,
    log_path: Path,
    batch_size: int = 128,
    latent_dim: int = 3,
    lr_g: float = 2e-5,
    lr_d: float = 2e-4,
    log_every: int = 500,
    seed: int = 2026,
) -> tuple[CausalTCN, pd.DataFrame]:
    """Train a single 1D Dilated Causal TCN-GAN on pooled scaled PC windows."""
    torch.manual_seed(seed + cluster_id)
    np.random.seed(seed + cluster_id)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + cluster_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    windows_np = build_sliding_windows(cluster_series, window=RECEPTIVE_FIELD)
    windows = torch.from_numpy(windows_np).to(device)
    n_windows = windows.shape[0]
    real_flat = cluster_series.reshape(-1)
    real_vc = float(np.mean([volatility_clustering_score(cluster_series[:, j]) for j in range(cluster_series.shape[1])]))
    real_le = float(np.mean([leverage_effect_score(cluster_series[:, j]) for j in range(cluster_series.shape[1])]))

    netG = CausalTCN(in_channels=latent_dim, hidden_channels=100, use_batchnorm=True).to(device)
    netD = CausalTCN(in_channels=1, hidden_channels=100, use_batchnorm=False).to(device)

    optG = torch.optim.Adam(netG.parameters(), lr=lr_g, betas=(0.0, 0.9), eps=1e-8)
    optD = torch.optim.Adam(netD.parameters(), lr=lr_d, betas=(0.0, 0.9), eps=1e-8)
    bce = nn.BCEWithLogitsLoss()

    ones = torch.ones((batch_size, 1, 1), device=device)
    d_targets = torch.cat([ones, torch.zeros((batch_size, 1, 1), device=device)], dim=0)

    # Fixed evaluation noise for stable monitoring (no stopping-rule search, purely diagnostic)
    eval_gen = torch.Generator(device=device).manual_seed(seed + 100 + cluster_id)
    eval_noise = torch.randn((8, latent_dim, len(cluster_series) + LEFT_PAD_CONTEXT), generator=eval_gen, device=device)

    logs = []
    t0 = time.time()
    d_params = list(netD.parameters())
    for step in range(1, n_steps + 1):
        netG.train()
        netD.train()

        # 1. Discriminator update (batched real + fake for single cuDNN pass)
        for p in d_params:
            p.requires_grad_(True)
        idx = torch.randint(0, n_windows, (batch_size,), device=device)
        real_batch = windows[idx]
        z = torch.randn((batch_size, latent_dim, RECEPTIVE_FIELD + LEFT_PAD_CONTEXT), device=device)
        with torch.no_grad():
            fake_batch = netG(z)

        both_logits = netD(torch.cat([real_batch, fake_batch], dim=0))
        loss_D = 2.0 * bce(both_logits, d_targets)
        optD.zero_grad(set_to_none=True)
        loss_D.backward()
        optD.step()

        # 2. Generator update (freeze D param grads to avoid unnecessary weight-grad compute)
        for p in d_params:
            p.requires_grad_(False)
        z = torch.randn((batch_size, latent_dim, RECEPTIVE_FIELD + LEFT_PAD_CONTEXT), device=device)
        fake_batch = netG(z)
        fake_logits = netD(fake_batch)
        loss_G = bce(fake_logits, ones)
        optG.zero_grad(set_to_none=True)
        loss_G.backward()
        optG.step()

        if step == 1 or step % log_every == 0 or step == n_steps:
            netG.eval()
            with torch.no_grad():
                syn = netG(eval_noise).squeeze(1).cpu().numpy()
            syn_std = (syn - syn.mean(axis=1, keepdims=True)) / np.clip(syn.std(axis=1, keepdims=True), 1e-8, None)
            w1 = float(np.mean([wasserstein_distance(row, real_flat) for row in syn_std]))
            vc = float(np.mean([volatility_clustering_score(row) for row in syn_std]))
            le = float(np.mean([leverage_effect_score(row) for row in syn_std]))
            elapsed = time.time() - t0
            logs.append(
                {
                    "step": step,
                    "loss_D": float(loss_D.item()),
                    "loss_G": float(loss_G.item()),
                    "w1_dist": w1,
                    "vol_cluster": vc,
                    "real_vol_cluster": real_vc,
                    "leverage": le,
                    "real_leverage": real_le,
                    "elapsed_sec": round(elapsed, 1),
                }
            )
            if step == 1 or step % (log_every * 2) == 0 or step == n_steps:
                print(
                    f"[Cluster {cluster_id} | {cluster_series.shape[1]} PCs] "
                    f"step {step:5d}/{n_steps} ({elapsed:5.1f}s) | "
                    f"D={loss_D.item():.3f} G={loss_G.item():.3f} | "
                    f"W1={w1:.4f} VC={vc:.2f} (real {real_vc:.2f}) LE={le:.3f} (real {real_le:.3f})",
                    flush=True,
                )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    netG.eval()
    torch.save(
        {
            "cluster_id": cluster_id,
            "n_steps": n_steps,
            "latent_dim": latent_dim,
            "state_dict": netG.state_dict(),
        },
        checkpoint_path,
    )
    log_df = pd.DataFrame(logs)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(log_path, index=False)
    return netG, log_df


def load_cluster_generators(checkpoint_dir: Path, device: torch.device) -> dict[int, CausalTCN]:
    generators: dict[int, CausalTCN] = {}
    for cid in (1, 2, 3):
        ckpt = torch.load(checkpoint_dir / f"tcn_gan_cluster_{cid}.pt", map_location=device, weights_only=True)
        gen = CausalTCN(in_channels=ckpt["latent_dim"], hidden_channels=100, use_batchnorm=True).to(device)
        gen.load_state_dict(ckpt["state_dict"])
        gen.eval()
        generators[cid] = gen
    return generators


class PyTorchMarketGenerator:
    """Full Section 3.2 Market Generator backed by our PyTorch-trained TCN-GANs."""

    def __init__(self, state: FactorModelState, generators: dict[int, CausalTCN], device: torch.device):
        self.state = state
        self.generators = generators
        self.device = device
        self.factor_vol = np.sqrt(state.eigenvalues[: state.n_factors])
        self.loadings = state.eigenvectors[:, : state.n_factors]

    def simulate_factors_batch(self, days: int, paths: int, rng: np.random.Generator) -> np.ndarray:
        """Simulate (paths * days, m) unit-variance factors using 62-day overlap chunking."""
        total = days * paths
        m = self.state.n_factors
        factors = np.empty((total, m), dtype=np.float64)
        with torch.no_grad():
            for cid, ids in self.state.clusters.items():
                gen = self.generators[cid]
                n_s = len(ids)
                noise_np = rng.standard_normal((n_s, 3, total + LEFT_PAD_CONTEXT)).astype(np.float32)
                for t in range(0, total, days):
                    chunk = torch.from_numpy(noise_np[:, :, t : t + days + LEFT_PAD_CONTEXT]).to(self.device)
                    out = gen(chunk).squeeze(1).cpu().numpy()  # (n_s, days)
                    factors[t : t + days, ids] = out.T
        factors -= factors.mean(axis=0)
        factors /= np.clip(factors.std(axis=0), 1e-8, None)
        return factors

    def simulate_batch(
        self,
        days: int,
        paths: int,
        rng: np.random.Generator,
        return_factors: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Simulate `paths` markets of length `days` (calibrated across the batch like the paper)."""
        total = days * paths
        scaled_factors = self.simulate_factors_batch(days, paths, rng)
        factors = scaled_factors * self.factor_vol
        assets = np.einsum("tk,ik->ti", factors, self.loadings)

        d = self.state.n_assets
        for t in range(0, total, days):
            res = rng.standard_t(self.state.residual_df, size=(days, d))
            assets[t : t + days] += self.state.residual_loc + self.state.residual_scale * res

        assets -= assets.mean(axis=0)
        assets *= self.state.std_sample / np.clip(assets.std(axis=0, ddof=1), 1e-8, None)
        assets += self.state.mean
        if not np.isfinite(assets).all():
            raise ValueError("Non-finite simulated asset returns encountered")
        markets = assets.reshape(paths, days, d)
        if return_factors:
            return markets, scaled_factors.reshape(paths, days, self.state.n_factors)
        return markets


def simulate_ablation_real_pcs_iid_residuals(
    state: FactorModelState,
    paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Causal ablation: keep EXACT real 16 PCs, replace residuals with i.i.d. Student-t draws.

    Isolates how much of the Section 5.1 Long-Short mean-reversion collapse is structurally
    caused by the 16-factor PCA truncation + i.i.d. residual assumption (independent of GAN errors).
    """
    n, d = state.n_samples, state.n_assets
    real_factor_returns = (state.scaled_factors * np.sqrt(state.eigenvalues[: state.n_factors])) @ state.eigenvectors[:, : state.n_factors].T
    out = np.empty((paths, n, d), dtype=np.float64)
    for p in range(paths):
        res = rng.standard_t(state.residual_df, size=(n, d))
        assets = real_factor_returns + state.residual_loc + state.residual_scale * res
        assets -= assets.mean(axis=0)
        assets *= state.std_sample / np.clip(assets.std(axis=0, ddof=1), 1e-8, None)
        assets += state.mean
        out[p] = assets
    return out


def plot_tcn_training_logs(log_dir: Path, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.2), layout="constrained")
    for row, cid in enumerate((1, 2, 3)):
        df = pd.read_csv(log_dir / f"tcn_train_log_cluster_{cid}.csv")
        ax0, ax1, ax2 = axes[row]
        ax0.plot(df["step"], df["loss_D"], label="D loss", color="#33658a", lw=1.4)
        ax0.plot(df["step"], df["loss_G"], label="G loss", color="#d1495b", lw=1.4)
        ax0.set_title(f"Cluster {cid}: Adversarial Losses")
        ax0.set_ylabel("BCE Loss")
        ax0.grid(True, ls=":", alpha=0.5)
        if row == 0:
            ax0.legend(fontsize=8)

        ax1.plot(df["step"], df["w1_dist"], color="#2e8b57", lw=1.6)
        ax1.set_title(f"Cluster {cid}: 1-Wasserstein Dist.")
        ax1.set_ylabel("W1")
        ax1.grid(True, ls=":", alpha=0.5)

        ax2.plot(df["step"], df["vol_cluster"], color="#7b52ab", lw=1.6, label="Synthetic VC")
        ax2.axhline(df["real_vol_cluster"].iloc[0], color="black", ls="--", lw=1.1, label="Real VC")
        ax2.set_title(f"Cluster {cid}: Vol Clustering Score")
        ax2.set_ylabel("VC Score")
        ax2.grid(True, ls=":", alpha=0.5)
        if row == 0:
            ax2.legend(fontsize=8)
        if row == 2:
            for a in (ax0, ax1, ax2):
                a.set_xlabel("Mini-batch step")

    fig.suptitle(
        "PyTorch 1D Dilated Causal TCN-GAN Training Dynamics (Note Non-Monotonic GAN Loss)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
