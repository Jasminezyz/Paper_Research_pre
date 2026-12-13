"""Section 2.2 Toy MLP WGAN reproducing Figure 2 (Covariance vs Portfolio Construction Paradox).

Clean-room PyTorch implementation of the 4-layer MLP WGAN from Section 2.2 of
Cetingoz & Lehalle (2025), fixing the authors' Subset slicing bug so that target
in-sample covariance and benchmark portfolios are strictly computed on the 90%
training slice rather than 100% of the dataset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from torch.utils.data import DataLoader, TensorDataset


class MLPGenerator(nn.Module):
    def __init__(self, nz: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(nz, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_long_only_min_var(cov: np.ndarray, max_iter: int = 800, tol: float = 1e-10) -> np.ndarray:
    """Solve min_{w >= 0, sum(w)=1} w^T cov w via FISTA on the probability simplex."""
    d = cov.shape[0]
    # Symmetrize & add tiny ridge for numerical stability on near-singular synthetic covariances
    S = 0.5 * (cov + cov.T) + 1e-8 * np.eye(d)
    # Lipschitz constant of grad(0.5 w^T S w) = S w is lambda_max(S)
    L = float(np.linalg.eigvalsh(S)[-1])
    step = 1.0 / max(L, 1e-12)

    w = np.full(d, 1.0 / d, dtype=np.float64)
    y = w.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = S @ y
        w_next = _project_simplex(y - step * grad)
        diff = np.linalg.norm(w_next - w)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = w_next + ((t - 1.0) / t_next) * (w_next - w)
        w, t = w_next, t_next
        if diff < tol:
            break
    return w


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    diag = np.clip(np.diag(sub), 1e-12, None)
    ivp = 1.0 / diag
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def solve_hrp(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado, 2016) matching PyPortfolioOpt defaults."""
    d = cov.shape[0]
    std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = list(leaves_list(link))

    weights = np.ones(d, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_l = _cluster_var(cov, left)
            var_r = _cluster_var(cov, right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-18)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    weights /= weights.sum()
    return weights


def run_sec22_wgan(
    returns_df: pd.DataFrame,
    output_dir: Path,
    n_epochs: int = 500,
    batch_size: int = 64,
    nz: int = 100,
    lr: float = 1e-5,
    clamp_val: float = 0.01,
    critic_iters: int = 5,
    eval_every: int = 2,
    seed: int = 2611,
) -> pd.DataFrame:
    """Train Section 2.2 toy MLP WGAN and track Covariance, HRP, and MinVar MSE."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_all = returns_df.to_numpy(dtype=np.float32)
    train_len = int(0.9 * len(X_all))
    # Bug fix vs authors' notebook: strictly slice first 90% for both training AND target stats
    X_train = X_all[:train_len]
    n_train, d = X_train.shape

    train_cov = np.cov(X_train.astype(np.float64), rowvar=False) * 252.0
    train_minvar_w = solve_long_only_min_var(train_cov)
    train_hrp_w = solve_hrp(train_cov)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=False)
    netG = MLPGenerator(nz, d).to(device)
    netD = MLPDiscriminator(d).to(device)
    optD = optim.RMSprop(netD.parameters(), lr=lr)
    optG = optim.RMSprop(netG.parameters(), lr=lr)

    records = []
    for epoch in range(1, n_epochs + 1):
        netG.train()
        netD.train()
        for (real_batch,) in loader:
            real_batch = real_batch.to(device)
            bs = real_batch.size(0)
            for _ in range(critic_iters):
                z = torch.randn(bs, nz, device=device)
                fake_batch = netG(z).detach()
                loss_D = -netD(real_batch).mean() + netD(fake_batch).mean()
                optD.zero_grad()
                loss_D.backward()
                optD.step()
                with torch.no_grad():
                    for p in netD.parameters():
                        p.clamp_(-clamp_val, clamp_val)

            z = torch.randn(bs, nz, device=device)
            fake_batch = netG(z)
            loss_G = -netD(fake_batch).mean()
            optG.zero_grad()
            loss_G.backward()
            optG.step()

        if epoch == 1 or epoch % eval_every == 0 or epoch == n_epochs:
            netG.eval()
            with torch.no_grad():
                syn = netG(torch.randn(n_train, nz, device=device)).cpu().numpy().astype(np.float64)
            syn_cov = np.cov(syn, rowvar=False) * 252.0
            syn_minvar_w = solve_long_only_min_var(syn_cov)
            syn_hrp_w = solve_hrp(syn_cov)

            cov_mse = float(np.mean((syn_cov - train_cov) ** 2))
            minvar_w_mse = float(np.mean((syn_minvar_w - train_minvar_w) ** 2))
            hrp_w_mse = float(np.mean((syn_hrp_w - train_hrp_w) ** 2))
            # Also track realized portfolio return MSE on X_train (paper Fig 2 caption mentions returns
            # while authors' code plots weights)
            minvar_ret_mse = float(np.mean((X_train @ (syn_minvar_w - train_minvar_w)) ** 2))
            hrp_ret_mse = float(np.mean((X_train @ (syn_hrp_w - train_hrp_w)) ** 2))
            records.append(
                {
                    "epoch": epoch,
                    "cov_mse": cov_mse,
                    "hrp_weights_mse": hrp_w_mse,
                    "minvar_weights_mse": minvar_w_mse,
                    "hrp_return_mse": hrp_ret_mse,
                    "minvar_return_mse": minvar_ret_mse,
                }
            )
        if epoch % 100 == 0 or epoch == 1:
            last = records[-1]
            print(
                f"[Sec 2.2 WGAN] epoch {epoch:3d}/{n_epochs} | "
                f"cov_mse={last['cov_mse']:.2e} | hrp_w_mse={last['hrp_weights_mse']:.2e} | "
                f"minvar_w_mse={last['minvar_weights_mse']:.2e}",
                flush=True,
            )

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "fig2_wgan_curves.csv", index=False)
    plot_fig2_wgan(df, output_dir / "fig2_wgan_paradox.png")
    return df


def plot_fig2_wgan(df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    axs[0].plot(df["epoch"], df["cov_mse"], color="#1f77b4", lw=1.8)
    axs[0].set_title("Covariance Matrix MSE\n(Synthetic vs 90% In-Sample)")
    axs[0].set_xlabel("Epochs")
    axs[0].set_ylabel("Mean Squared Error")
    axs[0].grid(True, linestyle=":", alpha=0.6)

    ax1 = axs[1]
    ax2 = ax1.twinx()
    l1 = ax1.plot(
        df["epoch"], df["hrp_weights_mse"], color="#ff7f0e", lw=1.8, ls="--",
        label="HRP Weights MSE (left)",
    )
    l2 = ax2.plot(
        df["epoch"], df["minvar_weights_mse"], color="#2ca02c", lw=1.8, ls="-.",
        label="Long-Only MinVar Weights MSE (right)",
    )
    ax1.set_title("Portfolio Weights MSE During Training\n(HRP Converges Fast vs MinVar Slow/Noisy)")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("HRP Weights MSE", color="#ff7f0e")
    ax2.set_ylabel("MinVar Weights MSE", color="#2ca02c")
    ax1.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.grid(True, linestyle=":", alpha=0.6)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=9)

    fig.suptitle(
        "Section 2.2 Reproduction: PyTorch Toy WGAN (90% Train Split)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
