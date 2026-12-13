# AI Usage Disclosure

We used coding agents (Codex and Antigravity / Gemini) to cross-check mathematical derivations and code discrepancies against Cetingoz & Lehalle (2025) and the authors' public repository, scaffold and refactor our clean-room PyTorch modules (`factor_model.py`, `wgan_toy.py`, `tcn_gan.py`, `evaluation.py`, `eval_module_c.py`, `critique.py`, and `run_all.py`), run CUDA training/evaluation pipelines, and format comparison tables and diagnostic figures.

All mathematical formulations, train/test splits, ablation designs, and reported numbers were independently verified against the paper PDF and raw outputs—including manual verification of the first historical mean-reversion trade, path-by-path leg variance identities, the Section 2.2 `Subset` slicing bug fix, the Eq. (16) $\sqrt{\lambda_k}$ scaling correction, and diagnostic checks of our PyTorch TCN-GAN's $h=5$ Sharpe divergence. The presentation synthesis, scope decisions, and critical assessment are our own.

Codex also rebuilt and checked the slide PDF and prepared the Git submission.
