"""Equal-weight daily contrarian portfolios, with both legs recorded."""
import numpy as np
import pandas as pd

TRADING_DAYS = 260


def backtest(returns, h, *, reference_denominator=False):
    # Pct change of a close-index starts on row h in the reference notebook.
    delay = 1 + max(1, h // 10)
    if h < 1 or len(returns) - h - delay < 2:
        raise ValueError(f'Window {h} leaves fewer than two tradable returns')
    prices = (1 + returns).cumprod()
    ranks = prices.pct_change(h, fill_method=None).rank(axis=1, pct=True)
    signal = ranks.iloc[h:len(returns)-delay]
    realised = returns.iloc[h+delay:]
    legs = {}
    for name, selected, sign in [('long', signal < .2, 1), ('short', signal > .8, -1)]:
        counts = selected.sum(axis=1).to_numpy()
        if (counts == 0).any():
            raise ValueError('Empty portfolio leg')
        if reference_denominator:
            # Public implementation holds the last signal's leg size fixed.
            last_rank = ranks.iloc[-1]
            counts = (last_rank < .2).sum() if name == 'long' else (last_rank > .8).sum()
        legs[name] = sign * np.einsum('ij,ij->i', selected.to_numpy(), realised.to_numpy()) / counts
    pnl = pd.DataFrame(legs, index=realised.index)
    pnl['long_short'] = pnl.long + pnl.short
    return pnl


def statistics(pnl):
    annual_mean = pnl.mean() * TRADING_DAYS
    annual_vol = pnl.std(ddof=1) * np.sqrt(TRADING_DAYS)
    if (annual_vol == 0).any():
        raise ValueError('Zero portfolio volatility')
    covariance = pnl.long.cov(pnl.short) * TRADING_DAYS
    np.testing.assert_allclose(annual_vol.long_short**2,
                               annual_vol.long**2 + annual_vol.short**2 + 2*covariance)
    metrics = {'cov_signed_legs': covariance, 'corr_signed_legs': pnl.long.corr(pnl.short)}
    for leg in pnl.columns:
        metrics[f'{leg}_mean'] = annual_mean[leg]
        metrics[f'{leg}_vol'] = annual_vol[leg]
        metrics[f'{leg}_sharpe'] = annual_mean[leg] / annual_vol[leg]
    return metrics


def block_sample(returns, rng, block=63):
    n = len(returns)
    full, extra = divmod(n, block)
    # The notebook requests non-overlapping source blocks, drawn with replacement.
    starts = rng.integers(full, size=full) * block
    rows = (starts[:, None] + np.arange(block)).ravel()
    if extra:
        start = rng.integers(n-extra)
        rows = np.r_[rows, start + np.arange(extra)]
    return pd.DataFrame(returns.to_numpy()[rows], columns=returns.columns, index=returns.index)
