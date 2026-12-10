"""Paired five-day reversal backtests with and without PEAK."""
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce import MarketGenerator, backtest, statistics


def record_pair(frame, source, path, records):
    for include in (False, True):
        universe = frame if include else frame.drop(columns='PEAK')
        pnl = backtest(universe, 5, reference_denominator=(source == 'bootstrap'))
        records.append(dict(source=source, path=path, includes_peak=include,
                            stocks=len(universe.columns), **statistics(pnl)))


def main():
    root = Path(__file__).resolve().parent
    data = root / '.reference/data'
    train = pd.read_csv(data / 'returns_df.csv', index_col=0, parse_dates=True)
    records = []
    record_pair(train, 'train', 0, records)

    # Seeds encoded in the paper's ten archives. Each stream supplies ten paths.
    archive = data / 'GAN_training/GAN_benchmark/bootstrap'
    seeds = sorted(int(p.stem.split('_')[-1]) for p in archive.glob('bootstrap_seed_*.pkl'))
    if len(seeds) != 10:
        raise ValueError('Expected ten archived Bootstrap seeds')
    days = len(train)
    block = 63
    full, tail = divmod(days, block)
    for i, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        for j in range(10):
            starts = rng.choice(days-block, size=full)
            rows = (starts[:, None] + np.arange(block)).ravel()
            rows = np.r_[rows, rng.choice(days-tail) + np.arange(tail)]
            sample = train.iloc[rows].set_axis(train.index)
            record_pair(sample, 'bootstrap', i*10+j, records)

    generator = MarketGenerator(data, train)
    gan_rng = np.random.default_rng(np.random.SeedSequence(20261209).spawn(2)[1])
    for start in range(0, 100, 10):
        for j, path in enumerate(generator.simulate_batch(days, 10, gan_rng)):
            sample = pd.DataFrame(path, index=train.index, columns=train.columns)
            record_pair(sample, 'gan', start+j, records)
        print(f'Paired GAN backtests: {start+10}/100', flush=True)

    results = root / 'results'
    results.mkdir(exist_ok=True)
    paths = pd.DataFrame(records)
    summary = paths.groupby(['source', 'stocks'], sort=False).agg(
        paths=('path', 'size'), long_sharpe_median=('long_sharpe', 'median'),
        short_sharpe_median=('short_sharpe', 'median'),
        long_short_sharpe_median=('long_short_sharpe', 'median'),
        short_annual_return_mean=('short_mean', 'mean'),
        long_short_annual_return_mean=('long_short_mean', 'mean'),
    )
    paths.to_csv(results / 'peak_h5_paths.csv', index=False)
    summary.to_csv(results / 'peak_h5_comparison.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
