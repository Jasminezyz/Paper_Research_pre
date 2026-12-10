"""Reproduce Table 9 and decompose the return of the short leg."""
import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_repro.markets import MarketGenerator
from portfolio_repro.strategy import backtest, block_sample, statistics

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'portfolio-repro-mpl'))

PAPER = {'train': (1.15, .75), 'test': (.67, .77),
         'bootstrap': (1.09, .70), 'gan': (1.02, .08)}


def evaluate(frame, source, path_id, windows, records, histories):
    for h in windows:
        pnl = backtest(frame, h)
        records.append(dict(source=source, path=path_id, h=h, **statistics(pnl)))
        if source in ('train', 'test'):
            histories.append(pnl.assign(source=source, h=h))


def write_results(output, records, histories):
    frame = pd.DataFrame(records)
    frame.to_csv(output / 'path_metrics.csv', index=False)
    pd.concat(histories).rename_axis('date').to_csv(output / 'historical_daily.csv')
    comparison = []
    for source, group in frame[frame.h == 5].groupby('source', sort=False):
        for leg, reference in zip(('long', 'short', 'long_short'),
                                  (PAPER[source][0], np.nan, PAPER[source][1])):
            s = group[f'{leg}_sharpe']
            comparison.append(dict(source=source, leg=leg, paths=len(s), paper=reference,
                                   sharpe=s.median(), p025=s.quantile(.025) if len(s)>1 else np.nan,
                                   p975=s.quantile(.975) if len(s)>1 else np.nan))
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(output / 'table9_h5.csv', index=False)
    summary = frame.drop(columns='path').groupby(['source','h'], sort=False).mean()
    summary.to_csv(output / 'leg_diagnostics.csv')
    return summary


def plot(output, metrics, paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    h5 = metrics.xs(5, level='h')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout='constrained')
    for ax, col, title in zip(axes, ['long_mean','short_mean','long_short_vol'],
                              ['Long leg return', 'Short leg return (signed)', 'Long–short volatility']):
        values = 100*h5[col]
        ax.bar(range(len(values)), values, color=['#33658a','#73a6ad','#e8a04d','#8b638d'][:len(values)])
        ax.set_xticks(range(len(values)), values.index, rotation=25)
        for position, source in enumerate(values.index):
            sample = paths.loc[(paths.source == source) & (paths.h == 5), col]
            if len(sample) > 1:
                low, high = 100 * sample.quantile([.025, .975])
                ax.vlines(position, low, high, color='#202020', linewidth=1.1)
                ax.hlines([low, high], position-.07, position+.07, color='#202020', linewidth=1.1)
        ax.axhline(0, color='#444', lw=.7)
        ax.set_title(title)
        ax.set_ylabel('Annualized %')
    fig.suptitle('Five-day reversal · bars show means, whiskers span 95% of simulated paths')
    fig.savefig(output / 'leg_diagnostics.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('.reference/data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--paths', type=int, default=100)
    parser.add_argument('--windows', nargs='+', type=int, default=[1, 5, 21, 61])
    parser.add_argument('--seed', type=int, default=20261209)
    args = parser.parse_args()
    if args.paths < 1 or 5 not in args.windows or min(args.windows) < 1:
        parser.error('Use at least one path and positive windows including 5')
    args.output.mkdir(parents=True, exist_ok=True)
    train, test = [pd.read_csv(args.data / name, index_col=0, parse_dates=True)
                   for name in ('returns_df.csv','test_data.csv')]
    pd.testing.assert_index_equal(train.columns, test.columns)
    for frame in (train, test):
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError('Expected unique ordered dates')
    keep = test.notna().all()
    if not np.isfinite(train.to_numpy()).all() or train.index[-1] >= test.index[0]:
        raise ValueError('Unexpected training data or split')
    trade = train.loc[:, keep]
    records, histories = [], []
    for source, data in [('train', trade), ('test', test.loc[:, keep])]:
        evaluate(data, source, 0, args.windows, records, histories)
    boot_rng, gan_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2)]
    for i in range(args.paths):
        evaluate(block_sample(trade, boot_rng), 'bootstrap', i, args.windows, records, histories)
    print('History and bootstrap complete', flush=True)
    generator = MarketGenerator(args.data, train)
    gan_quality = []
    for start in range(0, args.paths, 10):
        size = min(10, args.paths-start)
        paths = generator.simulate_batch(len(train), size, gan_rng)
        for j, values in enumerate(paths):
            data = pd.DataFrame(values[:, keep], columns=trade.columns, index=trade.index)
            gan_quality.append(dict(path=start+j, minimum_return=float(data.min().min()),
                                    at_or_below_minus_one=int((data.to_numpy() <= -1).sum())))
            evaluate(data, 'gan', start+j, args.windows, records, histories)
        print(f'GAN paths {start+size}/{args.paths}', flush=True)
    pd.DataFrame(gan_quality).to_csv(args.output / 'gan_return_checks.csv', index=False)
    summary = write_results(args.output, records, histories)
    plot(args.output, summary, pd.DataFrame(records))
    print(summary.xs(5, level='h').round(4).to_string())


if __name__ == '__main__':
    main()
