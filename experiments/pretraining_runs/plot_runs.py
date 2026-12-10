"""Overlay pre-training curves of several runs.  # ADDED

Each run is a folder holding the Lightning CSVLogger output copied from the cluster:
    experiments/pretraining_runs/<run_name>/metrics.csv
    experiments/pretraining_runs/<run_name>/hparams.yaml   (optional, used for --x samples)

Usage:
    python experiments/pretraining_runs/plot_runs.py pretrain_8gpu_a10 my_new_run
    python experiments/pretraining_runs/plot_runs.py pretrain_8gpu_a10 my_new_run --x samples --out cmp.png

--x step     optimizer steps (default)
--x samples  spectra seen = step * batch_size * num_devices (fair when GPU count/batch size differ)
--x epoch    epochs (only comparable for runs on the same dataset)

Caveat: the validation set is augmented and is a split of each run's own training set, so val loss
is only directly comparable between runs that use the same dataset and augmentation.
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

PANELS = [
    ('Val loss', 'Val loss (0.8 masked-peak + 0.2 RO)', False),
    ('Val spec1 accuracy', 'Val masked-peak accuracy', False),
    ('Val RO loss', 'Val retention-order loss', False),
    ('Val spec1 loss', 'Val masked-peak loss', False),
    ('Train loss', 'Train loss (smoothed)', True),
    ('lr-Adam', 'Learning rate', False),
]


def read_hparam(run_dir, key):
    """Regex lookup so it works whatever way Lightning serialised the args namespace."""
    f = run_dir / 'hparams.yaml'
    if not f.exists():
        return None
    m = re.search(rf'^\s*{key}:\s*(\S+)\s*$', f.read_text(), flags=re.M)
    return m.group(1) if m else None


def load_run(run_dir):
    df = pd.read_csv(run_dir / 'metrics.csv')
    # Lightning writes train, val and lr values on separate rows -> one row per step.
    df = df.groupby('step', as_index=False).first().sort_values('step')
    return df


def x_values(df, run_dir, mode):
    if mode == 'step':
        return df['step'], 'Step'
    if mode == 'epoch':
        return df['epoch'].ffill(), 'Epoch'
    bs, ndev = read_hparam(run_dir, 'batch_size'), read_hparam(run_dir, 'num_devices')
    if bs is None or ndev is None:
        raise SystemExit(f'{run_dir}: batch_size/num_devices not found in hparams.yaml; use --x step')
    return df['step'] * int(bs) * int(ndev) / 1e6, 'Spectra seen (millions)'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='run folder names (under experiments/pretraining_runs/) or paths')
    p.add_argument('--labels', nargs='+', help='legend labels (default: folder names)')
    p.add_argument('--x', choices=['step', 'samples', 'epoch'], default='step')
    p.add_argument('--smooth', type=int, default=200, help='rolling-mean window (logged rows) for train loss')
    p.add_argument('--out', default=None, help='output image (default: show window)')
    args = p.parse_args()

    run_dirs = [Path(r) if Path(r).is_dir() else HERE / r for r in args.runs]
    labels = args.labels or [d.name for d in run_dirs]
    if len(labels) != len(run_dirs):
        raise SystemExit('--labels must have one entry per run')

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    summary = []
    for run_dir, label in zip(run_dirs, labels):
        df = load_run(run_dir)
        x, xlabel = x_values(df, run_dir, args.x)
        for ax, (col, title, smooth) in zip(axes.flat, PANELS):
            if col not in df:
                continue
            s = df[col]
            mask = s.notna()
            y = s[mask].rolling(args.smooth, min_periods=1).mean() if smooth else s[mask]
            ax.plot(x[mask], y, label=label, lw=1.2)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
        val = df.dropna(subset=['Val loss'])
        last = val.iloc[-1]
        summary.append({
            'run': label,
            'steps': int(df['step'].max()),
            'final val loss': round(last['Val loss'], 4),
            'min val loss': round(val['Val loss'].min(), 4),
            'final val acc': round(last['Val spec1 accuracy'], 4),
            'final val RO': round(last['Val RO loss'], 4),
        })

    for ax in axes.flat:
        ax.grid(alpha=0.3)
    # Zoom loss panels past the chance-level first validation so differences are visible.
    for ax in (axes.flat[0], axes.flat[2], axes.flat[3]):
        lines = [pd.Series(l.get_ydata()) for l in ax.get_lines()]
        if lines:
            lo = min(y.min() for y in lines)
            hi = max(y.quantile(0.98) for y in lines)
            ax.set_ylim(lo - 0.02 * (hi - lo), hi)
    axes.flat[0].legend()
    fig.tight_layout()

    print(pd.DataFrame(summary).to_string(index=False))
    if args.out:
        fig.savefig(args.out, dpi=150)
        print(f'saved {args.out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
