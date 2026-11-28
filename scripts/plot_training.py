#!/usr/bin/env python3
"""Export the existing v6 adaptation training curves without changing the raw log."""
import csv
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'data/cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    source = ROOT/'data/existing/v6_training/metrics/progress.csv'
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for axis, key, title, ylabel in zip(axes, ['rollout/ep_rew_mean', 'rollout/success_rate'],
                                      ['Mean episode return', 'Training success rate'], ['Return', 'Fraction']):
        valid = [r for r in rows if r[key]]
        axis.plot([int(r['time/total_timesteps']) for r in valid], [float(r[key]) for r in valid],
                  color='#167D9A', linewidth=2)
        axis.set(title=title, xlabel='Additional v6 training steps', ylabel=ylabel)
        axis.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
        axis.grid(alpha=.2)
    axes[1].set_ylim(0, 1.05)
    figure.suptitle('v6 speed adaptation from a v5 checkpoint (200,704 additional steps)', fontsize=15)
    figure.text(.5, -.015, 'Training rolling statistics. Separate held-out evaluation is required.', ha='center', fontsize=10)
    destination = ROOT/'image/training/v6_adaptation_curve.png'
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches='tight')
    figure.savefig(destination.with_suffix('.svg'), bbox_inches='tight')
    plt.close(figure)
    print(destination)


if __name__ == '__main__':
    main()
