"""Plot all pre-specified operating points, without selecting by outcome."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(path):
    with (path/'deployment.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['dataset']=='all']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    for ax, metric in zip(axes, ('J1', 'String')):
        for method, color in zip(('dataset', 'random', 'L5', 'L1', 'L6'),
                                 ('#19436d', '#7b8793', '#9072bb', '#14856e', '#cf4929')):
            line = [r for r in rows if r['metric']==metric and r['method']==method]
            x, y = ([float(r[k]) for r in line] for k in ('tokens', 'acc'))
            ax.plot(x, y, '.-', color=color, label=method, lw=2.5 if method=='L6' else 1.4)
            if method=='L6':
                ax.scatter(x[4], y[4], s=95, facecolors='none', edgecolors=color, lw=2, zorder=5)
        ax.set_xscale('log')
        ax.set_title('J1 · uncalibrated' if metric=='J1' else 'String Acc')
        ax.set_xlabel('Mean Reader input tokens (log scale)')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.18)
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].set_ylabel('Original-order accuracy')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=5, frameon=False)
    with (path/'cost.png').open('xb') as f:
        fig.savefig(f, dpi=160, format='png')


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
