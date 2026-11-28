"""Convergence diagnostics for a final run: training loss and validation Sharpe per epoch.

    python tools/plot_training_curves.py outputs/final/<run_id>

Writes <run>/diagnostics/training_curves.png and convergence_summary.csv. Validation only.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Categorical slots 1-5 (validated: CVD and normal-vision checks pass on the light surface;
# low-contrast slots are relieved by per-panel titles and the summary table).
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
INK, MUTED, GRID = '#1f1f1e', '#6b6a66', '#e4e3df'
STYLES = {42: '-', 43: '--', 44: ':'}


def main(run):
    run = Path(run)
    summary = pd.read_csv(run/'training_summary.csv')
    methods = list(dict.fromkeys(summary.method))
    rows = []
    fig, axes = plt.subplots(2, len(methods), figsize=(3.1*len(methods), 5.6), sharex=True, sharey='row')
    for col, (method, color) in enumerate(zip(methods, COLORS)):
        for _, item in summary[summary.method == method].iterrows():
            history = pd.read_csv(run/Path(item.checkpoint).parent/'training_history.csv')
            style = STYLES.get(int(item.seed), '-')
            axes[0, col].plot(history.epoch, history.net_sharpe, style, color=color, lw=1.6,
                              label=f'seed {int(item.seed)}')
            best = history.loc[history.epoch == item.selected_epoch]
            axes[0, col].plot(best.epoch, best.net_sharpe, 'o', ms=6, color=color, mec='white', mew=1.5)
            axes[1, col].plot(history.epoch, history.loss, style, color=color, lw=1.6)
            last5 = history.tail(5)
            rows.append(dict(method=method, seed=int(item.seed), selected_epoch=int(item.selected_epoch),
                             epochs=int(history.epoch.max()), best_at_last_epoch=bool(item.best_at_last_epoch),
                             best_validation_sharpe=history.net_sharpe.max(),
                             last5_mean_validation_sharpe=last5.net_sharpe.mean(),
                             first_loss=history.loss.iloc[0], last_loss=history.loss.iloc[-1],
                             last5_loss_change=last5.loss.iloc[-1]-last5.loss.iloc[0]))
        axes[0, col].set_title(method, color=INK, fontsize=10)
    axes[0, 0].set_ylabel('Validation net excess Sharpe\n(10 bps; dot = selected epoch)', color=MUTED, fontsize=9)
    axes[1, 0].set_ylabel('Training loss', color=MUTED, fontsize=9)
    axes[0, 0].legend(fontsize=8, frameon=False, loc='lower right')
    for ax in axes.flat:
        ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
        for side in ['top', 'right']: ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']: ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel('Epoch', color=MUTED, fontsize=9)
    fig.suptitle(f'{run.name}: train 2006-2017, validation 2018-2020; each line one seed',
                 color=INK, fontsize=11)
    fig.tight_layout()
    out = run/'diagnostics'; out.mkdir(exist_ok=True)
    fig.savefig(out/'training_curves.png', dpi=170, facecolor='#fcfcfb'); plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out/'convergence_summary.csv', index=False)
    print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
