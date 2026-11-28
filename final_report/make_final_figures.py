"""Figures, LaTeX tables and number macros for the final report, from saved result files only.

    python final_report/make_final_figures.py

Every metric is recomputed from the daily rows (test_daily_returns.csv / validation_daily_returns.csv);
tools/verify_final.py checks the recomputation against the saved metric files. No training, no data
download, no test-period access beyond reading the committed attempt-1 files. Raw price files are not
read: the two asset-return facts and the post-hoc SPY diagnostic come from outputs/final/v1_50ep/posthoc/
(written by tools/posthoc_spy_benchmark.py), so this script also runs inside the supplementary ZIP.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT/'outputs/final/v1_50ep'
ATTEMPT = RUN/'test/attempt1'
POSTHOC = RUN/'posthoc'
FIG, TAB = HERE/'figures', HERE/'tables'
ASSETS = ['SPY', 'EFA', 'EEM', 'IEF', 'TLT', 'GLD']
NEURAL = ['Return only', 'Risk', 'Turnover', 'Risk + Turnover', 'LSTM']
BASELINES = ['Equal Weight', 'Minimum Variance', 'Mean Variance']
METHODS = NEURAL + BASELINES
# Validated categorical palette (8 slots, fixed order = fixed entity); baselines also dashed.
COLOR = dict(zip(METHODS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']))
DASH = {m: (0, (4, 2)) if m in BASELINES else '-' for m in METHODS}
LABEL = {'Return only': 'Return only', 'Risk': 'Risk', 'Turnover': 'Turnover', 'Risk + Turnover': 'Risk+Turnover',
         'LSTM': 'LSTM', 'Equal Weight': 'Equal weight', 'Minimum Variance': 'Min. variance',
         'Mean Variance': 'Mean-variance'}
ASSET_COLOR = dict(zip(ASSETS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6']))
INK, MUTED, GRID, SURFACE = '#1f1f1e', '#6b6a66', '#e4e3df', '#ffffff'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5,
                     'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'legend.frameon': False, 'savefig.facecolor': SURFACE})


def metrics(g):
    r, ex = g.net_return.to_numpy(), g.net_return.to_numpy() - g.rf_return.to_numpy()
    value = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.maximum(value, 1))
    return dict(annualized_net_return=value[-1]**(252/len(r)) - 1,
                annualized_volatility=r.std(ddof=1)*np.sqrt(252),
                net_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252),
                max_drawdown=(1 - value/peak).max(),
                mean_weekly_turnover=g.turnover.to_numpy()[g.rebalanced.to_numpy()].mean())


def table(daily):
    rows = [dict(method=m, seed=s, cost_bps=c, **metrics(g))
            for (m, s, c), g in daily.groupby(['method', 'seed', 'cost_bps'], sort=False)]
    return pd.DataFrame(rows)


def style(ax):
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)


def end_labels(ax, ends):
    """Direct labels at line ends, nudged apart so they never overlap."""
    ends = sorted(ends, key=lambda e: e[1])
    lo, hi = ax.get_ylim(); gap = (hi - lo)*.055
    placed = []
    for name, y in ends:
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(LABEL[name], xy=(1.005, y), xycoords=('axes fraction', 'data'), fontsize=7,
                    color=INK, va='center')


def seed_paths(daily, method, cost, column):
    part = daily[(daily.method == method) & (daily.cost_bps == cost)]
    return part.pivot(index='date', columns='seed', values=column)


def fig_wealth(daily):
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 3.9), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    groups = [('(a) Transformer objectives', ['Return only', 'Risk', 'Turnover', 'Risk + Turnover', 'Equal Weight']),
              ('(b) Against baselines', ['Risk + Turnover', 'LSTM', 'Equal Weight', 'Minimum Variance', 'Mean Variance'])]
    for col, (title, names) in enumerate(groups):
        ends = []
        for m in names:
            value = seed_paths(daily, m, 10, 'net_value')
            mean = value.mean(axis=1)
            axes[0, col].plot(mean.index, mean, color=COLOR[m], ls=DASH[m], lw=1.3)
            if value.shape[1] > 1:
                axes[0, col].fill_between(mean.index, value.min(axis=1), value.max(axis=1),
                                          color=COLOR[m], alpha=.12, lw=0)
            dd = seed_paths(daily, m, 10, 'drawdown').mean(axis=1)
            axes[1, col].plot(dd.index, -dd, color=COLOR[m], ls=DASH[m], lw=1.1)
            ends.append((m, mean.iloc[-1]))
        axes[0, col].set_title(title, color=INK, loc='left')
        axes[0, col].axhline(1, color=MUTED, lw=.6)
        end_labels(axes[0, col], ends)
    axes[0, 0].set_ylabel('Net value (10 bps)'); axes[1, 0].set_ylabel('Drawdown')
    for ax in axes.flat:
        style(ax); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.legend(*legend_handles(), ncol=8, loc='lower center', fontsize=6.5, bbox_to_anchor=(.5, -.01),
               handlelength=2.2, columnspacing=1.)
    fig.tight_layout(w_pad=4.5, rect=(0, .05, 1, 1))
    save(fig, 'test_wealth')


def legend_handles(methods=METHODS):
    handles = [plt.Line2D([], [], color=COLOR[m], ls=DASH[m], lw=1.4) for m in methods]
    return handles, [LABEL[m] for m in methods]


def fig_val_vs_test(val, test):
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    v = val[val.cost_bps == 10].set_index(['method', 'seed']).net_sharpe
    t = test[test.cost_bps == 10].set_index(['method', 'seed']).net_sharpe
    lo, hi = -.6, 1.65
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=1, zorder=0)
    ax.axhline(0, color=MUTED, lw=.6); ax.axvline(0, color=MUTED, lw=.6)
    for m in METHODS:
        x, y = v.loc[m], t.loc[m]
        ax.scatter(x, y, s=26 if m in NEURAL else 34, marker='o' if m in NEURAL else 's', color=COLOR[m],
                   edgecolor='white', linewidth=1, label=LABEL[m], zorder=3)
    ax.set(xlim=(lo, hi), ylim=(-.6, .9), xlabel='Validation net excess Sharpe (2018-20)',
           ylabel='Test net excess Sharpe (2021-25)')
    ax.text(hi - .05, hi - .9, 'y = x', color=MUTED, fontsize=7, ha='right')
    style(ax)
    ax.legend(fontsize=6.5, ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.0), handletextpad=.2, columnspacing=.8)
    fig.tight_layout()
    save(fig, 'val_vs_test')


def fig_costs(test):
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for m in METHODS:
        mean = test[test.method == m].groupby('cost_bps').net_sharpe.mean()
        ax.plot(mean.index, mean, color=COLOR[m], ls=DASH[m], lw=1.3, marker='o', ms=3.5, mec='white', mew=.8)
    ax.axhline(0, color=MUTED, lw=.6)
    ax.set(xticks=[0, 10, 25], xlabel='Transaction cost (bps per traded dollar)', ylabel='Test net excess Sharpe (seed mean)')
    style(ax)
    ax.legend(*legend_handles(), fontsize=6.5, loc='center left', bbox_to_anchor=(1.0, .5), handlelength=2.2)
    fig.tight_layout()
    save(fig, 'cost_sensitivity')


def fig_weights(weights):
    names = ['Return only', 'Turnover', 'Risk + Turnover', 'LSTM']
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.9), sharey=True)
    for ax, m in zip(axes, names):
        w = weights[weights.method == m].groupby('execution_date')[ASSETS].mean()
        ax.stackplot(w.index, w.T.to_numpy(), colors=[ASSET_COLOR[a] for a in ASSETS], step='post', linewidth=0)
        ax.set_title(LABEL[m], color=INK, loc='left')
        ax.set_ylim(0, 1); ax.margins(x=0)
        ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        style(ax)
    axes[0].set_ylabel('Weight')
    handles = [plt.Rectangle((0, 0), 1, 1, color=ASSET_COLOR[a]) for a in ASSETS]
    fig.legend(handles, ASSETS, ncol=6, loc='lower center', fontsize=7, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .1, 1, 1))
    save(fig, 'test_weights')


def save(fig, name):
    fig.savefig(FIG/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG/f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def pm(values, scale=1., digits=3, pct=False):
    values = np.asarray(values, dtype=float)*scale
    unit = r'\%' if pct else ''
    if len(values) == 1:
        return f'{values[0]:.{digits}f}{unit}'
    return f'{values.mean():.{digits}f}{unit}\\,$\\pm$\\,{values.std(ddof=1):.{digits}f}'


def tab_main(val, test):
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & Val. & \multicolumn{5}{c}{Test 2021--2025, 10 bps} \\ \cmidrule(lr){3-7}',
             r'Method & Sharpe & Ann. return & Volatility & Sharpe & Max DD & Turnover \\', r'\midrule']
    for m in METHODS:
        if m == 'Equal Weight':
            lines.append(r'\midrule')
        v = val[(val.method == m) & (val.cost_bps == 10)]
        t = test[(test.method == m) & (test.cost_bps == 10)]
        lines.append(' & '.join([LABEL[m], pm(v.net_sharpe, digits=2), pm(t.annualized_net_return, 100, 1, True),
                                 pm(t.annualized_volatility, 100, 1, True), pm(t.net_sharpe, digits=2),
                                 pm(t.max_drawdown, 100, 1, True), f'{t.mean_weekly_turnover.mean():.2f}']) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (TAB/'main_results.tex').write_text('\n'.join(lines) + '\n')


def tab_inference(boot):
    main = boot[(boot.setting == 'primary')]
    def cost(row_name, c):
        r = boot[(boot.comparison == row_name) & (boot.cost_bps == c) & (boot.block_size == 20)].iloc[0]
        return f'{r.delta_annualized:+.2f}'
    lines = [r'\begin{tabular}{lccccc}', r'\toprule',
             r'Contrast (10 bps) & $\hat\Delta$ & 95\% CI & $p$ & Holm $p$ & $\hat\Delta$ at 0\,/\,25 bps \\', r'\midrule']
    for fam in ['primary', 'secondary', 'exploratory', 'per_seed']:
        part = main[main.family == fam]
        if fam != 'primary':
            lines.append(r'\midrule')
        for _, r in part.iterrows():
            name = r.comparison.replace('Risk + Turnover', 'R+T').replace('Return only', 'Ret. only')
            name = name.replace('Equal Weight', 'Equal wt.').replace('Minimum Variance', 'Min. var.')
            name = name.replace('Mean Variance', 'Mean-var.').replace(' vs ', ' vs.\\ ')
            holm = f'{r.holm_p_value:.2f}' if fam == 'secondary' else '--'
            sens = f'{cost(r.comparison, 0)}\\,/\\,{cost(r.comparison, 25)}' if fam != 'per_seed' else '--'
            lines.append(f'{name} & {r.delta_annualized:+.2f} & [{r.ci_low_annualized:+.2f}, {r.ci_high_annualized:+.2f}] '
                         f'& {r.p_value:.2f} & {holm} & {sens} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (TAB/'inference.tex').write_text('\n'.join(lines) + '\n')


def tab_yearly(daily):
    part = daily[daily.cost_bps == 10].copy()
    part['year'] = part.date.dt.year
    yearly = part.groupby(['method', 'seed', 'year']).net_return.apply(lambda r: np.prod(1 + r) - 1)
    yearly = yearly.groupby(['method', 'year']).mean().unstack()
    years = list(yearly.columns)
    lines = [r'\begin{tabular}{l' + 'c'*len(years) + '}', r'\toprule',
             'Method & ' + ' & '.join(str(y) for y in years) + r' \\', r'\midrule']
    for m in METHODS:
        lines.append(LABEL[m] + ' & ' + ' & '.join(f'{100*yearly.loc[m, y]:+.1f}' for y in years) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (TAB/'yearly.tex').write_text('\n'.join(lines) + '\n')
    return yearly


def allocation_numbers(val, test, weights):
    neural = lambda df: df[(df.cost_bps == 10) & (df.seed > 0)].set_index(['method', 'seed']).net_sharpe
    v, t = neural(val), neural(test)
    t = t.loc[v.index]
    rho = v.rank().corr(t.rank())
    mean_w = weights.groupby('method')[ASSETS].mean()
    assets = pd.read_csv(POSTHOC/'asset_period_returns.csv', index_col='asset')
    return dict(Spearman=f'{rho:.2f}', TurnSPY=f"{100*mean_w.loc['Turnover', 'SPY']:.0f}",
                RTTLT=f"{100*mean_w.loc['Risk + Turnover', 'TLT']:.0f}", LSTMTLT=f"{100*mean_w.loc['LSTM', 'TLT']:.0f}",
                RTSPY=f"{100*mean_w.loc['Risk + Turnover', 'SPY']:.0f}", RiskTLT=f"{100*mean_w.loc['Risk', 'TLT']:.0f}",
                RetTLT=f"{100*mean_w.loc['Return only', 'TLT']:.0f}",
                TLTValidation=f"{100*assets.loc['TLT', 'end2017_to_end2020']:.0f}",
                SPYValidation=f"{100*assets.loc['SPY', 'end2017_to_end2020']:.0f}", MinVarIEF=f"{100*mean_w.loc['Minimum Variance', 'IEF']:.0f}",
                MVOGLD=f"{100*mean_w.loc['Mean Variance', 'GLD']:.0f}",
                TLTTwentyTwo=f"{100*assets.loc['TLT', 'calendar_2022']:.0f}",
                SPYTwentyTwo=f"{100*assets.loc['SPY', 'calendar_2022']:.0f}",
                TLTTotal=f"{100*assets.loc['TLT', 'end2020_to_end2025']:.0f}",
                SPYTotal=f"{100*assets.loc['SPY', 'end2020_to_end2025']:.0f}")


def tab_spy(test):
    """Post-hoc descriptive diagnostic: Turnover arm vs SPY buy-and-hold on the identical backtest."""
    spy = table(pd.read_csv(POSTHOC/'spy_buy_and_hold_daily_returns.csv', parse_dates=['date', 'period_start']))
    spy.to_csv(TAB/'recomputed_spy_metrics.csv', index=False)
    rows = [('Turnover', test[test.method == 'Turnover']), ('SPY buy-and-hold', spy),
            ('Equal weight', test[test.method == 'Equal Weight'])]
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & \multicolumn{4}{c}{10 bps} & \multicolumn{2}{c}{Sharpe} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-7}',
             r'Strategy & Ann. ret. & Vol. & Sharpe & Max DD & 0 bps & 25 bps \\', r'\midrule']
    for name, df in rows:
        at = lambda c: df[df.cost_bps == c]
        lines.append(' & '.join([name, pm(at(10).annualized_net_return, 100, 1, True),
                                 pm(at(10).annualized_volatility, 100, 1, True), pm(at(10).net_sharpe, digits=2),
                                 pm(at(10).max_drawdown, 100, 1, True), pm(at(0).net_sharpe, digits=2),
                                 pm(at(25).net_sharpe, digits=2)]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (TAB/'spy_diagnostic.tex').write_text('\n'.join(lines) + '\n')
    turn = test[(test.method == 'Turnover') & (test.cost_bps == 10)]
    s10 = spy[spy.cost_bps == 10].iloc[0]
    return dict(SpySharpe=f'{s10.net_sharpe:.2f}', SpyRet=f'{100*s10.annualized_net_return:.1f}',
                SpyVol=f'{100*s10.annualized_volatility:.1f}', SpyDD=f'{100*s10.max_drawdown:.1f}',
                TurnSharpeMin=f'{turn.net_sharpe.min():.2f}', TurnSharpeMax=f'{turn.net_sharpe.max():.2f}',
                TurnAnnRet=f'{100*turn.annualized_net_return.mean():.1f}',
                TurnSeedsBelowSpy=str(int((turn.net_sharpe < s10.net_sharpe).sum())))


def numbers(val, test, boot, yearly, protocol, extra):
    def mean(df, m, c=10, col='net_sharpe'):
        return df[(df.method == m) & (df.cost_bps == c)][col].mean()
    p = boot[(boot.setting == 'primary') & (boot.family == 'primary')].iloc[0]
    s = boot[boot.setting == 'primary'].set_index('comparison')
    macros = dict(
        PrimDelta=f'{p.delta_annualized:+.2f}', PrimLo=f'{p.ci_low_annualized:+.2f}', PrimHi=f'{p.ci_high_annualized:+.2f}',
        PrimP=f'{p.p_value:.2f}',
        EwDelta=f"{s.loc['Risk + Turnover vs Equal Weight'].delta_annualized:+.2f}",
        EwHolm=f"{s.loc['Risk + Turnover vs Equal Weight'].holm_p_value:.2f}",
        TurnDelta=f"{s.loc['Turnover vs Return only'].delta_annualized:+.2f}",
        TurnP=f"{s.loc['Turnover vs Return only'].p_value:.2f}",
        ValRT=f"{mean(val, 'Risk + Turnover'):.2f}", TestRT=f"{mean(test, 'Risk + Turnover'):.2f}",
        ValLSTM=f"{mean(val, 'LSTM'):.2f}", TestLSTM=f"{mean(test, 'LSTM'):.2f}",
        ValRet=f"{mean(val, 'Return only'):.2f}", TestRet=f"{mean(test, 'Return only'):.2f}",
        ValEW=f"{mean(val, 'Equal Weight'):.2f}", TestEW=f"{mean(test, 'Equal Weight'):.2f}",
        TestTurn=f"{mean(test, 'Turnover'):.2f}", TestTurnZero=f"{mean(test, 'Turnover', 0):.2f}",
        TestTurnHigh=f"{mean(test, 'Turnover', 25):.2f}",
        TestRetZero=f"{mean(test, 'Return only', 0):.2f}", TestRetHigh=f"{mean(test, 'Return only', 25):.2f}",
        TurnRet=f"{mean(test, 'Return only', col='mean_weekly_turnover'):.2f}",
        TurnTurn=f"{mean(test, 'Turnover', col='mean_weekly_turnover'):.2f}",
        VolRet=f"{100*mean(test, 'Return only', col='annualized_volatility'):.1f}",
        VolRisk=f"{100*mean(test, 'Risk', col='annualized_volatility'):.1f}",
        RTMin=f"{test[(test.method == 'Risk + Turnover') & (test.cost_bps == 10)].net_sharpe.min():.2f}",
        RTMax=f"{test[(test.method == 'Risk + Turnover') & (test.cost_bps == 10)].net_sharpe.max():.2f}",
        ParamsT=f"{protocol['parameter_counts']['transformer']:,}", ParamsL=f"{protocol['parameter_counts']['lstm']:,}",
        YearRTTwentyTwo=f"{100*yearly.loc['Risk + Turnover', 2022]:+.1f}", YearEWTwentyTwo=f"{100*yearly.loc['Equal Weight', 2022]:+.1f}")
    macros.update(extra)
    text = ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items() if v)
    (TAB/'numbers.tex').write_text(text)
    return macros


def main():
    FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
    daily = pd.read_csv(ATTEMPT/'test_daily_returns.csv', parse_dates=['date', 'period_start'])
    vdaily = pd.read_csv(RUN/'validation_daily_returns.csv', parse_dates=['date', 'period_start'])
    weights = pd.read_csv(ATTEMPT/'test_weekly_weights.csv', parse_dates=['execution_date'])
    boot = pd.read_csv(ATTEMPT/'bootstrap_results.csv')
    protocol = json.loads((RUN/'experiment_protocol.json').read_text())
    test, val = table(daily), table(vdaily)
    test.to_csv(TAB/'recomputed_test_metrics.csv', index=False)
    val.to_csv(TAB/'recomputed_validation_metrics.csv', index=False)
    fig_wealth(daily); fig_val_vs_test(val, test); fig_costs(test); fig_weights(weights)
    tab_main(val, test); tab_inference(boot)
    yearly = tab_yearly(daily)
    extra = dict(allocation_numbers(val, test, weights), **tab_spy(test))
    macros = numbers(val, test, boot, yearly, protocol, extra)
    print(json.dumps(macros, indent=1))


if __name__ == '__main__':
    main()
