"""Level-1 verification that runs INSIDE the unpacked supplementary ZIP.

    python tools/verify_supplementary.py

Needs only numpy, pandas and matplotlib (requirements-supplementary.txt): no PyTorch, no DeepDow, no
raw price files, no checkpoints, no network. It checks that, from the saved daily rows alone,
 1. every validation, test and post-hoc SPY metric recomputes;
 2. the planned bootstrap statistics recompute exactly from the protocol stored in the freeze manifest;
 3. the report tables and in-text numbers regenerate identically;
 4. every file matches SUPPLEMENTARY_SHA256.json (when run inside the ZIP).
Checking checkpoint inference, data hashes or retraining needs the full repository
(tools/verify_final.py).
"""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'final_report'))
import numpy as np
import pandas as pd
import sharpe_inference

RUN = ROOT/'outputs/final/v1_50ep'
ATTEMPT = RUN/'test/attempt1'
SUPPLEMENT_MANIFEST = ROOT/'SUPPLEMENTARY_SHA256.json'
METRICS = ['annualized_net_return', 'annualized_volatility', 'net_sharpe', 'max_drawdown', 'mean_weekly_turnover']


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        raise SystemExit(1)


def daily_metrics(path):
    rows = []
    for (m, s, c), g in pd.read_csv(path).groupby(['method', 'seed', 'cost_bps'], sort=False):
        r = g.net_return.to_numpy(); ex = r - g.rf_return.to_numpy(); value = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.maximum(value, 1))
        rows.append(dict(method=m, seed=s, cost_bps=c, annualized_net_return=value[-1]**(252/len(r)) - 1,
                         annualized_volatility=r.std(ddof=1)*np.sqrt(252),
                         net_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252), max_drawdown=(1 - value/peak).max(),
                         mean_weekly_turnover=g.turnover.to_numpy()[g.rebalanced.to_numpy()].mean()))
    return pd.DataFrame(rows)


def planned_statistics(daily, spec, seeds, baselines):
    """Same contrasts and settings as final_experiment.statistics, without importing PyTorch."""
    def side(method, sign):
        return {f'{method}|-1': sign} if method in baselines else {f'{method}|{s}': sign/len(seeds) for s in seeds}
    planned = [(fam, sharpe_inference.Comparison(i['name'], dict(side(i['a'], 1.), **side(i['b'], -1.))))
               for fam, items in [('primary', [spec['primary']]), ('secondary', spec['secondary']),
                                  ('exploratory', spec['exploratory'])] for i in items]
    p = spec['primary']
    planned += [('per_seed', sharpe_inference.Comparison(f"{p['name']} (seed {s})", {f"{p['a']}|{s}": 1., f"{p['b']}|{s}": -1.}))
                for s in seeds]
    settings = [(spec['primary_cost_bps'], spec['block_size'])]
    settings += [(c, spec['block_size']) for c in spec['sensitivity_cost_bps']]
    settings += [(spec['primary_cost_bps'], b) for b in spec['block_size_sensitivity']]
    out = []
    for cost, block in settings:
        part = daily[daily.cost_bps == cost]
        returns, rf = {}, None
        for (method, seed), rows in part.groupby(['method', 'seed']):
            rows = rows.set_index('date').sort_index()
            returns[f'{method}|{seed}'] = rows.net_return
            rf = rows.rf_return if rf is None else rf
        table = sharpe_inference.run(returns, rf, [c for _, c in planned], block, spec['repetitions'],
                                     spec['random_seed'], spec['alpha'])
        table.insert(0, 'family', [f for f, _ in planned]); table.insert(1, 'cost_bps', cost)
        secondary = table.family.eq('secondary')
        table['holm_p_value'] = np.nan
        table.loc[secondary, 'holm_p_value'] = sharpe_inference.holm(table.loc[secondary, 'p_value'])
        out.append(table)
    return pd.concat(out, ignore_index=True)


def main():
    for split, daily, saved in [('validation', RUN/'validation_daily_returns.csv', RUN/'validation_metrics.csv'),
                                ('test', ATTEMPT/'test_daily_returns.csv', ATTEMPT/'test_metrics.csv'),
                                ('post-hoc SPY', RUN/'posthoc/spy_buy_and_hold_daily_returns.csv',
                                 RUN/'posthoc/spy_buy_and_hold_metrics.csv')]:
        ours = daily_metrics(daily).merge(pd.read_csv(saved), on=['method', 'seed', 'cost_bps'], suffixes=('', '_saved'))
        diff = max(np.abs(ours[c] - ours[c + '_saved']).max() for c in METRICS)
        check(f'{split} metrics recompute from daily rows', diff < 1e-10, f'{len(ours)} rows, max abs diff {diff:.1e}')

    manifest = json.loads((RUN/'freeze_manifest.json').read_text())
    daily = pd.read_csv(ATTEMPT/'test_daily_returns.csv', parse_dates=['date'])
    redo = planned_statistics(daily, manifest['statistics'], manifest['protocol']['seeds'], manifest['baselines'])
    saved = pd.read_csv(ATTEMPT/'bootstrap_results.csv')
    cols = ['delta', 'se', 'ci_low', 'ci_high', 'p_value', 'holm_p_value']
    diff = np.nanmax(np.abs(redo[cols].to_numpy(float) - saved[cols].to_numpy(float)))
    check('bootstrap statistics recompute from the frozen protocol', len(redo) == len(saved) and diff < 1e-12,
          f'{len(saved)} rows, max abs diff {diff:.1e}')

    import make_final_figures as mf
    with tempfile.TemporaryDirectory() as tmp:
        mf.FIG, mf.TAB = Path(tmp)/'figures', Path(tmp)/'tables'
        with contextlib.redirect_stdout(io.StringIO()):
            mf.main()
        names = ['main_results.tex', 'inference.tex', 'yearly.tex', 'spy_diagnostic.tex', 'numbers.tex']
        same = [n for n in names if (mf.TAB/n).read_text() == (ROOT/'final_report/tables'/n).read_text()]
    check('report tables and in-text numbers regenerate identically', len(same) == len(names), ', '.join(same))

    if SUPPLEMENT_MANIFEST.exists():
        listed = json.loads(SUPPLEMENT_MANIFEST.read_text())
        bad = [f for f, d in listed.items() if not (ROOT/f).exists() or
               hashlib.sha256((ROOT/f).read_bytes()).hexdigest() != d]
        check('SUPPLEMENTARY_SHA256.json hashes', not bad, f'{len(listed)} files' + (f'; mismatched {bad[:5]}' if bad else ''))
    else:
        print('SKIP  SUPPLEMENTARY_SHA256.json (only present inside the ZIP)')
    print('ALL LEVEL-1 CHECKS PASSED')


if __name__ == '__main__':
    main()
