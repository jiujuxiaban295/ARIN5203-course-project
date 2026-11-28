"""Offline verification of the final deliverable. No training, no network access.

    python tools/verify_final.py                    # verify everything
    python tools/verify_final.py --write-manifest   # (re)write FINAL_MANIFEST_SHA256.json, then verify

Checks:
 1. frozen data snapshot (tools/check_frozen_data.py);
 2. freeze manifest: protocol, scaler and all 15 checkpoints unchanged; one test access;
 3. frozen checkpoints reproduce the saved test weekly weights by inference;
 4. every validation and test metric recomputes from the daily rows;
 5. the planned bootstrap statistics recompute exactly from the frozen protocol;
 6. the report tables and number macros regenerate identically from the result files;
 7. FINAL_MANIFEST_SHA256.json matches every listed file.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tools')); sys.path.insert(0, str(ROOT/'final_report'))
import numpy as np
import pandas as pd
import torch
import check_frozen_data
import final_experiment as fe
from final_proposal_experiment import weekly_samples
from transformer_baseline import infer

RUN = ROOT/'outputs/final/v1_50ep'
ATTEMPT = RUN/'test/attempt1'
MANIFEST = ROOT/'FINAL_MANIFEST_SHA256.json'
COVERED = ['*.py', 'requirements*.txt', 'README.md', 'tools/*.py', 'docs/FINAL_*.md',
           'data/final_proposal/*', 'sources/*', 'outputs/final/v1_50ep/**/*',
           'final_report/*.tex', 'final_report/*.py', 'final_report/*.sty', 'final_report/final_report.pdf',
           'final_report/*.md', 'final_report/figures/*', 'final_report/tables/*']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        raise SystemExit(1)


def daily_metrics(path):
    daily = pd.read_csv(path)
    rows = []
    for (m, s, c), g in daily.groupby(['method', 'seed', 'cost_bps'], sort=False):
        r = g.net_return.to_numpy(); ex = r - g.rf_return.to_numpy(); value = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.maximum(value, 1))
        rows.append(dict(method=m, seed=s, cost_bps=c, days=len(r),
                         annualized_net_return=value[-1]**(252/len(r)) - 1,
                         annualized_volatility=r.std(ddof=1)*np.sqrt(252),
                         net_sharpe=ex.mean()/ex.std(ddof=1)*np.sqrt(252), max_drawdown=(1 - value/peak).max(),
                         mean_weekly_turnover=g.turnover.to_numpy()[g.rebalanced.to_numpy()].mean()))
    return pd.DataFrame(rows)


def files():
    found = set()
    for pattern in COVERED:
        found |= {p for p in ROOT.glob(pattern) if p.is_file() and '__pycache__' not in p.parts}
    return sorted(str(p.relative_to(ROOT)) for p in found if p != MANIFEST)


def main():
    if '--write-manifest' in sys.argv:
        MANIFEST.write_text(json.dumps({f: sha(ROOT/f) for f in files()}, indent=1) + '\n')
        print(f'wrote {MANIFEST.name} ({len(files())} files)')

    check_frozen_data.main()

    manifest = json.loads((RUN/'freeze_manifest.json').read_text())
    check('protocol unchanged since freeze', sha(RUN/'experiment_protocol.json') == manifest['protocol_sha256'])
    check('scaler unchanged since freeze', sha(RUN/'scaler.json') == manifest['scaler_sha256'])
    check('15 checkpoints unchanged since freeze', len(manifest['checkpoints']) == 15 and
          all(sha(RUN/c['checkpoint']) == c['sha256'] for c in manifest['checkpoints']))
    log = [json.loads(line) for line in (RUN/'test_access_log.jsonl').read_text().splitlines()]
    check('single test access, no source change', len(log) == 1 and log[0]['changed_sources'] == [],
          log[0]['accessed_at'])

    close, opening, rates = fe.load_data()
    mean, std = fe.load_scaler(RUN/'scaler.json')
    x, y, schedule, _, _ = weekly_samples(close, opening, splits=('test',), scaler=(mean, std))
    x = fe.DeepDowSamples(x, y, schedule.execution_date).x[:]
    saved = pd.read_csv(ATTEMPT/'test_weekly_weights.csv')
    worst = 0.
    for item in manifest['checkpoints']:
        state = torch.load(RUN/item['checkpoint'], weights_only=True)
        model = fe.make_model(state['arch']); model.load_state_dict(state['state_dict'])
        stored = saved[(saved.method == item['method']) & (saved.seed == item['seed'])][fe.ASSETS].to_numpy()
        worst = max(worst, np.abs(infer(model, x) - stored).max())
    check('checkpoint inference reproduces test weights', worst < 1e-6, f'max abs diff {worst:.1e}')

    for split, daily, saved_metrics in [('validation', RUN/'validation_daily_returns.csv', RUN/'validation_metrics.csv'),
                                        ('test', ATTEMPT/'test_daily_returns.csv', ATTEMPT/'test_metrics.csv')]:
        ours = daily_metrics(daily).merge(pd.read_csv(saved_metrics), on=['method', 'seed', 'cost_bps'], suffixes=('', '_saved'))
        cols = ['annualized_net_return', 'annualized_volatility', 'net_sharpe', 'max_drawdown', 'mean_weekly_turnover']
        diff = max(np.abs(ours[c] - ours[c + '_saved']).max() for c in cols)
        check(f'{split} metrics recompute from daily rows', diff < 1e-10 and len(ours) == 54 if split == 'test' else diff < 1e-10,
              f'{len(ours)} rows, max abs diff {diff:.1e}')

    daily = pd.read_csv(ATTEMPT/'test_daily_returns.csv', parse_dates=['date'])
    redo = fe.statistics(daily, manifest['statistics'], manifest['protocol']['seeds'], manifest['baselines'])
    saved = pd.read_csv(ATTEMPT/'bootstrap_results.csv')
    numeric = ['delta', 'se', 'ci_low', 'ci_high', 'p_value', 'holm_p_value']
    diff = np.nanmax(np.abs(redo[numeric].to_numpy(float) - saved[numeric].to_numpy(float)))
    check('bootstrap statistics recompute from frozen protocol', diff < 1e-12, f'{len(saved)} rows, max abs diff {diff:.1e}')

    import make_final_figures as mf
    with tempfile.TemporaryDirectory() as tmp:
        mf.FIG, mf.TAB = Path(tmp)/'figures', Path(tmp)/'tables'
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            mf.main()
        names = ['main_results.tex', 'inference.tex', 'yearly.tex', 'spy_diagnostic.tex', 'numbers.tex']
        same = [name for name in names if (mf.TAB/name).read_text() == (ROOT/'final_report/tables'/name).read_text()]
    check('report tables and numbers regenerate identically', len(same) == len(names), ', '.join(same))

    if MANIFEST.exists():
        listed = json.loads(MANIFEST.read_text())
        bad = [f for f, digest in listed.items() if not (ROOT/f).exists() or sha(ROOT/f) != digest]
        check(f'{MANIFEST.name} hashes', not bad, f'{len(listed)} files' + (f'; mismatched {bad[:5]}' if bad else ''))
    else:
        check(f'{MANIFEST.name} present', False, 'run with --write-manifest')
    import verify_supplementary  # level-1 checks too: post-hoc SPY metrics, PyTorch-free bootstrap path
    verify_supplementary.main()
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
