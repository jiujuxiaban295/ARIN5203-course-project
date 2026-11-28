"""Final experiment entry point. Train and select on 2006-2020, freeze, then evaluate 2021-2025.

    python final_experiment.py train  --run-id RUN [--smoke]
    python final_experiment.py freeze --run-id RUN
    python final_experiment.py test   --run-id RUN [--allow-code-change REASON]
    python final_experiment.py stats  --run-id RUN [--attempt N | --validation-dry-run]

Isolation by construction: `train` only ever receives prices, opens and DTB3 quotes up to
2020-12-31, so nothing after the validation period can reach training, checkpoint choice or
the scaler. `test` refuses to run without a freeze manifest, never trains or selects, checks
every frozen hash, and appends to an access log before computing anything. Each test call
writes to its own attempt folder; earlier attempts are never overwritten.

Reads the frozen snapshot in data/final_proposal; never downloads. The milestone entry
final_proposal_experiment.py and its outputs/final_proposal results stay unchanged.
"""
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sharpe_inference
from baseline import ROOT, target_weights
from deepdow.data import InRAMDataset
from deepdow.layers import SoftmaxAllocator
from transformer_baseline import PortfolioLSTM, PortfolioTransformer, infer
from final_proposal_experiment import (ASSETS, DATA, SPLITS, backtest_weekly, metric, rf_returns,
                                       state_hash, train_candidate, weekly_samples, weeks)

OUT_ROOT = ROOT / 'outputs/final'
VALIDATION_END = SPLITS['validation'][1]
COSTS = [0, 10, 25]
SOURCES = ['final_experiment.py', 'final_proposal_experiment.py', 'baseline.py',
           'transformer_baseline.py', 'transformer_ablation.py', 'sharpe_inference.py']
# Fixed-coefficient ablation; (5, 0.005) is the milestone validation choice, not preregistered.
CANDIDATES = [dict(method='Return only', arch='transformer', risk=0., turnover=0.),
              dict(method='Risk', arch='transformer', risk=5., turnover=0.),
              dict(method='Turnover', arch='transformer', risk=0., turnover=.005),
              dict(method='Risk + Turnover', arch='transformer', risk=5., turnover=.005),
              # Architecture control: same joint objective and coefficients, no separate search.
              dict(method='LSTM', arch='lstm', risk=5., turnover=.005)]
BASELINES = ['Equal Weight', 'Minimum Variance', 'Mean Variance']
MEAN_VARIANCE = dict(grid=[1., 5., 10.], estimation_window_days=60,
                     units='daily simple returns; mu and Sigma both x252 (argmin unchanged by the scale)',
                     objective='min lambda * w\'Sigma w - mu\'w, w >= 0, sum w = 1, SLSQP; failure raises',
                     selection='max validation net excess Sharpe at 10 bps; ties keep the smaller lambda')
DEEPDOW = dict(version='0.2.3',
               components=['deepdow.data.InRAMDataset: holds every weekly sample; all training blocks '
                           'and inference batches are sliced from it',
                           'deepdow.layers.SoftmaxAllocator (analytical, temperature 1): output '
                           'allocation layer of both networks'],
               not_used='DeepDow losses (sample-independent, no turnover), random loaders (break '
                        'contiguous weekly blocks), benchmarks; our backtester and objective are used')
PROTOCOL = dict(seeds=[42, 43, 44], epochs=50, learning_rate=.001, optimizer='Adam',
                block_weeks=26, gradient_clip=1., costs_bps=COSTS, splits=SPLITS,
                candidates=CANDIDATES, baselines=BASELINES,
                checkpoint='max validation net excess Sharpe at 10 bps per model and seed; '
                           'ties keep the earlier epoch',
                seed_aggregation='report every seed; no best-seed selection',
                weekly_rule='first session of calendar week; previous close signal; same-session open execution',
                boundary_rule='exclude any whole weekly target whose start/end lie in different splits',
                initial_holdings='equal weight at the first execution of each evaluated split',
                risk_free='FRED DTB3, strictly prior-date quote, 91-day discount-price accrual proxy',
                mean_variance=MEAN_VARIANCE, deepdow=DEEPDOW,
                models={'transformer': dict(layers=1, d_model=32, heads=4, feedforward=64,
                                            dropout=0., inputs=18, outputs=6),
                        'lstm': dict(layers=1, hidden=32, inputs=18, outputs=6)})
# Statistical protocol, fixed in phase 4 before the test period is opened. Freezing copies it
# into the manifest; the stats command on test results reads only the manifest copy.
STATISTICS = dict(
    method='paired studentized circular-block bootstrap (Ledoit and Wolf 2008, Sec. 3.2.2), '
           'generalized to linear contrasts of Sharpe ratios; implemented in sharpe_inference.py',
    data='daily net returns minus DTB3 accrual on the common evaluation dates; one shared set of '
         'resampled day indices per (cost, block size) for every strategy, seed and the risk-free series',
    statistic='mean over seeds of per-seed daily net excess Sharpe. Neural vs neural: paired by '
              'seed, weights +1/3 and -1/3. Neural vs deterministic baseline: +1/3 per seed, -1 for '
              'the baseline. Reported in daily units and annualized by sqrt(252)',
    original_se='prewhitened Quadratic-Spectral HAC, VAR(1) prewhitening with singular values capped '
                'at 0.97, Andrews (1991) AR(1) automatic bandwidth, factor T/(T-d)',
    bootstrap_se='block-based: l = floor(T/b), zeta_j = b^-1/2 * block sum of centered moments',
    interval='symmetric studentized, Delta +/- q_0.95(|Delta*-Delta|/s*) * s(Delta)',
    p_value='(#{d* >= d} + 1) / (M + 1)',
    primary=dict(name='Risk + Turnover vs Return only', a='Risk + Turnover', b='Return only'),
    secondary=[dict(name=f'Risk + Turnover vs {b}', a='Risk + Turnover', b=b)
               for b in ['Equal Weight', 'Minimum Variance', 'Mean Variance', 'LSTM']],
    secondary_correction='Holm over the four secondary p-values, within each cost and block size',
    exploratory=[dict(name='Risk vs Return only', a='Risk', b='Return only'),
                 dict(name='Turnover vs Return only', a='Turnover', b='Return only')],
    exploratory_note='uncorrected; descriptive ablation contrasts only',
    per_seed='primary contrast for each seed separately (two-series Ledoit-Wolf test), supplementary',
    primary_cost_bps=10, sensitivity_cost_bps=[0, 25],
    block_size=20, block_size_sensitivity=[10, 40], repetitions=4999, random_seed=5203, alpha=.05,
    deviation='fixed block size with sensitivity runs instead of the calibration Algorithm 3.1',
    report_metrics=['annualized net return', 'annualized volatility', 'net excess Sharpe (DTB3)',
                    'maximum drawdown', 'mean weekly turnover'],
    report_aggregation='every seed reported; neural rows also as seed mean and sample SD (SD is not '
                       'a market confidence interval); deterministic baselines as single values; '
                       '0, 10 and 25 bps on the same weight paths',
    interpretation='an interval that covers zero is reported as insufficient evidence of a difference; '
                   'cost scenarios are sensitivity analyses on the same weight paths, not replications')


def make_model(arch):
    allocator = SoftmaxAllocator(temperature=1, formulation='analytical')
    if arch == 'transformer':
        return PortfolioTransformer(dropout=0., n_assets=6, allocator=allocator)
    if arch == 'lstm':
        return PortfolioLSTM(n_assets=6, hidden=32, allocator=allocator)
    raise ValueError(f'Unknown architecture: {arch}')


def parameter_count(arch):
    return sum(p.numel() for p in make_model(arch).parameters())


class DeepDowSamples:
    """Weekly samples stored in deepdow.data.InRAMDataset as (n, 3 channels, 60 days, 6 assets).

    `x[a:b]` and `y[a:b]` slice the DeepDow dataset and convert back to the (n, 60, 18) input and
    (n, 6) weekly target (target channel 0) the models and objective use. Column j of the 18 features is channel j // 6,
    asset j % 6, matching transformer_baseline.features.
    """
    def __init__(self, x, y, dates):
        n = len(x)
        features = x.numpy().reshape(n, 60, 3, 6).transpose(0, 2, 1, 3).copy()
        # InRAMDataset needs as many target channels as input channels; following DeepDow's
        # convention the return target is channel 0, and channels 1-2 are unused zeros.
        targets = np.zeros((n, 3, 1, 6), dtype=np.float32)
        targets[:, 0, 0] = y.numpy()
        self.dataset = InRAMDataset(features, targets, timestamps=list(dates), asset_names=ASSETS)
        self.x, self.y = _View(self.dataset, 'x'), _View(self.dataset, 'y')


class _View:
    def __init__(self, dataset, part):
        self.dataset, self.part = dataset, part

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        features, targets, _, _ = self.dataset[key]
        if self.part == 'x':
            return features.permute(0, 2, 1, 3).reshape(len(features), 60, 18)
        return targets[:, 0, 0]


def slug(candidate):
    return f"{candidate['arch']}_risk{candidate['risk']}_turn{candidate['turnover']}"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_digest(frame):
    return hashlib.sha256(frame.to_csv().encode()).hexdigest()


def data_digest(close, opening, rates, end):
    """Digest of exactly what a stage up to `end` may see."""
    return dict(close=frame_digest(close.loc[:end]), opening=frame_digest(opening.loc[:end]),
                rates=frame_digest(rates.loc[:end]))


def source_hashes():
    return {name: sha256(ROOT / name) for name in SOURCES}


def git_state():
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', *SOURCES], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return dict(head=head, sources_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(head=None, sources_dirty=None)


def now():
    return datetime.now(timezone.utc).isoformat()


def load_data():
    close = pd.read_csv(DATA/'adjusted_close.csv', index_col=0, parse_dates=True)[ASSETS]
    opening = pd.read_csv(DATA/'adjusted_open.csv', index_col=0, parse_dates=True).loc[close.index, ASSETS]
    raw = pd.read_csv(DATA/'fred_dtb3.csv', index_col=0, parse_dates=True)
    rates = pd.to_numeric(raw.iloc[:, 0], errors='coerce')
    assert close.index.is_monotonic_increasing and not close.index.has_duplicates
    assert (close > 0).all().all() and (opening > 0).all().all()
    return close, opening, rates


def file_hashes():
    meta = json.loads((DATA/'metadata.json').read_text())
    return {name: sha256(DATA/name) for name in meta['sha256']}


def schedule_summary(index, schedule):
    """Per-split week counts and dates, plus every boundary-crossing week that was dropped."""
    out = {}
    for name, part in schedule.groupby('split', sort=False):
        out[name] = dict(weeks=len(part), first_execution=str(part.execution_date.iloc[0].date()),
                         last_holding_end=str(part.holding_end.iloc[-1].date()))
    first = pd.Timestamp(SPLITS['train'][0])
    out['excluded_boundary_weeks'] = [
        dict(start=str(index[s].date()), end=str(index[e].date()))
        for s, e, split in weeks(index) if split is None and index[s] >= first]
    return out


def save_scaler(path, mean, std):
    path.write_text(json.dumps(dict(feature_order=[list(c) for c in mean.index],
                                    mean=mean.to_list(), std=std.to_list()), indent=1))


def load_scaler(path):
    saved = json.loads(path.read_text())
    index = pd.MultiIndex.from_tuples([tuple(c) for c in saved['feature_order']])
    return pd.Series(saved['mean'], index=index), pd.Series(saved['std'], index=index)


def baseline_weights(close, schedule, method, risk_aversion=None):
    """Uses the 60 close-to-close returns ending at the signal close."""
    r = close.pct_change(fill_method=None)
    out = []
    for _, w in schedule.iterrows():
        try:
            out.append(target_weights(r.iloc[int(w.start)-60:int(w.start)].to_numpy(), method, risk_aversion))
        except RuntimeError as error:
            raise RuntimeError(f'{method} (lambda={risk_aversion}) failed for execution '
                               f'{w.execution_date.date()}: {error}') from error
    return np.stack(out)


def select_mean_variance(close, opening, schedule, rf, grid):
    """Pick lambda on validation only; returns (lambda, weights, table of every candidate)."""
    rows, paths = [], {}
    for value in grid:
        paths[value] = baseline_weights(close, schedule, 'Mean Variance', value)
        rows.append(dict(risk_aversion=value, **metric(backtest_weekly(opening, schedule, paths[value], rf, 10))))
    table = pd.DataFrame(rows)
    best = float(table.risk_aversion[table.net_sharpe.idxmax()])
    return best, paths[best], table


def baseline_params(protocol):
    return {'Mean Variance': protocol['mean_variance']['selected_risk_aversion']}


def log(run_dir, message):
    print(message, flush=True)
    with (run_dir/'train_log.txt').open('a') as handle:
        handle.write(f'{now()} {message}\n')


def evaluate(split, opening, schedule, strategies, rf, folder):
    """Backtest every (method, seed) weight path under every cost; write metrics and daily rows."""
    metrics, daily, weekly = [], [], []
    for (method, seed), weights in strategies.items():
        frame = pd.DataFrame(weights, columns=ASSETS)
        frame.insert(0, 'execution_date', schedule.execution_date.to_numpy())
        frame.insert(0, 'seed', seed); frame.insert(0, 'method', method)
        weekly.append(frame)
        for cost in COSTS:
            result = backtest_weekly(opening, schedule, weights, rf, cost)
            metrics.append(dict(split=split, method=method, seed=seed, cost_bps=cost, **metric(result)))
            day = result.reset_index()[['date', 'period_start', 'gross_return', 'net_return', 'cost',
                                        'turnover', 'rf_return', 'rebalanced', 'net_value', 'drawdown']]
            day.insert(0, 'cost_bps', cost); day.insert(0, 'seed', seed); day.insert(0, 'method', method)
            daily.append(day)
    pd.DataFrame(metrics).to_csv(folder/f'{split}_metrics.csv', index=False)
    pd.concat(daily).to_csv(folder/f'{split}_daily_returns.csv', index=False)
    pd.concat(weekly).to_csv(folder/f'{split}_weekly_weights.csv', index=False)
    return pd.DataFrame(metrics)


def train(run_dir, close, opening, rates, protocol=PROTOCOL):
    """Train every candidate x seed on 2006-2017 and pick checkpoints on 2018-2020 only."""
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f'{run_dir} exists; use a new run id')
    close, opening, rates = close.loc[:VALIDATION_END], opening.loc[:VALIDATION_END], rates.loc[:VALIDATION_END]
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    x, y, schedule, mean, std = weekly_samples(close, opening)
    is_train = schedule.split.eq('train').to_numpy()
    vs = schedule.loc[~is_train].reset_index(drop=True)
    # Every training block and validation batch is sliced from DeepDow's InRAMDataset.
    train_set = DeepDowSamples(x[is_train], y[is_train], schedule.execution_date[is_train])
    valid_set = DeepDowSamples(x[~is_train], y[~is_train], vs.execution_date)
    tx, ty, vx = train_set.x, train_set.y, valid_set.x[:]
    rf = rf_returns(opening.index[opening.index >= pd.Timestamp(SPLITS['validation'][0])], rates)
    run_dir.mkdir(parents=True)
    save_scaler(run_dir/'scaler.json', mean, std)
    schedule.to_csv(run_dir/'weekly_schedule_train_validation.csv', index=False)
    record = dict(protocol, created_at=now(), git=git_state(), sources=source_hashes(),
                  seen_data_end=VALIDATION_END, seen_data=data_digest(close, opening, rates, VALIDATION_END),
                  schedule=schedule_summary(close.index, schedule), final_test_used=False,
                  parameter_counts={a: parameter_count(a) for a in {c['arch'] for c in protocol['candidates']}})
    (run_dir/'experiment_protocol.json').write_text(json.dumps(record, indent=2))
    try:
        _train_models(run_dir, record, close, opening, rf, vs, tx, ty, vx, mean, std)
    except Exception as error:
        import traceback
        log(run_dir, 'FAILED: ' + ''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        raise
    return run_dir


def _train_models(run_dir, record, close, opening, rf, vs, tx, ty, vx, mean, std):
    protocol = record
    log(run_dir, f"train {len(tx)} weeks, validation {len(vs)} weeks, parameters {record['parameter_counts']}")
    strategies, training, init_hashes, begin = {}, [], {}, time.time()
    for candidate in protocol['candidates']:
        for seed in protocol['seeds']:
            folder = run_dir/'models'/slug(candidate)/f'seed{seed}'
            extra = dict(arch=candidate['arch'], method=candidate['method'],
                         feature_order=[list(c) for c in mean.index],
                         scaler_mean=mean.to_list(), scaler_std=std.to_list())
            model, digest, epoch, best = train_candidate(
                lambda: make_model(candidate['arch']), seed, candidate['risk'], candidate['turnover'],
                tx, ty, vx, vs, opening, rf, protocol['epochs'], folder, extra,
                lr=protocol['learning_rate'], block=protocol['block_weeks'], clip=protocol['gradient_clip'])
            key = (candidate['arch'], seed)
            if init_hashes.setdefault(key, digest) != digest:
                raise AssertionError(f'Unpaired initialization for {key}')
            strategies[(candidate['method'], seed)] = infer(model, vx)
            training.append(dict(method=candidate['method'], arch=candidate['arch'], seed=seed,
                                 risk=candidate['risk'], turnover=candidate['turnover'],
                                 selected_epoch=epoch, epochs=protocol['epochs'],
                                 best_at_last_epoch=epoch == protocol['epochs'],
                                 validation_sharpe_10bps=best, initial_hash=digest,
                                 checkpoint=str((folder/'best.pt').relative_to(run_dir))))
            log(run_dir, f"{candidate['method']} seed={seed}: best epoch {epoch}/{protocol['epochs']}, "
                         f"validation Sharpe {best:.3f}")
    for method in protocol['baselines']:
        if method == 'Mean Variance':
            value, weights, table = select_mean_variance(close, opening, vs, rf, protocol['mean_variance']['grid'])
            table.to_csv(run_dir/'mean_variance_selection.csv', index=False)
            record['mean_variance'] = dict(protocol['mean_variance'], selected_risk_aversion=value)
            log(run_dir, f'Mean Variance: lambda {value} selected on validation')
            strategies[(method, -1)] = weights
        else:
            strategies[(method, -1)] = baseline_weights(close, vs, method)
    pd.DataFrame(training).to_csv(run_dir/'training_summary.csv', index=False)
    evaluate('validation', opening, vs, strategies, rf, run_dir)
    record['runtime_seconds'] = time.time() - begin
    (run_dir/'experiment_protocol.json').write_text(json.dumps(record, indent=2))
    log(run_dir, f"done in {record['runtime_seconds']:.1f} s")


def freeze(run_dir, statistics=STATISTICS):
    """Write the freeze manifest. After this, nothing about models or methods may change."""
    run_dir = Path(run_dir)
    protocol = json.loads((run_dir/'experiment_protocol.json').read_text())
    if protocol.get('smoke'):
        raise ValueError('Smoke runs cannot be frozen')
    if statistics is None:
        raise ValueError('Statistical protocol is not fixed yet; set STATISTICS before freezing')
    if (run_dir/'freeze_manifest.json').exists():
        raise FileExistsError('Run is already frozen')
    training = pd.read_csv(run_dir/'training_summary.csv')
    checkpoints = [dict(row, sha256=sha256(run_dir/row['checkpoint'])) for row in training.to_dict('records')]
    manifest = dict(frozen_at=now(), git=git_state(), sources=source_hashes(), protocol=protocol,
                    protocol_sha256=sha256(run_dir/'experiment_protocol.json'),
                    scaler_sha256=sha256(run_dir/'scaler.json'),
                    validation_metrics_sha256=sha256(run_dir/'validation_metrics.csv'),
                    checkpoints=checkpoints, baselines=protocol['baselines'],
                    baseline_params=baseline_params(protocol) if 'Mean Variance' in protocol['baselines'] else {},
                    statistics=statistics,
                    final_test_used=False)
    if (DATA/'metadata.json').exists():
        manifest['data_files'] = file_hashes()
    (run_dir/'freeze_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def test(run_dir, close, opening, rates, allow_code_change=None):
    """Evaluate frozen checkpoints and baselines on 2021-2025. No training, no selection."""
    run_dir = Path(run_dir)
    path = run_dir/'freeze_manifest.json'
    if not path.exists():
        raise FileNotFoundError('No freeze manifest; run freeze first')
    manifest = json.loads(path.read_text())
    if sha256(run_dir/'experiment_protocol.json') != manifest['protocol_sha256']:
        raise ValueError('Protocol changed after freeze')
    if sha256(run_dir/'scaler.json') != manifest['scaler_sha256']:
        raise ValueError('Scaler changed after freeze')
    for item in manifest['checkpoints']:
        if sha256(run_dir/item['checkpoint']) != item['sha256']:
            raise ValueError(f"Checkpoint changed after freeze: {item['checkpoint']}")
    seen = manifest['protocol']['seen_data']
    if data_digest(close, opening, rates, VALIDATION_END) != seen:
        raise ValueError('Data up to the validation end differs from what training saw')
    changed = sorted(k for k, v in source_hashes().items() if manifest['sources'].get(k) != v)
    if changed and not allow_code_change:
        raise ValueError(f'Source changed after freeze: {changed}; pass a disclosed reason to proceed')
    access = run_dir/'test_access_log.jsonl'
    attempt = (len(access.read_text().splitlines()) if access.exists() else 0) + 1
    entry = dict(attempt=attempt, accessed_at=now(), git=git_state(), changed_sources=changed,
                 reason=allow_code_change, manifest_sha256=sha256(path))
    with access.open('a') as handle:
        handle.write(json.dumps(entry) + '\n')

    mean, std = load_scaler(run_dir/'scaler.json')
    x, y, schedule, _, _ = weekly_samples(close, opening, splits=('test',), scaler=(mean, std))
    x = DeepDowSamples(x, y, schedule.execution_date).x[:]
    rf = rf_returns(opening.index[opening.index >= pd.Timestamp(SPLITS['test'][0])], rates)
    torch.set_num_threads(2)
    strategies = {}
    for item in manifest['checkpoints']:
        saved = torch.load(run_dir/item['checkpoint'], weights_only=True)
        np.testing.assert_array_equal(saved['scaler_mean'], mean.to_numpy())
        np.testing.assert_array_equal(saved['scaler_std'], std.to_numpy())
        model = make_model(saved['arch']); model.load_state_dict(saved['state_dict'])
        strategies[(item['method'], int(item['seed']))] = infer(model, x)
    for method in manifest['baselines']:
        strategies[(method, -1)] = baseline_weights(close, schedule, method,
                                                    manifest['baseline_params'].get(method))
    folder = run_dir/'test'/f'attempt{attempt}'
    folder.mkdir(parents=True)
    schedule.to_csv(folder/'weekly_schedule_test.csv', index=False)
    (folder/'schedule_summary.json').write_text(json.dumps(schedule_summary(close.index, schedule), indent=2))
    return evaluate('test', opening, schedule, strategies, rf, folder)


def contrasts(spec, seeds, baselines):
    """sharpe_inference.Comparison objects for one statistics specification."""
    def side(method, sign):
        if method in baselines:
            return {f'{method}|-1': sign}
        return {f'{method}|{s}': sign/len(seeds) for s in seeds}
    rows = []
    for family, items in [('primary', [spec['primary']]), ('secondary', spec['secondary']),
                          ('exploratory', spec['exploratory'])]:
        for item in items:
            rows.append((family, sharpe_inference.Comparison(
                item['name'], dict(side(item['a'], 1.), **side(item['b'], -1.)))))
    primary = spec['primary']
    for s in seeds:
        rows.append(('per_seed', sharpe_inference.Comparison(
            f"{primary['name']} (seed {s})", {f"{primary['a']}|{s}": 1., f"{primary['b']}|{s}": -1.})))
    return rows


def statistics(daily, spec, seeds, baselines):
    """Run every planned contrast for every cost and block-size setting of `spec`."""
    out = []
    settings = [(spec['primary_cost_bps'], spec['block_size'])]
    settings += [(c, spec['block_size']) for c in spec['sensitivity_cost_bps']]
    settings += [(spec['primary_cost_bps'], b) for b in spec['block_size_sensitivity']]
    planned = contrasts(spec, seeds, baselines)
    for cost, block in settings:
        part = daily[daily.cost_bps == cost]
        returns, rf = {}, None
        for (method, seed), rows in part.groupby(['method', 'seed']):
            rows = rows.set_index('date').sort_index()
            returns[f'{method}|{seed}'] = rows.net_return
            if rf is None:
                rf = rows.rf_return
            elif not rows.rf_return.equals(rf):
                raise ValueError(f'Risk-free series differs for {method} seed {seed}')
        table = sharpe_inference.run(returns, rf, [c for _, c in planned], block, spec['repetitions'],
                                     spec['random_seed'], spec['alpha'])
        table.insert(0, 'family', [f for f, _ in planned])
        table.insert(1, 'cost_bps', cost)
        secondary = table.family.eq('secondary')
        table['holm_p_value'] = np.nan
        table.loc[secondary, 'holm_p_value'] = sharpe_inference.holm(table.loc[secondary, 'p_value'])
        table['setting'] = ('primary' if (cost, block) == settings[0] else
                            'cost_sensitivity' if block == spec['block_size'] else 'block_sensitivity')
        out.append(table)
    return pd.concat(out, ignore_index=True)


def run_statistics(run_dir, attempt=None, validation_dry_run=False):
    run_dir = Path(run_dir)
    protocol = json.loads((run_dir/'experiment_protocol.json').read_text())
    seeds, baselines = protocol['seeds'], protocol['baselines']
    if validation_dry_run:
        daily = pd.read_csv(run_dir/'validation_daily_returns.csv', parse_dates=['date'])
        result = statistics(daily, STATISTICS, seeds, baselines)
        folder = run_dir/'diagnostics'; folder.mkdir(exist_ok=True)
        path = folder/'validation_bootstrap_dryrun.csv'
    else:
        manifest = json.loads((run_dir/'freeze_manifest.json').read_text())
        folder = run_dir/'test'/f'attempt{attempt}'
        daily = pd.read_csv(folder/'test_daily_returns.csv', parse_dates=['date'])
        result = statistics(daily, manifest['statistics'], seeds, baselines)
        path = folder/'bootstrap_results.csv'
    result.to_csv(path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['train', 'freeze', 'test', 'stats']:
        cmd = sub.add_parser(name)
        cmd.add_argument('--run-id', required=True)
        cmd.add_argument('--out-root', type=Path, default=OUT_ROOT)
    sub.choices['train'].add_argument('--smoke', action='store_true',
                                      help='2 epochs, seed 42 only; cannot be frozen')
    sub.choices['test'].add_argument('--allow-code-change', metavar='REASON')
    group = sub.choices['stats'].add_mutually_exclusive_group(required=True)
    group.add_argument('--attempt', type=int, help='test attempt folder to analyse')
    group.add_argument('--validation-dry-run', action='store_true',
                       help='exercise the frozen-to-be protocol on validation returns only')
    args = parser.parse_args()
    run_dir = args.out_root/args.run_id
    if args.command == 'train':
        protocol = dict(PROTOCOL, smoke=args.smoke, data_files=file_hashes())
        if args.smoke:
            protocol.update(epochs=2, seeds=[42])
        train(run_dir, *load_data(), protocol)
    elif args.command == 'freeze':
        freeze(run_dir)
    elif args.command == 'stats':
        result = run_statistics(run_dir, args.attempt, args.validation_dry_run)
        cols = ['family', 'comparison', 'cost_bps', 'block_size', 'delta_annualized', 'ci_low_annualized',
                'ci_high_annualized', 'p_value', 'holm_p_value']
        print(result[result.setting == 'primary'][cols].to_string(index=False))
    else:
        print(test(run_dir, *load_data(), args.allow_code_change).query('cost_bps == 10').to_string())


if __name__ == '__main__':
    main()
