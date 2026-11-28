"""Isolation tests for the final train / freeze / test pipeline, on synthetic prices only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
import torch
import final_experiment as fe
from final_proposal_experiment import ASSETS, SPLITS, weekly_samples

PROTOCOL = dict(fe.PROTOCOL, seeds=[42], epochs=1,
                candidates=[fe.CANDIDATES[0], fe.CANDIDATES[3], fe.CANDIDATES[4]])
METHODS = {'Return only', 'Risk + Turnover', 'LSTM', 'Equal Weight', 'Minimum Variance', 'Mean Variance'}
STATS = dict(placeholder='unit test only')


def market(seed=5):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range('2005-01-03', '2025-12-31')
    close = pd.DataFrame(100*np.cumprod(1+rng.normal(3e-4, .01, (len(index), 6)), axis=0),
                         index=index, columns=ASSETS)
    opening = close * (1 + rng.normal(0, .002, close.shape))
    rates = pd.Series(3., index=pd.bdate_range('2004-12-01', '2025-12-31'))
    return close, opening, rates


def perturb_future(close, opening, rates):
    cut = pd.Timestamp(SPLITS['test'][0])
    close, opening, rates = close.copy(), opening.copy(), rates.copy()
    close.loc[cut:] *= np.arange(1, 7); opening.loc[cut:] *= np.arange(2, 8); rates.loc[cut:] = 9.
    return close, opening, rates


def tree(folder, skip=()):
    return {str(p.relative_to(folder)): fe.sha256(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and not any(part in skip for part in p.relative_to(folder).parts)}


class SplitTests(unittest.TestCase):
    def test_three_splits_never_cross_boundaries(self):
        close, opening, _ = market()
        _, _, s, _, _ = weekly_samples(close, opening, splits=tuple(SPLITS))
        self.assertEqual(list(s.split.unique()), ['train', 'validation', 'test'])
        for name, (a, b) in SPLITS.items():
            part = s[s.split == name]
            self.assertTrue((part.execution_date >= pd.Timestamp(a)).all())
            self.assertTrue((part.holding_end <= pd.Timestamp(b)).all())
        self.assertTrue((s.signal_date < s.execution_date).all())
        test = s[s.split == 'test']
        self.assertTrue((test.start.diff().dropna() > 0).all())
        self.assertTrue((test.start.iloc[1:].to_numpy() == test.end.iloc[:-1].to_numpy()).all())

    def test_default_split_matches_milestone(self):
        close, opening, _ = market()
        a = weekly_samples(close, opening)
        b = weekly_samples(close.loc[:'2020-12-31'], opening.loc[:'2020-12-31'])
        torch.testing.assert_close(a[0], b[0]); pd.testing.assert_frame_equal(a[2], b[2])

    def test_future_prices_do_not_change_earlier_inputs_or_scaler(self):
        close, opening, rates = market()
        x, y, s, m, sd = weekly_samples(close, opening, splits=tuple(SPLITS))
        c2, o2, _ = perturb_future(close, opening, rates)
        xx, yy, ss, mm, sdd = weekly_samples(c2, o2, splits=tuple(SPLITS))
        pd.testing.assert_frame_equal(s, ss)
        np.testing.assert_array_equal(m, mm); np.testing.assert_array_equal(sd, sdd)
        before = (s.split != 'test').to_numpy()
        torch.testing.assert_close(x[before], xx[before], rtol=0, atol=0)
        torch.testing.assert_close(y[before], yy[before], rtol=0, atol=0)
        # The first test window reaches back into 2020; only its rows dated 2021+ may change.
        first = np.flatnonzero(~before)[0]
        start = int(s.start.iloc[first])
        old = (close.index[start-60:start] < pd.Timestamp(SPLITS['test'][0]))
        self.assertGreater(old.sum(), 50)
        torch.testing.assert_close(x[first][old], xx[first][old], rtol=0, atol=0)
        self.assertEqual(s.signal_date.iloc[first], close.index[start-1])

    def test_saved_scaler_is_used_verbatim_and_order_checked(self):
        close, opening, _ = market()
        x, _, _, m, sd = weekly_samples(close, opening)
        with tempfile.TemporaryDirectory() as tmp:
            fe.save_scaler(Path(tmp)/'scaler.json', m, sd)
            lm, lsd = fe.load_scaler(Path(tmp)/'scaler.json')
        np.testing.assert_array_equal(lm, m)
        xx = weekly_samples(close, opening, scaler=(lm, lsd))[0]
        torch.testing.assert_close(x, xx, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            weekly_samples(close, opening, scaler=(lm.iloc[::-1], lsd.iloc[::-1]))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data = market()
        cls.trained = fe.train(root/'run', *cls.data, PROTOCOL)
        cls.other = fe.train(root/'other', *perturb_future(*cls.data), PROTOCOL)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_post_validation_data_cannot_change_training_or_selection(self):
        for name in ['training_summary.csv', 'validation_metrics.csv', 'scaler.json',
                     'weekly_schedule_train_validation.csv']:
            self.assertEqual(fe.sha256(self.trained/name), fe.sha256(self.other/name), name)
        for path in (self.trained/'models').rglob('best.pt'):
            a = torch.load(path, weights_only=True)
            b = torch.load(self.other/path.relative_to(self.trained), weights_only=True)
            self.assertEqual(a['epoch'], b['epoch'])
            for k in a['state_dict']:
                torch.testing.assert_close(a['state_dict'][k], b['state_dict'][k], rtol=0, atol=0)
        protocol = json.loads((self.trained/'experiment_protocol.json').read_text())
        self.assertEqual(protocol['seen_data_end'], '2020-12-31')
        self.assertFalse(protocol['final_test_used'])
        metrics = pd.read_csv(self.trained/'validation_metrics.csv')
        self.assertEqual(set(metrics.method), METHODS)

    def test_train_refuses_to_overwrite(self):
        with self.assertRaises(FileExistsError):
            fe.train(self.trained, *self.data, PROTOCOL)

    def test_freeze_and_test_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            fe.train(run, *self.data, PROTOCOL)
            with self.assertRaises(FileNotFoundError):
                fe.test(run, *self.data)
            with self.assertRaises(ValueError):
                fe.freeze(run, statistics=None)
            manifest = fe.freeze(run, statistics=STATS)
            self.assertEqual(len(manifest['checkpoints']), 3)
            self.assertIn(manifest['baseline_params']['Mean Variance'], fe.MEAN_VARIANCE['grid'])
            with self.assertRaises(FileExistsError):
                fe.freeze(run, statistics=STATS)
            frozen = tree(run)

            result = fe.test(run, *self.data)
            # The test stage only adds its log and attempt folder; nothing frozen changes.
            self.assertEqual(tree(run, skip={'test', 'test_access_log.jsonl'}), frozen)
            self.assertEqual(set(result.method), METHODS)
            self.assertEqual(sorted(result.cost_bps.unique()), [0, 10, 25])
            daily = pd.read_csv(run/'test/attempt1/test_daily_returns.csv', parse_dates=['date', 'period_start'])
            self.assertTrue((daily.period_start >= pd.Timestamp('2021-01-01')).all())
            self.assertTrue((daily.date <= pd.Timestamp('2025-12-31')).all())

            # Different test outcomes (perturbed 2021+ prices) still use the same frozen models.
            fe.test(run, *perturb_future(*self.data))
            self.assertEqual(tree(run, skip={'test', 'test_access_log.jsonl'}), frozen)
            log = [json.loads(line) for line in (run/'test_access_log.jsonl').read_text().splitlines()]
            self.assertEqual([e['attempt'] for e in log], [1, 2])
            self.assertTrue((run/'test/attempt2/test_metrics.csv').exists())

            # The planned statistics run on the test attempt with one shared resample per setting.
            daily = pd.read_csv(run/'test/attempt1/test_daily_returns.csv', parse_dates=['date'])
            spec = dict(fe.STATISTICS, repetitions=99, exploratory=[],
                        secondary=[s for s in fe.STATISTICS['secondary']
                                   if s['b'] in METHODS])
            stats = fe.statistics(daily, spec, [42], fe.BASELINES)
            self.assertEqual(stats.setting.value_counts().to_dict(),
                             {'primary': 6, 'cost_sensitivity': 12, 'block_sensitivity': 12})
            self.assertTrue(stats.loc[stats.family != 'secondary', 'holm_p_value'].isna().all())
            self.assertTrue((stats.loc[stats.family == 'secondary', 'holm_p_value']
                             >= stats.loc[stats.family == 'secondary', 'p_value']).all())
            with self.assertRaises(ValueError):
                fe.statistics(daily, fe.STATISTICS, [42], fe.BASELINES)  # 'Risk' was not trained here

            close, opening, rates = (d.copy() for d in self.data)
            close.iloc[300] *= 1.01
            with self.assertRaises(ValueError):
                fe.test(run, close, opening, rates)

            changed = dict(fe.source_hashes(), **{'baseline.py': 'edited'})
            with mock.patch.object(fe, 'source_hashes', return_value=changed):
                with self.assertRaises(ValueError):
                    fe.test(run, *self.data)
                fe.test(run, *self.data, allow_code_change='unit test disclosure')
            last = json.loads((run/'test_access_log.jsonl').read_text().splitlines()[-1])
            self.assertEqual(last['changed_sources'], ['baseline.py'])
            self.assertEqual(last['reason'], 'unit test disclosure')

            checkpoint = run/manifest['checkpoints'][0]['checkpoint']
            checkpoint.write_bytes(checkpoint.read_bytes() + b'x')
            with self.assertRaises(ValueError):
                fe.test(run, *self.data)

    def test_smoke_runs_cannot_be_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'smoke'
            fe.train(run, *self.data, dict(PROTOCOL, smoke=True, candidates=[fe.CANDIDATES[0]]))
            with self.assertRaises(ValueError):
                fe.freeze(run, statistics=STATS)


if __name__ == '__main__':
    unittest.main()
