"""Tests for the phase 3 methods: explicit allocation branches, Mean Variance, LSTM, DeepDow reuse."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
import torch
import baseline
import final_experiment as fe
from baseline import target_weights
from final_proposal_experiment import backtest_weekly, rf_returns, train_candidate, weekly_samples
from transformer_baseline import PortfolioLSTM, PortfolioTransformer, infer
from test_final_pipeline import market


def history(seed=0, days=60):
    rng = np.random.default_rng(seed)
    return rng.normal([4e-4, 3e-4, 5e-4, 1e-4, 2e-4, 3e-4], [.012, .013, .018, .004, .009, .01], (days, 6))


def valid(w):
    return np.isfinite(w).all() and (w >= 0).all() and np.isclose(w.sum(), 1)


class AllocationTests(unittest.TestCase):
    def test_unknown_or_misnamed_methods_raise(self):
        for name in ['Mean-Variance', 'mean variance', 'Minimum variance', 'MVO', 'Transformer']:
            with self.assertRaises(ValueError):
                target_weights(history(), name, 5.)
        for value in [None, 0., -1.]:
            with self.assertRaises(ValueError):
                target_weights(history(), 'Mean Variance', value)

    def test_mean_variance_differs_from_minimum_variance_and_limits_make_sense(self):
        h = history(1)
        mvo, mv = target_weights(h, 'Mean Variance', 5.), target_weights(h, 'Minimum Variance')
        self.assertTrue(valid(mvo) and valid(mv))
        self.assertGreater(np.abs(mvo - mv).sum(), 1e-3)
        # Very high risk aversion approaches minimum variance; very low chases the best mean.
        np.testing.assert_allclose(target_weights(h, 'Mean Variance', 1e6), mv, atol=1e-3)
        self.assertGreater(target_weights(h, 'Mean Variance', 1e-6)[np.argmax(h.mean(0))], .99)

    def test_mean_variance_is_invariant_to_annualizing_both_terms(self):
        # Scaling mu and Sigma by the same factor leaves the argmin unchanged; check the objective.
        h = history(2)
        w = target_weights(h, 'Mean Variance', 5.)
        cov, mu = np.cov(h, rowvar=False), h.mean(0)
        rng = np.random.default_rng(0)
        for _ in range(200):
            other = rng.dirichlet(np.ones(6))
            self.assertLessEqual(5*w@cov@w - mu@w, 5*other@cov@other - mu@other + 1e-10)

    def test_solver_failure_raises_with_context(self):
        failed = mock.Mock(success=False, message='forced failure', x=np.ones(6)/6)
        with mock.patch.object(baseline, 'minimize', return_value=failed):
            with self.assertRaises(RuntimeError):
                target_weights(history(), 'Mean Variance', 5.)
            close, opening, _ = market()
            _, _, s, _, _ = weekly_samples(close, opening)
            with self.assertRaisesRegex(RuntimeError, 'execution 2018'):
                fe.baseline_weights(close, s[s.split == 'validation'].iloc[:2], 'Mean Variance', 5.)

    def test_mean_variance_selection_uses_validation_only_and_shared_backtest(self):
        close, opening, rates = market()
        close, opening, rates = close.loc[:'2020'], opening.loc[:'2020'], rates.loc[:'2020']
        _, _, s, _, _ = weekly_samples(close, opening)
        vs = s[s.split == 'validation'].reset_index(drop=True)
        rf = rf_returns(opening.index[opening.index >= pd.Timestamp('2018-01-01')], rates)
        value, weights, table = fe.select_mean_variance(close, opening, vs, rf, [1., 5., 10.])
        self.assertEqual(list(table.risk_aversion), [1., 5., 10.])
        self.assertEqual(value, table.risk_aversion[table.net_sharpe.idxmax()])
        self.assertTrue(all(valid(w) for w in weights))
        frame = backtest_weekly(opening, vs, weights, rf, 10)
        self.assertAlmostEqual(fe.metric(frame)['net_sharpe'], table.net_sharpe.max())


class LSTMTests(unittest.TestCase):
    def test_output_constraints_gradient_and_size(self):
        torch.manual_seed(0)
        model = fe.make_model('lstm')
        w = model(torch.randn(4, 60, 18))
        self.assertEqual(tuple(w.shape), (4, 6))
        self.assertTrue((w >= 0).all())
        torch.testing.assert_close(w.sum(-1), torch.ones(4))
        w[:, 0].sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        # 4*(18*32 + 32*32 + 2*32) LSTM + 32*6 + 6 head.
        self.assertEqual(fe.parameter_count('lstm'), 4*(18*32 + 32*32 + 64) + 32*6 + 6)
        self.assertNotEqual(fe.parameter_count('lstm'), fe.parameter_count('transformer'))

    def test_uses_only_its_input_window(self):
        torch.manual_seed(1)
        model = fe.make_model('lstm').eval()
        x = torch.randn(3, 60, 18)
        with torch.no_grad():
            a = model(x); b = model(torch.cat([x[:1], x[1:] * 5]))
        torch.testing.assert_close(a[0], b[0])


class DeepDowTests(unittest.TestCase):
    def test_models_use_deepdow_allocator(self):
        from deepdow.layers import SoftmaxAllocator
        for arch in ['transformer', 'lstm']:
            self.assertIsInstance(fe.make_model(arch).allocator, SoftmaxAllocator)

    def test_deepdow_allocator_matches_milestone_softmax_head(self):
        torch.manual_seed(42)
        plain = PortfolioTransformer(dropout=0., n_assets=6)
        final = fe.make_model('transformer')
        final.load_state_dict(plain.state_dict())
        x = torch.randn(8, 60, 18)
        torch.testing.assert_close(infer(final, x), infer(plain, x), rtol=0, atol=0)
        self.assertEqual(set(final.state_dict()), set(plain.state_dict()))

    def test_inram_dataset_round_trip_and_layout(self):
        from deepdow.data import InRAMDataset
        close, opening, _ = market()
        x, y, s, _, _ = weekly_samples(close, opening)
        samples = fe.DeepDowSamples(x, y, s.execution_date)
        self.assertIsInstance(samples.dataset, InRAMDataset)
        self.assertEqual(samples.dataset.X.shape[1:], (3, 60, 6))
        self.assertEqual(samples.dataset.asset_names, fe.ASSETS)
        torch.testing.assert_close(samples.x[5:40], x[5:40], rtol=0, atol=0)
        torch.testing.assert_close(samples.y[:], y, rtol=0, atol=0)
        # Channel 1 (20-day volatility) of asset 2 (EEM) is feature column 1*6 + 2.
        np.testing.assert_array_equal(samples.dataset.X[7, 1, :, 2], x[7, :, 8].numpy())

    def test_training_through_deepdow_dataset_matches_raw_tensors(self):
        close, opening, rates = market()
        close, opening, rates = close.loc[:'2020'], opening.loc[:'2020'], rates.loc[:'2020']
        x, y, s, _, _ = weekly_samples(close, opening)
        is_train = s.split.eq('train').to_numpy()
        vs = s.loc[~is_train].reset_index(drop=True)
        rf = rf_returns(opening.index[opening.index >= pd.Timestamp('2018-01-01')], rates)
        data = fe.DeepDowSamples(x[is_train], y[is_train], s.execution_date[is_train])
        torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as tmp:
            a = train_candidate(lambda: fe.make_model('lstm'), 42, 5., .005, data.x, data.y, x[~is_train],
                                vs, opening, rf, 1, Path(tmp)/'a', {})[0]
            b = train_candidate(lambda: fe.make_model('lstm'), 42, 5., .005, x[is_train], y[is_train],
                                x[~is_train], vs, opening, rf, 1, Path(tmp)/'b', {})[0]
        for k, v in a.state_dict().items():
            torch.testing.assert_close(v, b.state_dict()[k], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
