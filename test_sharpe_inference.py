import unittest
import numpy as np
import pandas as pd
import sharpe_inference as si
from sharpe_inference import Comparison


def frame(T=600, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range('2021-01-04', periods=T)
    rf = pd.Series(1e-4, index=index)
    common = rng.normal(0, .008, T)
    series = {name: pd.Series(1e-4 + mean + common + rng.normal(0, .006, T), index=index)
              for name, mean in [('A', 4e-4), ('B', 1e-4), ('C', 2e-4), ('D', 3e-4)]}
    return series, rf


def ab():
    return [Comparison('A-B', {'A': 1, 'B': -1})]


class SharpeInferenceTests(unittest.TestCase):
    def test_reproducible_with_fixed_seed(self):
        r, rf = frame()
        a = si.run(r, rf, ab(), 10, 299, seed=7)
        b = si.run(r, rf, ab(), 10, 299, seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_identical_series_is_degenerate_not_significant(self):
        r, rf = frame()
        r['B2'] = r['B'].copy()
        out = si.run(r, rf, [Comparison('B-B2', {'B': 1, 'B2': -1})], 10, 199, seed=1).iloc[0]
        self.assertEqual(out.delta, 0.)
        self.assertTrue(out.degenerate)
        self.assertEqual(out.p_value, 1.)
        self.assertEqual((out.ci_low, out.ci_high), (0., 0.))

    def test_swapping_sides_flips_sign_only(self):
        r, rf = frame()
        out = si.run(r, rf, [Comparison('A-B', {'A': 1, 'B': -1}), Comparison('B-A', {'B': 1, 'A': -1})],
                     10, 499, seed=3)
        x, y = out.iloc[0], out.iloc[1]
        self.assertAlmostEqual(x.delta, -y.delta, places=15)
        self.assertAlmostEqual(x.se, y.se, places=12)
        self.assertEqual(x.p_value, y.p_value)
        self.assertAlmostEqual(x.ci_low, -y.ci_high, places=12)

    def test_shared_indices_make_each_comparison_independent_of_the_others(self):
        r, rf = frame()
        alone = si.run(r, rf, ab(), 10, 299, seed=5).iloc[0]
        joint = si.run(r, rf, [Comparison('C-D', {'C': 1, 'D': -1})] + ab(), 10, 299, seed=5)
        pd.testing.assert_series_equal(alone, joint.iloc[1], check_names=False)

    def test_circular_blocks(self):
        idx = si.circular_block_indices(np.random.default_rng(0), 23, 5, 40)
        self.assertEqual(idx.shape, (40, 23))
        steps = np.diff(idx.reshape(40, -1)[:, :20].reshape(40, 4, 5), axis=2) % 23
        self.assertTrue((steps == 1).all())
        self.assertTrue(((idx >= 0) & (idx < 23)).all())

    def test_rejects_misaligned_nan_and_zero_variance(self):
        r, rf = frame()
        shifted = dict(r, B=r['B'].shift(1, freq='B'))
        with self.assertRaises(ValueError):
            si.run(shifted, rf, ab(), 10, 99, seed=0)
        broken = dict(r, B=r['B'].copy()); broken['B'].iloc[5] = np.nan
        with self.assertRaises(ValueError):
            si.run(broken, rf, ab(), 10, 99, seed=0)
        flat = dict(r, B=rf.copy())
        with self.assertRaises(ValueError):
            si.run(flat, rf, ab(), 10, 99, seed=0)

    def test_gradient_matches_paper_and_numeric_derivative(self):
        mu, gamma = np.array([.3, .1]), np.array([1.2, .9])
        a, b, c, d = mu[0], mu[1], gamma[0], gamma[1]
        paper = np.array([c/(c-a**2)**1.5, -d/(d-b**2)**1.5, -.5*a/(c-a**2)**1.5, .5*b/(d-b**2)**1.5])
        ours = si.gradient(mu, gamma, np.array([1., -1.]))[[0, 1, 2, 3]]
        np.testing.assert_allclose(ours, paper)
        f = lambda v: si.sharpe(v[:2], v[2:]) @ np.array([1., -1.])
        v0, eps = np.concatenate([mu, gamma]), 1e-7
        numeric = [(f(v0 + eps*np.eye(4)[i]) - f(v0 - eps*np.eye(4)[i]))/(2*eps) for i in range(4)]
        np.testing.assert_allclose(ours, numeric, rtol=1e-6)

    def test_seed_average_contrast_equals_average_of_paired_differences(self):
        r, rf = frame()
        comp = Comparison('mean(A,C)-mean(B,D)', {'A': .5, 'C': .5, 'B': -.5, 'D': -.5})
        out = si.run(r, rf, [comp], 10, 99, seed=0).iloc[0]
        names, x = si.excess_matrix(r, rf)
        sr = dict(zip(names, si.sharpe(*si.moments(x))))
        self.assertAlmostEqual(out.delta, ((sr['A']-sr['B']) + (sr['C']-sr['D']))/2, places=14)
        self.assertAlmostEqual(out.delta_annualized, out.delta*np.sqrt(252), places=14)

    def test_hac_recovers_long_run_variance(self):
        rng = np.random.default_rng(11)
        T, rho = 4000, .5
        e = rng.normal(size=T); y = np.empty(T); y[0] = e[0]
        for t in range(1, T):
            y[t] = rho*y[t-1] + e[t]
        psi, _ = si.hac_prewhitened_qs((y - y.mean())[:, None])
        self.assertAlmostEqual(psi[0, 0], 1/(1-rho)**2, delta=.6)
        white = rng.normal(size=(T, 2))
        psi, _ = si.hac_prewhitened_qs(white - white.mean(0))
        np.testing.assert_allclose(psi, np.eye(2), atol=.12)

    def test_hac_twelve_dimensions_is_finite_symmetric_psd(self):
        r, rf = frame()
        r = dict(r, E=r['A']*.5 + r['C']*.5, F=r['D'] - r['B']*.2)
        _, x = si.excess_matrix(r, rf)
        mu, gamma = si.moments(x)
        psi, _ = si.hac_prewhitened_qs(np.hstack([x - mu, x**2 - gamma]))
        self.assertEqual(psi.shape, (12, 12))
        np.testing.assert_allclose(psi, psi.T, rtol=1e-10, atol=0)
        self.assertGreater(np.linalg.eigvalsh(psi).min(), -1e-12 * np.abs(psi).max())

    def test_hac_matches_pure_einsum_reference(self):
        r, rf = frame()
        r = dict(r, E=r['A']*.5 + r['C']*.5, F=r['D'] - r['B']*.2)
        _, x = si.excess_matrix(r, rf)
        mu, gamma = si.moments(x)
        y = np.hstack([x - mu, x**2 - gamma])
        T, d = y.shape
        lag, cur = y[:-1], y[1:]
        B = np.linalg.lstsq(lag, cur, rcond=None)[0]  # same solver; everything after is einsum
        u, sv, vt = np.linalg.svd(B.T)
        A = np.einsum('ik,k,kj->ij', u, np.minimum(sv, .97), vt)
        e = cur - np.einsum('tj,ij->ti', lag, A)
        n = len(e)
        num = den = 0.
        for k in range(d):
            a, b = e[:-1, k], e[1:, k]
            rho = np.clip(np.sum(a*b)/np.sum(a*a), -.97, .97)
            s2 = np.mean((b - rho*a)**2)
            num += 4*rho**2*s2**2/(1-rho)**8; den += s2**2/(1-rho)**4
        bw = 1.3221*(num/den*n)**.2
        psi = np.einsum('ti,tj->ij', e, e)/n
        for j in range(1, n):
            g = np.einsum('ti,tj->ij', e[j:], e[:-j])/n
            psi = psi + si.qs_kernel(j/bw)*(g + g.T)
        inv = np.linalg.inv(np.eye(d) - A)
        reference = np.einsum('ij,jk,lk->il', inv, psi, inv)*T/(T-d)
        ours, ours_bw = si.hac_prewhitened_qs(y)
        self.assertAlmostEqual(ours_bw, bw, places=10)
        np.testing.assert_allclose(ours, reference, rtol=1e-8, atol=1e-12*np.abs(reference).max())

    def test_clear_difference_is_detected_and_null_is_not_overrejected(self):
        r, rf = frame(T=1200)
        big = dict(r, A=r['A'] + 2e-3)
        self.assertLess(si.run(big, rf, ab(), 10, 499, seed=2).p_value.iloc[0], .01)
        rejections = 0
        for k in range(20):
            rng = np.random.default_rng(100 + k)
            index = r['A'].index
            common = rng.normal(0, .008, len(index))
            same = {n: pd.Series(4e-4 + common + rng.normal(0, .006, len(index)), index=index) for n in 'AB'}
            rejections += si.run(same, rf, ab(), 10, 199, seed=k).p_value.iloc[0] < .05
        self.assertLessEqual(rejections, 4)

    def test_holm(self):
        np.testing.assert_allclose(si.holm([.01, .04, .03, .005]), [.03, .06, .06, .02])
        np.testing.assert_allclose(si.holm([.5]), [.5])


if __name__ == '__main__':
    unittest.main()
