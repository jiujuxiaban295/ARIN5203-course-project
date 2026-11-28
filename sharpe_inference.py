"""Paired studentized circular-block bootstrap for Sharpe ratio differences.

Follows Ledoit and Wolf (2008), "Robust performance hypothesis testing with the Sharpe ratio",
Journal of Empirical Finance 15(5):850-859, Sections 3 and 3.2.2, generalized from two return
series to a fixed linear combination of K Sharpe ratios, Delta = sum_k c_k SR_k. With K = 2 and
c = (1, -1) this is exactly their Delta = Sh_i - Sh_n.

* Moments (their Eq. 1-2): for each excess-return series k, mu_k = E[x] and gamma_k = E[x^2];
  SR_k = mu_k / sqrt(gamma_k - mu_k^2).
* Gradient (their Eq. 4, per series): dSR/dmu = gamma/(gamma-mu^2)^1.5,
  dSR/dgamma = -mu / (2 (gamma-mu^2)^1.5); multiplied by c_k.
* Original-sample standard error (Eq. 5, Section 3.1): s = sqrt(g' Psi g / T), Psi from the
  prewhitened Quadratic-Spectral HAC estimator (Andrews and Monahan 1992; VAR(1) prewhitening,
  Andrews 1991 automatic bandwidth with AR(1) plug-in), with their small-sample factor
  T/(T-d), d = 2K moments (4 in the paper).
* Bootstrap (Section 3.2.2): circular block bootstrap (Politis and Romano 1992) with block size
  b; every series is resampled with the SAME day indices. Bootstrap standard error uses the
  block structure: l = floor(T/b), zeta_j = b^-1/2 sum_{t in block j} y*_t with y*_t centered
  at the bootstrap moments, Psi* = (1/l) sum_j zeta_j zeta_j'.
* Inference: d = |Delta_hat| / s(Delta_hat); d*_m = |Delta*_m - Delta_hat| / s(Delta*_m);
  p = (#{d*_m >= d} + 1) / (M + 1) (their Eq. 9); symmetric interval
  Delta_hat +/- q_{1-alpha}(d*) s(Delta_hat) (their Eq. 7).

Deviation from the paper, fixed before the test period was opened: the block size is a
pre-chosen constant with sensitivity runs instead of their calibration Algorithm 3.1.
Sharpe ratios here are per period (daily); multiply Delta and the interval by sqrt(252) to
annualize. p-values are unaffected by that scale.
"""
import numpy as np
import pandas as pd

QS_BANDWIDTH_CONSTANT = 1.3221  # Andrews (1991), QS kernel, q = 2
MAX_PREWHITEN_SINGULAR_VALUE = .97  # Andrews and Monahan (1992) adjustment


def excess_matrix(returns, rf):
    """Stack aligned excess returns. `returns` maps name -> Series of net returns; `rf` is a Series.

    All series must share exactly the same dates; no NaN is allowed.
    """
    names = list(returns)
    index = rf.index
    for name in names:
        if not returns[name].index.equals(index):
            raise ValueError(f'Dates of {name!r} differ from the risk-free dates')
    x = np.column_stack([returns[name].to_numpy(dtype=float) - rf.to_numpy(dtype=float) for name in names])
    if not np.isfinite(x).all():
        raise ValueError('Excess returns contain NaN or infinite values')
    return names, x


def moments(x):
    return x.mean(axis=0), (x**2).mean(axis=0)


def sharpe(mu, gamma):
    variance = gamma - mu**2
    if np.any(variance <= 0):
        raise ValueError('A series has zero variance; its Sharpe ratio is undefined')
    return mu / np.sqrt(variance)


def gradient(mu, gamma, c):
    v = (gamma - mu**2)**1.5
    return np.concatenate([c * gamma / v, -c * mu / (2*v)])


def qs_kernel(z):
    z = np.asarray(z, dtype=float)
    out = np.ones_like(z)
    nz = z != 0
    a = 6*np.pi*z[nz]/5
    out[nz] = 25/(12*np.pi**2*z[nz]**2) * (np.sin(a)/a - np.cos(a))
    return out


def hac_prewhitened_qs(y):
    """Long-run covariance of the centered (T, d) series y, prewhitened QS kernel.

    numpy 2.0.2 with macOS Accelerate raises spurious floating-point warnings inside BLAS
    calls here; results equal a pure-einsum reference (test_sharpe_inference), and any
    non-finite output still raises.
    """
    with np.errstate(all='ignore'):
        psi, bandwidth = _hac_prewhitened_qs(y)
    if not (np.isfinite(psi).all() and np.isfinite(bandwidth)):
        raise FloatingPointError('Non-finite HAC estimate')
    return psi, bandwidth


def _hac_prewhitened_qs(y):
    T, d = y.shape
    lagged, current = y[:-1], y[1:]
    A = np.linalg.lstsq(lagged, current, rcond=None)[0].T
    u, s, vt = np.linalg.svd(A)
    A = u @ np.diag(np.minimum(s, MAX_PREWHITEN_SINGULAR_VALUE)) @ vt
    e = current - lagged @ A.T
    n = len(e)
    # Andrews (1991) automatic bandwidth, univariate AR(1) plug-in per column, unit weights.
    num = den = 0.
    for k in range(d):
        a, b = e[:-1, k], e[1:, k]
        rho = (a @ b) / (a @ a) if a @ a > 0 else 0.
        rho = float(np.clip(rho, -.97, .97))
        sigma2 = np.mean((b - rho*a)**2)
        num += 4*rho**2*sigma2**2 / (1-rho)**8
        den += sigma2**2 / (1-rho)**4
    alpha = num/den if den > 0 else 0.
    bandwidth = QS_BANDWIDTH_CONSTANT * (alpha*n)**.2 if alpha > 0 else 1e-12
    psi = e.T @ e / n
    for j in range(1, n):  # QS has unbounded support: use every lag
        w = qs_kernel(j/bandwidth)
        gamma_j = e[j:].T @ e[:-j] / n
        psi += w * (gamma_j + gamma_j.T)
    inverse = np.linalg.inv(np.eye(d) - A)
    return inverse @ psi @ inverse.T * T/(T-d), bandwidth


def standard_error(x, c):
    """Original-sample standard error of Delta = sum c_k SR_k (their Eq. 5)."""
    T = len(x)
    mu, gamma = moments(x)
    g = gradient(mu, gamma, c)
    y = np.hstack([x - mu, x**2 - gamma])
    # A contrast whose influence series is identically zero (e.g. two identical return series)
    # has no sampling variability; report it as degenerate instead of dividing noise by noise.
    if np.max(np.abs(y @ g)) <= 1e-12 * max(1., np.max(np.abs(y))):
        return 0., np.nan
    psi, bandwidth = hac_prewhitened_qs(y)
    return float(np.sqrt(max(g @ psi @ g, 0.) / T)), bandwidth


def circular_block_indices(rng, T, b, M):
    """(M, T) day indices: ceil(T/b) blocks with uniform circular starts, truncated to T."""
    blocks = -(-T // b)
    starts = rng.integers(0, T, size=(M, blocks))
    return ((starts[:, :, None] + np.arange(b)) % T).reshape(M, blocks*b)[:, :T]


class Comparison:
    """One contrast: which columns, with which weights."""
    def __init__(self, name, weights):
        self.name, self.weights = name, dict(weights)


def run(returns, rf, comparisons, block_size, repetitions, seed, alpha=.05, chunk=250):
    """Test every comparison with ONE shared set of circular-block resamples.

    returns: dict name -> Series of net returns (same dates as rf).
    comparisons: list of Comparison; weights map series name -> c_k.
    Returns a DataFrame with one row per comparison (daily units plus annualized columns).

    Floating-point warnings are silenced because numpy 2.0.2 on macOS Accelerate emits
    spurious ones from BLAS; real problems are caught by the explicit checks (NaN input, zero
    variance, degenerate bootstrap SE) and by the final finiteness check on every output.
    """
    with np.errstate(all='ignore'):
        table = _run(returns, rf, comparisons, block_size, repetitions, seed, alpha, chunk)
    numeric = table.select_dtypes('number').drop(columns=['hac_bandwidth'])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise FloatingPointError('Non-finite inference output')
    return table


def _run(returns, rf, comparisons, block_size, repetitions, seed, alpha, chunk):
    names, x = excess_matrix(returns, rf)
    T, K = x.shape
    if block_size < 1 or block_size > T:
        raise ValueError('Block size must be between 1 and T')
    column = {n: i for i, n in enumerate(names)}
    C = np.zeros((len(comparisons), K))
    for row, comp in enumerate(comparisons):
        for name, w in comp.weights.items():
            if name not in column:
                raise ValueError(f'{comp.name}: no return series named {name!r}')
            C[row, column[name]] = w
    mu, gamma = moments(x)
    sr = sharpe(mu, gamma)
    delta = C @ sr
    se, bandwidth = np.empty(len(comparisons)), np.empty(len(comparisons))
    for row, comp in enumerate(comparisons):
        used = np.flatnonzero(C[row])
        se[row], bandwidth[row] = standard_error(x[:, used], C[row, used])

    rng = np.random.default_rng(seed)
    l = T // block_size
    d_star = np.empty((repetitions, len(comparisons)))
    for start in range(0, repetitions, chunk):
        m = min(chunk, repetitions - start)
        idx = circular_block_indices(rng, T, block_size, m)
        xs = x[idx]                                         # (m, T, K)
        mu_s, gamma_s = xs.mean(1), (xs**2).mean(1)         # (m, K)
        var_s = gamma_s - mu_s**2
        if np.any(var_s <= 0):
            raise ValueError('A bootstrap sample has zero variance')
        sr_s = mu_s / np.sqrt(var_s)
        delta_s = sr_s @ C.T                                # (m, comparisons)
        head = xs[:, :l*block_size]
        z_mu = (head - mu_s[:, None]).reshape(m, l, block_size, K).sum(2) / np.sqrt(block_size)
        z_gamma = (head**2 - gamma_s[:, None]).reshape(m, l, block_size, K).sum(2) / np.sqrt(block_size)
        v = var_s**1.5
        g_mu, g_gamma = gamma_s / v, -mu_s / (2*v)          # per-series gradient pieces
        for row in range(len(comparisons)):
            proj = (z_mu * (C[row]*g_mu)[:, None]).sum(2) + (z_gamma * (C[row]*g_gamma)[:, None]).sum(2)
            s_star = np.sqrt((proj**2).mean(1) / T)
            with np.errstate(divide='ignore', invalid='ignore'):
                d_star[start:start+m, row] = np.abs(delta_s[:, row] - delta[row]) / s_star

    rows = []
    for row, comp in enumerate(comparisons):
        degenerate = se[row] == 0.
        if degenerate:
            if abs(delta[row]) > 1e-14:
                raise ValueError(f'{comp.name}: zero standard error with a nonzero difference')
            p, q = 1., 0.
        else:
            d = abs(delta[row]) / se[row]
            draws = d_star[:, row]
            if not np.isfinite(draws).all():
                raise ValueError(f'{comp.name}: degenerate bootstrap standard error')
            p = (np.sum(draws >= d) + 1) / (repetitions + 1)
            q = float(np.quantile(draws, 1 - alpha))
        lo, hi = delta[row] - q*se[row], delta[row] + q*se[row]
        rows.append(dict(comparison=comp.name, delta=delta[row], se=se[row], ci_low=lo, ci_high=hi,
                         p_value=p, critical_value=q, hac_bandwidth=bandwidth[row], degenerate=degenerate,
                         delta_annualized=delta[row]*np.sqrt(252), ci_low_annualized=lo*np.sqrt(252),
                         ci_high_annualized=hi*np.sqrt(252), days=T, block_size=block_size,
                         repetitions=repetitions, seed=seed, alpha=alpha))
    return pd.DataFrame(rows)


def holm(p_values):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted
