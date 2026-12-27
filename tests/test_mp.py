import numpy as np
import pandas as pd
import pytest

from mpclean.backtest import walk_forward
from mpclean.data import clean_returns
from mpclean.estimators import (
    clip_correlation,
    ledoit_wolf_cov,
    min_variance_weights,
    mp_clipped_cov,
    sample_cov,
)
from mpclean.theory import density, edges, fit_noise


def noise(t, n, seed=0):
    return np.random.default_rng(seed).standard_normal((t, n))


@pytest.mark.parametrize("q,sigma2", [(0.1, 1.0), (0.5, 0.6), (0.9, 2.0)])
def test_density_integrates_to_one_with_mean_sigma2(q, sigma2):
    lo, hi = edges(q, sigma2)
    x = np.linspace(lo, hi, 400_001)
    p = density(x, q, sigma2)
    assert np.trapezoid(p, x) == pytest.approx(1, abs=1e-3)
    assert np.trapezoid(p * x, x) == pytest.approx(sigma2, abs=1e-3)


def test_noise_eigenvalues_fill_the_band():
    values = np.linalg.eigvalsh(np.corrcoef(noise(4000, 800), rowvar=False))
    lo, hi = edges(0.2)
    assert values.min() == pytest.approx(lo, abs=0.03)
    assert values.max() == pytest.approx(hi, abs=0.05)


def test_fit_finds_planted_factors():
    t, n, rng = 2000, 400, np.random.default_rng(1)
    loadings = np.linalg.qr(rng.standard_normal((n, 3)))[0] * np.sqrt([80, 20, 8])
    x = rng.standard_normal((t, 3)) @ loadings.T + noise(t, n, 2) * np.sqrt(0.7)
    sigma2, k = fit_noise(np.linalg.eigvalsh(x.T @ x / t), n / t)
    assert k == 3
    # The two smaller factors stay in the average, so it sits a little above 0.7.
    assert 0.7 < sigma2 < 0.8


def test_fit_does_not_run_away_on_uneven_noise():
    t, n, rng = 1200, 400, np.random.default_rng(2)
    beta = rng.uniform(0.2, 2.0, n)  # stocks differ in how much is market, how much noise
    x = np.outer(rng.standard_normal(t), beta) + rng.standard_t(4, (t, n))
    _, k = fit_noise(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)), n / t)
    assert 1 <= k <= 0.05 * n


def test_clipping_keeps_a_valid_correlation_matrix():
    x = noise(300, 100) + 0.8 * noise(300, 1, 5)
    corr, k = clip_correlation(np.corrcoef(x, rowvar=False), 1 / 3)
    assert k == 1
    np.testing.assert_allclose(np.diag(corr), 1)
    np.testing.assert_allclose(corr, corr.T)
    assert np.linalg.eigvalsh(corr).min() > 0


def test_min_variance_matches_two_asset_formula():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w0 = (0.09 - 0.01) / (0.04 + 0.09 - 0.02)
    np.testing.assert_allclose(min_variance_weights(cov), [w0, 1 - w0])


def test_ledoit_wolf_matches_the_direct_formula():
    x = noise(60, 8, 3) @ np.diag(np.arange(1, 9))
    c = x - x.mean(axis=0)
    t, n = c.shape
    s = c.T @ c / t
    mu = np.trace(s) / n
    d2 = np.sum((s - mu * np.eye(n)) ** 2)
    b2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in c) / t**2
    rho = min(b2 / d2, 1)
    np.testing.assert_allclose(ledoit_wolf_cov(x), rho * mu * np.eye(n) + (1 - rho) * s)


def test_cleaning_lowers_true_risk_when_the_truth_is_known():
    n, t = 150, 200
    beta = np.random.default_rng(4).uniform(0.5, 1.5, n)
    true = np.outer(beta, beta) + np.eye(n)
    x = noise(t, n, 6) @ np.linalg.cholesky(true).T

    def risk(cov):
        w = min_variance_weights(cov)
        return w @ true @ w

    assert risk(mp_clipped_cov(x)) < 0.6 * risk(sample_cov(x))


def test_backtest_never_looks_ahead():
    idx = pd.bdate_range("2020-01-01", periods=200)
    base = pd.DataFrame(noise(200, 20) * 0.01, index=idx)
    changed = base.copy()
    changed.iloc[142:] *= -3
    a, _ = walk_forward(base, window=100)
    b, _ = walk_forward(changed, window=100)
    pd.testing.assert_frame_equal(a.iloc[:42], b.iloc[:42])


def test_clean_returns_drops_short_histories_and_fills_forward():
    idx = pd.bdate_range("2020-01-01", periods=200)
    prices = pd.DataFrame({"A": 100.0, "B": 50.0, "C": 20.0, "D": 30.0, "NEW": 10.0}, index=idx)
    prices.loc[idx[:100], "NEW"] = np.nan
    prices.loc[idx[50], "B"] = np.nan
    prices.loc[idx[51], "B"] = 55.0
    r = clean_returns(prices)
    assert list(r.columns) == ["A", "B", "C", "D"]
    assert r.loc[idx[50], "B"] == 0
    assert r.loc[idx[51], "B"] == pytest.approx(0.1)
