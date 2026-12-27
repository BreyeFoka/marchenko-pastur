"""Covariance estimators and the minimum variance portfolio."""

from __future__ import annotations

import numpy as np

from .theory import fit_noise


def sample_cov(returns: np.ndarray) -> np.ndarray:
    return np.cov(returns, rowvar=False)


def clip_correlation(corr: np.ndarray, q: float) -> tuple[np.ndarray, int]:
    """Replace the noise eigenvalues by their average and keep the signal ones."""
    values, vectors = np.linalg.eigh(corr)  # ascending
    _, k = fit_noise(values, q)
    cleaned = values.copy()
    noise = slice(0, len(values) - k)
    cleaned[noise] = values[noise].mean()  # the trace does not change
    out = (vectors * cleaned) @ vectors.T
    scale = np.sqrt(np.diag(out))
    out /= np.outer(scale, scale)  # back to ones on the diagonal
    return (out + out.T) / 2, k


def mp_clipped_cov(returns: np.ndarray) -> np.ndarray:
    t, n = returns.shape
    vol = returns.std(axis=0, ddof=1)
    corr, _ = clip_correlation(np.corrcoef(returns, rowvar=False), n / t)
    return corr * np.outer(vol, vol)


def ledoit_wolf_cov(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage toward a scaled identity."""
    t, n = returns.shape
    x = returns - returns.mean(axis=0)
    s = x.T @ x / t
    mu = np.trace(s) / n
    d2 = ((s - mu * np.eye(n)) ** 2).sum()
    # Sum over days of ||x x' - S||^2, expanded so no N x N matrix is built per day.
    b2 = (((x**2).sum(axis=1) ** 2).sum() - t * (s**2).sum()) / t**2
    shrink = min(max(b2 / d2, 0.0), 1.0)
    return shrink * mu * np.eye(n) + (1 - shrink) * s


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Weights that sum to one with the lowest variance. Shorting is allowed."""
    w = np.linalg.solve(cov, np.ones(len(cov)))
    return w / w.sum()
