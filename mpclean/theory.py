"""The Marchenko-Pastur law and how to fit its noise level to real eigenvalues."""

from __future__ import annotations

import numpy as np


def edges(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """Smallest and largest eigenvalue that pure noise produces, q = N / T."""
    if q <= 0 or sigma2 <= 0:
        raise ValueError("q and sigma2 must be positive")
    root = np.sqrt(q)
    return sigma2 * (1 - root) ** 2, sigma2 * (1 + root) ** 2


def density(x: np.ndarray, q: float, sigma2: float = 1.0) -> np.ndarray:
    """Marchenko-Pastur density. For q > 1 this is only the continuous part."""
    lo, hi = edges(q, sigma2)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    inside = (x > lo) & (x < hi)
    xi = x[inside]
    out[inside] = np.sqrt((hi - xi) * (xi - lo)) / (2 * np.pi * q * sigma2 * xi)
    return out


def fit_noise(eigenvalues: np.ndarray, q: float) -> tuple[float, int]:
    """Estimate the noise variance and count the eigenvalues above the noise band.

    A correlation matrix has average eigenvalue 1, but the market factor alone holds
    a large share of the total. What is left for noise is less than 1, so using
    sigma2 = 1 puts the upper edge too high and hides real factors. Following Laloux
    et al. (1999), the largest eigenvalue is taken out once and sigma2 is the average
    of the rest.

    Repeating the step until nothing changes looks more thorough, but it runs away on
    real stocks: their noise is not uniform, so each pass lowers the edge into the
    bulk and calls more of it signal.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    values = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    sigma2 = values[1:].mean()
    k = int((values > edges(q, sigma2)[1]).sum())
    return float(sigma2), k
