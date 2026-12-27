"""Walk-forward comparison of covariance estimators."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .estimators import ledoit_wolf_cov, min_variance_weights, mp_clipped_cov, sample_cov

DAYS = 252
ESTIMATORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Raw sample": sample_cov,
    "MP cleaned": mp_clipped_cov,
    "Ledoit-Wolf": ledoit_wolf_cov,
}


def walk_forward(
    returns: pd.DataFrame, window: int, hold: int = 21
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate on the last `window` days, hold for the next `hold`, move on.

    Returns daily out-of-sample portfolio returns and, for each rebalance, the
    predicted volatility, turnover and gross exposure. Inside a holding period the
    weights drift with prices, as they would in a real account.
    """
    data = returns.to_numpy()
    t, n = data.shape
    if window <= n:
        raise ValueError(f"window ({window}) must be larger than the number of stocks ({n})")
    daily = {name: [] for name in [*ESTIMATORS, "Equal weight"]}
    log = []
    drifted: dict[str, np.ndarray] = {}
    for start in range(window, t, hold):
        past, future = data[start - window : start], data[start : start + hold]
        growth = np.vstack([np.ones(n), np.cumprod(1 + future, axis=0)])
        for name in daily:
            if name == "Equal weight":
                w, predicted = np.full(n, 1 / n), np.nan
            else:
                cov = ESTIMATORS[name](past)
                w = min_variance_weights(cov)
                predicted = np.sqrt(w @ cov @ w * DAYS)
            value = growth @ w
            daily[name].append(value[1:] / value[:-1] - 1)
            turnover = np.abs(w - drifted[name]).sum() if name in drifted else np.nan
            drifted[name] = w * growth[-1] / value[-1]
            log.append(
                {
                    "date": returns.index[start],
                    "estimator": name,
                    "predicted_vol": predicted,
                    "turnover": turnover,
                    "gross": np.abs(w).sum(),
                }
            )
    out = pd.DataFrame({k: np.concatenate(v) for k, v in daily.items()}, index=returns.index[window:])
    return out, pd.DataFrame(log)


def summarise(daily: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    per = log.groupby("estimator")
    table = pd.DataFrame(
        {
            "predicted_vol": per["predicted_vol"].mean(),
            "realised_vol": daily.std() * np.sqrt(DAYS),
            "turnover": per["turnover"].mean(),
            "gross": per["gross"].mean(),
        }
    )
    return table.loc[daily.columns]


def bootstrap_vol_gap(
    a: pd.Series, b: pd.Series, block: int = 21, draws: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    """vol(a) - vol(b), annualised, with a 95% circular block bootstrap interval.

    The same days are drawn for both, and in blocks, because volatility clusters.
    """
    rng = np.random.default_rng(seed)
    x = np.column_stack([a, b])
    t = len(x)
    scale = np.sqrt(DAYS)
    starts = rng.integers(0, t, size=(draws, -(-t // block)))
    gaps = np.empty(draws)
    for i, s in enumerate(starts):
        rows = ((s[:, None] + np.arange(block)) % t).ravel()[:t]
        vol = x[rows].std(axis=0, ddof=1)
        gaps[i] = (vol[0] - vol[1]) * scale
    point = (x[:, 0].std(ddof=1) - x[:, 1].std(ddof=1)) * scale
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def study(
    returns: pd.DataFrame, longest: int, window: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Backtest one window, scored on the days that the longest window allows."""
    daily, log = walk_forward(returns.iloc[longest - window :], window)
    table = summarise(daily, log).rename_axis("estimator").reset_index().assign(window=window)
    gaps = []
    for other in ("Raw sample", "Ledoit-Wolf"):
        point, lo, hi = bootstrap_vol_gap(daily[other], daily["MP cleaned"])
        gaps.append({"window": window, "versus": other, "gap": point, "low": lo, "high": hi})
    return table, pd.DataFrame(gaps), daily
