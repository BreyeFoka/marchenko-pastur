"""Run the whole study: python -m mpclean"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .backtest import study
from .data import clean_returns, download_prices, sp500_symbols
from .theory import edges, fit_noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--end", default="2026-12-01")
    parser.add_argument("--windows", type=int, nargs="+", default=[504, 756, 1008, 1260])
    parser.add_argument("--jobs", type=int, default=4, help="windows to run at the same time")
    parser.add_argument("--cache", type=Path, default=Path("data/prices.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    symbols = [] if args.cache.exists() else sp500_symbols()
    returns = clean_returns(download_prices(symbols, args.start, args.end, args.cache))
    n = returns.shape[1]
    print(f"{n} stocks, {len(returns)} days, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")

    recent = returns.iloc[-max(args.windows) :]
    q = n / len(recent)
    values = np.linalg.eigvalsh(np.corrcoef(recent.to_numpy(), rowvar=False))
    sigma2, k = fit_noise(values, q)
    naive = int((values > edges(q)[1]).sum())
    print(f"last {len(recent)} days: q = {q:.2f}, largest eigenvalue {values.max():.1f} ({values.max() / n:.0%})")
    print(f"above the edge: {naive} with sigma2 = 1, {k} after refitting (sigma2 = {sigma2:.2f})")
    plots.spectrum(values, q, sigma2, k, args.out / "spectrum.png")

    # Every window is scored on the same days, the ones the longest window allows.
    longest = max(args.windows)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        studies = list(pool.map(partial(study, returns, longest), args.windows))
    tables, gaps, dailies = zip(*studies)
    daily = dailies[0]
    table, gap = pd.concat(tables, ignore_index=True), pd.concat(gaps, ignore_index=True)
    print(f"out of sample from {daily.index[0]:%Y-%m-%d}, {len(daily)} days\n")
    print(table.set_index(["window", "estimator"]).round(4).to_string())
    print("\nvolatility of the other estimator minus MP cleaned, with 95% interval")
    print(gap.round(4).to_string(index=False))
    table.to_csv(args.out / "results.csv", index=False, float_format="%.6f")
    gap.to_csv(args.out / "gaps.csv", index=False, float_format="%.6f")
    plots.volatility(table, args.out / "volatility.png")


if __name__ == "__main__":
    main()
