"""Charts for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .theory import density, edges

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {
    "Raw sample": "#257de0",
    "MP cleaned": "#f47230",
    "Ledoit-Wolf": "#00b894",
    "Equal weight": "#8a8a8a",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def spectrum(values: np.ndarray, q: float, sigma2: float, k: int, path: Path) -> None:
    hi = edges(q, sigma2)[1]
    limit = 4.0
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(0, limit, 81)
    share = 1 / (len(values) * np.diff(bins))
    ax.hist(
        values[values < limit],
        bins=bins,
        weights=np.full((values < limit).sum(), share[0]),
        color="#9dc8f7",
        edgecolor="white",
        linewidth=0.8,
        label="Real eigenvalues",
    )
    x = np.linspace(1e-4, limit, 4000)
    ax.plot(x, density(x, q), color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Pure noise, σ² = 1")
    ax.plot(x, density(x, q, sigma2), color="#f47230", lw=2, label=f"Noise without the market, σ² = {sigma2:.2f}")
    ax.annotate(
        f"{k} eigenvalues lie above {hi:.2f};\nthe largest, the market, is {values.max():.0f}",
        xy=(hi, 0.02),
        xytext=(2.4, 0.55),
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax.set(xlabel="Eigenvalue (cut off at 4)", ylabel="Density", xlim=(0, limit))
    ax.set_title(f"Only {k} of {len(values)} eigenvalues rise above the noise")
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def volatility(table: pd.DataFrame, path: Path) -> None:
    """Realised volatility against estimation window, one line per estimator."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    wide = table.pivot(index="window", columns="estimator", values="realised_vol") * 100
    for name, color in COLORS.items():
        ax.plot(wide.index, wide[name], color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
    ax.set_xticks(wide.index)
    ax.set(xlabel="Days used to estimate the matrix", ylabel="Realised volatility, % a year")
    ax.set_ylim(0)
    ax.set_title("Out-of-sample risk of each minimum variance portfolio")
    ax.grid(axis="y")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.savefig(path)
    plt.close(fig)
