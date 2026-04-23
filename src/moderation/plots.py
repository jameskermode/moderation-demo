from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)  # headless by default; respected unless GUI already initialised
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def qq_plot(raw: ArrayLike, moderated: ArrayLike, out: str | Path) -> None:
    raw = _finite(raw)
    moderated = _finite(moderated)

    # Sort both independently: a Q-Q plot compares ordered sample quantiles.
    rs = np.sort(raw)
    ms = np.sort(moderated)
    # Interpolate to a common grid length if sizes differ (defensive; typically equal).
    n = min(rs.size, ms.size)
    if rs.size != n:
        rs = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, rs.size), rs)
    if ms.size != n:
        ms = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, ms.size), ms)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rs, ms, marker="o", linestyle="", markersize=3, label="raw vs moderated")
    lo = min(rs.min(), ms.min())
    hi = max(rs.max(), ms.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, label="y = x")
    ax.set_xlabel("Raw quantile")
    ax.set_ylabel("Moderated quantile")
    ax.set_title("Q-Q plot: raw vs moderated")
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    _save(fig, out)


def histogram_overlay(raw: ArrayLike, moderated: ArrayLike, out: str | Path) -> None:
    raw = _finite(raw)
    moderated = _finite(moderated)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(
        min(raw.min(), moderated.min()),
        max(raw.max(), moderated.max()),
        25,
    )
    ax.hist(raw, bins=bins, alpha=0.5, label="raw")
    ax.hist(moderated, bins=bins, alpha=0.5, label="moderated")
    ax.set_xlabel("Mark")
    ax.set_ylabel("Count")
    ax.set_title("Distribution: raw vs moderated")
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, out)


def _finite(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]


def _save(fig, out: str | Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
