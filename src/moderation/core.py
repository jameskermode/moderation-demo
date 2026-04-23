from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

TargetSpec = Union[tuple[float, float], ArrayLike]


@dataclass(frozen=True)
class Moderator:
    xs: np.ndarray
    ys: np.ndarray

    def __call__(self, x: ArrayLike) -> np.ndarray:
        return np.interp(np.asarray(x, dtype=float), self.xs, self.ys)


def build_moderator(
    raw: ArrayLike,
    *,
    target: TargetSpec,
    fix_endpoints: bool = True,
    lo: float = 0.0,
    hi: float = 100.0,
) -> Moderator:
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1:
        raise ValueError("raw must be 1-D")
    if raw.size == 0:
        raise ValueError("raw is empty")

    if _is_mean_std_tuple(target):
        target_mean, target_std = float(target[0]), float(target[1])
        y = _linear_rescale(raw, target_mean, target_std)
    else:
        target_sample = np.asarray(target, dtype=float).ravel()
        if target_sample.size == 0:
            raise ValueError("target sample is empty")
        y = _quantile_map(raw, target_sample)

    return _build_knots(raw, y, fix_endpoints=fix_endpoints, lo=lo, hi=hi)


def moderate(raw: ArrayLike, **kwargs) -> np.ndarray:
    m = build_moderator(raw, **kwargs)
    return m(np.asarray(raw, dtype=float))


def _is_mean_std_tuple(target: TargetSpec) -> bool:
    if isinstance(target, tuple) and len(target) == 2:
        return all(np.isscalar(v) for v in target)
    return False


def _linear_rescale(raw: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    raw_mean = raw.mean()
    raw_std = raw.std(ddof=0)
    if raw_std == 0:
        return np.full_like(raw, target_mean, dtype=float)
    return (raw - raw_mean) / raw_std * target_std + target_mean


def _quantile_map(raw: np.ndarray, target_sample: np.ndarray) -> np.ndarray:
    n = raw.size
    ranks = stats.rankdata(raw, method="average")
    q = ranks / (n + 1)
    return np.quantile(target_sample, q)


def _build_knots(
    raw: np.ndarray,
    y: np.ndarray,
    *,
    fix_endpoints: bool,
    lo: float,
    hi: float,
) -> Moderator:
    order = np.argsort(raw, kind="stable")
    rx = raw[order]
    ry = y[order]

    if fix_endpoints:
        ry = np.clip(ry, lo, hi)

    # Aggregate duplicate raw values (ties share a single knot with the mean y)
    unique_rx, inverse = np.unique(rx, return_inverse=True)
    sums = np.zeros_like(unique_rx, dtype=float)
    counts = np.zeros_like(unique_rx, dtype=float)
    np.add.at(sums, inverse, ry)
    np.add.at(counts, inverse, 1.0)
    unique_ry = sums / counts

    xs = unique_rx
    ys = unique_ry

    if fix_endpoints:
        if xs[0] > lo:
            xs = np.concatenate([[lo], xs])
            ys = np.concatenate([[lo], ys])
        else:
            # raw already hits lo: force the moderated value at that knot to lo
            ys = ys.copy()
            ys[0] = lo
        if xs[-1] < hi:
            xs = np.concatenate([xs, [hi]])
            ys = np.concatenate([ys, [hi]])
        else:
            ys = ys.copy()
            ys[-1] = hi

    # Enforce non-decreasing ys (cheap insurance — quantile-map on ties and anchoring can't violate this in theory)
    ys = np.maximum.accumulate(ys)

    return Moderator(xs=xs, ys=ys)
