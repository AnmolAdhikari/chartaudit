"""Anscombe checks: does a summary statistic tell the whole story?

Anscombe's quartet (1973) is four datasets with the same mean, variance,
correlation and regression line that look completely different when plotted.
:func:`check_data` looks for the patterns that made them different:

* a curved relationship summarised by a straight line         (dataset II)
* a single outlier dragging the correlation                    (dataset III)
* a single high-leverage point creating the whole correlation  (dataset IV)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._report import Issue, Report

# Anscombe, F. J. (1973). Graphs in Statistical Analysis. The American Statistician 27(1).
_X123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
_ANSCOMBE = {
    "I": (_X123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (_X123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (_X123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": (
        [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
        [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89],
    ),
}


def load_anscombe() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return Anscombe's quartet as ``{"I": (x, y), ..., "IV": (x, y)}``."""
    return {k: (np.array(x, float), np.array(y, float)) for k, (x, y) in _ANSCOMBE.items()}


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))


def _ranks(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), without scipy."""
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(len(a), dtype=float)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def _r2(y: np.ndarray, fitted: np.ndarray) -> float:
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float("nan") if ss_tot == 0 else float(1 - ((y - fitted) ** 2).sum() / ss_tot)


def _loo_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson r with each point left out, in O(n) using running sums."""
    n = len(x)
    sx, sy = x.sum() - x, y.sum() - y
    sxx, syy = (x * x).sum() - x * x, (y * y).sum() - y * y
    sxy = (x * y).sum() - x * y
    m = n - 1
    cov = sxy - sx * sy / m
    vx = sxx - sx * sx / m
    vy = syy - sy * sy / m
    with np.errstate(divide="ignore", invalid="ignore"):
        return cov / np.sqrt(vx * vy)


def _fmt(v: Any) -> str:
    return f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v)


def check_data(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    label: str | None = None,
    influence_threshold: float = 0.1,
    curvature_threshold: float = 0.1,
    leverage_threshold: float = 0.5,
) -> Report:
    """Check whether the usual summary of ``y`` vs ``x`` hides something.

    Parameters
    ----------
    x, y:
        Paired numeric observations. Pairs with a missing value are dropped.
    label:
        Optional name used in the report title.
    influence_threshold:
        Flag an outlier if removing it changes Pearson's r by more than this.
    curvature_threshold:
        Flag curvature if a quadratic fit explains this much more variance
        (R squared) than the straight line.
    leverage_threshold:
        Flag a point whose regression leverage exceeds this (1.0 means the
        line is forced through that single point).

    Returns
    -------
    Report
        ``metrics`` holds n, means, standard deviations, Pearson r,
        Spearman rho, slope, intercept and both R squared values.
    """
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have the same length, got {len(xa)} and {len(ya)}.")
    keep = np.isfinite(xa) & np.isfinite(ya)
    dropped = int((~keep).sum())
    xa, ya = xa[keep], ya[keep]
    n = len(xa)
    title = "DataReport" + (f"  {label}" if label else "")
    issues: list[Issue] = []
    if dropped:
        issues.append(Issue("info", "missing_values", f"dropped {dropped} pair(s) with NaN/inf."))
    if n < 4:
        issues.append(Issue("info", "too_few_points", f"only {n} point(s); checks skipped."))
        return Report(title, {"n": n}, issues)

    r = _pearson(xa, ya)
    rho = _pearson(_ranks(xa), _ranks(ya))
    sxx = ((xa - xa.mean()) ** 2).sum()
    if sxx > 0:
        slope = float(((xa - xa.mean()) * (ya - ya.mean())).sum() / sxx)
        intercept = float(ya.mean() - slope * xa.mean())
        lin_r2 = _r2(ya, intercept + slope * xa)
    else:
        slope = intercept = lin_r2 = float("nan")

    metrics: dict[str, Any] = {
        "n": n,
        "mean_x": float(xa.mean()), "mean_y": float(ya.mean()),
        "sd_x": float(xa.std(ddof=1)), "sd_y": float(ya.std(ddof=1)),
        "pearson_r": r, "spearman_rho": rho,
        "slope": slope, "intercept": intercept,
        "r2_linear": lin_r2, "r2_quadratic": None,
    }

    n_unique_x = len(np.unique(xa))
    if sxx == 0:
        issues.append(Issue("warning", "constant_x", "x never varies; no relationship can be estimated."))
        return Report(title, metrics, issues)

    # ---- dataset IV: one point creates the whole relationship -------------
    leverage = 1.0 / n + (xa - xa.mean()) ** 2 / sxx
    i_lev = int(leverage.argmax())
    if leverage[i_lev] > leverage_threshold:
        issues.append(Issue(
            "warning", "high_leverage",
            f"the point (x={_fmt(xa[i_lev])}, y={_fmt(ya[i_lev])}) has leverage "
            f"{leverage[i_lev]:.2f}: the regression line is essentially forced through it"
            + (f"; x takes only {n_unique_x} distinct values" if n_unique_x <= 3 else "")
            + ". Plot the data before trusting r.",
        ))

    # ---- dataset III: one outlier drags the correlation ------------------
    loo = _loo_pearson(xa, ya)
    delta = np.abs(loo - r)
    delta[~np.isfinite(delta)] = 0.0
    i_inf = int(delta.argmax())
    resid = ya - (intercept + slope * xa)
    mad = np.median(np.abs(resid - np.median(resid)))
    robust_z = np.abs(resid - np.median(resid)) / (1.4826 * mad) if mad > 0 else np.zeros(n)
    already_flagged = i_inf == i_lev and leverage[i_lev] > leverage_threshold
    if delta[i_inf] > influence_threshold and not already_flagged:
        if robust_z[i_inf] > 3.5 or delta[i_inf] > 2 * influence_threshold:
            issues.append(Issue(
                "warning", "influential_outlier",
                f"removing the point (x={_fmt(xa[i_inf])}, y={_fmt(ya[i_inf])}) changes "
                f"Pearson's r from {r:.3f} to {loo[i_inf]:.3f}. One point is shaping the summary.",
            ))

    # ---- dataset II: a curve summarised by a line ------------------------
    if n_unique_x >= 3 and n >= 5:
        coeffs = np.polyfit(xa, ya, 2)
        quad_r2 = _r2(ya, np.polyval(coeffs, xa))
        metrics["r2_quadratic"] = quad_r2
        if np.isfinite(quad_r2) and quad_r2 - lin_r2 > curvature_threshold:
            issues.append(Issue(
                "warning", "nonlinear",
                f"a curve fits much better than a straight line (R^2 {lin_r2:.2f} -> "
                f"{quad_r2:.2f}); Pearson's r = {r:.3f} describes the wrong shape.",
            ))

    if np.isfinite(r) and np.isfinite(rho) and abs(r - rho) > 0.25:
        issues.append(Issue(
            "info", "pearson_spearman_gap",
            f"Pearson r = {r:.3f} but Spearman rho = {rho:.3f}; the linear and rank "
            "correlations disagree, so look at the scatter plot.",
        ))
    return Report(title, metrics, issues)
