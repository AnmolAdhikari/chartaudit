"""Chart checks for matplotlib figures: lie factor, data-ink ratio and friends."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer
from matplotlib.figure import Figure, SubFigure
from matplotlib.patches import Wedge

from ._data import check_data
from ._report import Issue, Report

_RAINBOW = {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "gist_ncar", "prism"}


# ============================================================== lie factor
@dataclass(frozen=True)
class LieFactor:
    """Lie factor of one bar series (Tufte, 1983).

    ``value = visual effect / data effect``, where an *effect* is the relative
    difference between the largest and smallest bar. Tufte's tolerance is
    0.95 to 1.05; ``inf`` means a bar is drawn with zero length.
    """

    value: float
    smallest: float
    largest: float
    visual_ratio: float
    data_ratio: float
    axis_range: tuple[float, float]
    orientation: str


def _bar_lie_factor(ax: Axes, container: BarContainer) -> LieFactor | None:
    rects = [p for p in container.patches if p.get_visible()]
    if len(rects) < 2:
        return None
    horizontal = getattr(container, "orientation", None) == "horizontal"
    if horizontal:
        starts = np.array([p.get_x() for p in rects])
        lengths = np.array([p.get_width() for p in rects])
        lo, hi = sorted(ax.get_xlim())
        scale = ax.get_xscale()
    else:
        starts = np.array([p.get_y() for p in rects])
        lengths = np.array([p.get_height() for p in rects])
        lo, hi = sorted(ax.get_ylim())
        scale = ax.get_yscale()
    if scale != "linear":
        return None
    if not np.allclose(starts, starts[0]):  # stacked bars: lengths are not totals
        return None
    base = float(starts[0])
    tops = starts + lengths
    sign = np.sign(np.median(tops - 0.0)) or 1.0
    values = (tops * sign)  # data values measured from the true zero
    if (values <= 0).any():  # mixed signs: effect sizes are not comparable
        return None
    vis = np.abs(np.clip(tops, lo, hi) - np.clip(base, lo, hi))
    i_small, i_large = int(values.argmin()), int(values.argmax())
    vmin, vmax = float(values[i_small]), float(values[i_large])
    if np.isclose(vmin, vmax):
        return None
    data_effect = (vmax - vmin) / vmin
    lmin, lmax = float(vis[i_small]), float(vis[i_large])
    if lmin <= 0:
        visual_effect = float("inf")
        value = float("inf")
    else:
        visual_effect = (lmax - lmin) / lmin
        value = visual_effect / data_effect
    return LieFactor(
        value=value,
        smallest=vmin * sign,
        largest=vmax * sign,
        visual_ratio=(lmax / lmin) if lmin > 0 else float("inf"),
        data_ratio=vmax / vmin,
        axis_range=(float(lo), float(hi)),
        orientation="horizontal" if horizontal else "vertical",
    )


def lie_factor(ax: Axes) -> float | None:
    """Worst (furthest from 1) lie factor among the bar series on ``ax``.

    Returns ``None`` if the axes has no bar series a lie factor applies to
    (lines, log axes, stacked bars and mixed-sign bars are skipped).
    """
    found = [lf for c in ax.containers if isinstance(c, BarContainer)
             if (lf := _bar_lie_factor(ax, c)) is not None]
    if not found:
        return None
    return max(found, key=lambda lf: abs(np.log(lf.value)) if np.isfinite(lf.value) and lf.value > 0
               else float("inf")).value


# ========================================================== data-ink ratio
def _figure_of(obj: Figure | SubFigure | Axes) -> Figure:
    fig = obj.figure if isinstance(obj, Axes) else obj
    while isinstance(fig, SubFigure):
        fig = fig.figure
    return fig  # type: ignore[return-value]


def _is_colorbar(ax: Axes) -> bool:
    return getattr(ax, "_colorbar", None) is not None


def _non_data_artists(fig: Figure) -> list[Artist]:
    arts: list[Artist] = []
    for ax in fig.axes:
        if _is_colorbar(ax):
            arts.append(ax)
            continue
        arts += list(ax.spines.values())
        arts += [ax.xaxis, ax.yaxis, ax.patch, ax.title]
        arts += [t for t in (getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)) if t]
        arts += list(ax.texts)
        if (leg := ax.get_legend()) is not None:
            arts.append(leg)
        if getattr(ax, "name", "") == "3d":
            arts += [getattr(ax, "zaxis", None)] if getattr(ax, "zaxis", None) else []
    arts += list(fig.texts) + list(fig.legends)
    if getattr(fig, "_suptitle", None) is not None:
        arts.append(fig._suptitle)
    return [a for a in arts if a is not None]


def _render(fig: Figure, dpi: float) -> np.ndarray:
    from matplotlib.image import imread

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    img = imread(buf, format="png")  # floats in [0, 1]
    return (img * 255).round().astype(np.uint8)


def _ink(img: np.ndarray, background: np.ndarray) -> float:
    diff = np.abs(img[..., :3].astype(np.int16) - background[:3].astype(np.int16))
    return float(diff.max(axis=-1).sum() / 255.0)


def data_ink_ratio(fig: Figure | Axes, dpi: float = 72) -> float:
    """Tufte's data-ink ratio of a rendered figure, between 0 and 1.

    The figure is rendered twice: once as is, and once with only the data
    marks (lines, bars, points, images, filled areas) visible. Ink is the
    colour distance of each pixel from the figure background, so a pale
    gridline counts for less than a black one. Axes, ticks, labels,
    gridlines, legends, titles, annotations, colorbars and coloured axes
    backgrounds are all counted as non-data ink.
    """
    fig = _figure_of(fig)
    background = (np.array(to_rgba(fig.get_facecolor())) * 255).round()
    total = _ink(_render(fig, dpi), background)
    if total == 0:
        return float("nan")
    hidden = [(a, a.get_visible()) for a in _non_data_artists(fig)]
    try:
        for a, _ in hidden:
            a.set_visible(False)
        data = _ink(_render(fig, dpi), background)
    finally:
        for a, was in hidden:
            a.set_visible(was)
    return min(1.0, data / total)


def _ink_suggestions(fig: Figure) -> list[str]:
    tips: list[str] = []
    for ax in fig.axes:
        if _is_colorbar(ax):
            continue
        if any(g.get_visible() for g in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines()):
            tips.append("lighten or remove gridlines")
        if ax.spines["top"].get_visible() and ax.spines["right"].get_visible():
            tips.append("remove the top and right spines")
        face, figface = to_rgba(ax.get_facecolor()), to_rgba(fig.get_facecolor())
        if not np.allclose(face[:3], figface[:3]) and face[3] > 0:
            tips.append("drop the coloured axes background")
        leg = ax.get_legend()
        if leg is not None and leg.get_frame_on():
            tips.append("remove the legend frame (or label lines directly)")
    return list(dict.fromkeys(tips))


# =================================================================== check
def _axes_of(obj: Figure | SubFigure | Axes) -> list[Axes]:
    if isinstance(obj, Axes):
        return [obj]
    return [ax for ax in obj.get_axes()]


def _has_data(ax: Axes) -> bool:
    return bool(ax.lines or ax.collections or ax.images or
                any(isinstance(c, BarContainer) for c in ax.containers) or
                any(isinstance(p, Wedge) for p in ax.patches))


def check(
    fig: Figure | SubFigure | Axes,
    *,
    data_ink: bool = True,
    scatter_data: bool = True,
    dpi: float = 72,
) -> Report:
    """Audit a matplotlib figure (or a single Axes) for misleading design.

    Checks
    ------
    * ``lie_factor``: bar lengths exaggerate or shrink differences
      (usually a bar chart whose value axis does not start at zero)
    * ``data_ink_ratio``: share of ink that shows data, with tips
    * ``dual_axis``: two y-axes on one plot invite false comparisons
    * ``three_d``: 3D projection distorts lengths and areas
    * ``pie_slices``: pies with many slices are hard to compare
    * ``rainbow_colormap``: perceptually non-uniform colormaps
    * ``missing_axis_label``: an axis with data but no label
    * Anscombe checks on every scatter series (see :func:`check_data`)

    Parameters
    ----------
    data_ink:
        Compute the data-ink ratio (renders the figure twice).
    scatter_data:
        Run :func:`check_data` on scatter series with at least 4 points.
    dpi:
        Resolution for the data-ink rendering.
    """
    axes = _axes_of(fig)
    figure = _figure_of(fig)
    issues: list[Issue] = []
    metrics: dict[str, Any] = {"axes": 0}
    lie_values: list[float] = []

    def where(ax: Axes) -> str:
        title = ax.get_title()
        if title:
            return f"'{title}'"
        plot_axes = [a for a in figure.axes if not _is_colorbar(a)]
        return f"axes {plot_axes.index(ax) + 1}" if ax in plot_axes and len(plot_axes) > 1 else "chart"

    for ax in axes:
        if _is_colorbar(ax):
            continue
        metrics["axes"] += 1

        # ---------------- lie factor
        for c in ax.containers:
            if not isinstance(c, BarContainer):
                continue
            lf = _bar_lie_factor(ax, c)
            if lf is None:
                continue
            lie_values.append(lf.value)
            axis = "x" if lf.orientation == "horizontal" else "y"
            if not np.isfinite(lf.value):
                issues.append(Issue(
                    "error", "lie_factor",
                    f"{where(ax)}: the bar for {lf.smallest:g} is invisible because the {axis}-axis "
                    f"starts at {lf.axis_range[0]:g}; start bar axes at zero.",
                ))
            elif not 0.95 <= lf.value <= 1.05:
                sev = "error" if (lf.value >= 1.5 or lf.value <= 1 / 1.5) else "warning"
                cause = (f"the {axis}-axis starts at {lf.axis_range[0]:g}, not 0"
                         if lf.axis_range[0] > 0 or lf.axis_range[1] < 0
                         else f"the {axis}-axis is clipped at {lf.axis_range[1]:g}")
                issues.append(Issue(
                    sev, "lie_factor",
                    f"{where(ax)}: lie factor {lf.value:.2f}. The largest bar looks "
                    f"{lf.visual_ratio:.2f}x the smallest but the data ratio is "
                    f"{lf.data_ratio:.2f}x ({lf.largest:g} vs {lf.smallest:g}) because {cause}.",
                ))

        # ---------------- 3D, pies, colormaps, labels
        if getattr(ax, "name", "") == "3d":
            issues.append(Issue("warning", "three_d",
                                f"{where(ax)}: 3D projection distorts lengths and angles; "
                                "use a 2D chart unless the third dimension is essential."))
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        if len(wedges) > 5:
            issues.append(Issue("warning", "pie_slices",
                                f"{where(ax)}: pie with {len(wedges)} slices; angles are hard to "
                                "compare beyond ~5, consider a sorted bar chart."))
        for mappable in list(ax.images) + list(ax.collections):
            cmap = getattr(mappable, "get_cmap", lambda: None)()
            name = getattr(cmap, "name", "")
            if name in _RAINBOW and getattr(mappable, "get_array", lambda: None)() is not None:
                issues.append(Issue("warning", "rainbow_colormap",
                                    f"{where(ax)}: colormap '{name}' is not perceptually uniform "
                                    "and creates false boundaries; use 'viridis' or 'cividis'."))
                break
        if _has_data(ax) and not wedges and getattr(ax, "name", "") != "3d":
            missing = [a for a, lab in (("x", ax.get_xlabel()), ("y", ax.get_ylabel())) if not lab]
            if "x" in missing and any(
                sib.get_xlabel() for sib in ax.get_shared_x_axes().get_siblings(ax) if sib is not ax
            ):
                missing.remove("x")  # shared x axes are usually labelled once
            if "x" in missing and not ax.xaxis.get_visible():
                missing.remove("x")  # e.g. the hidden x axis of a twinx()
            if missing:
                issues.append(Issue("info", "missing_axis_label",
                                    f"{where(ax)}: no {' or '.join(missing)} axis label."))

        # ---------------- Anscombe checks on scatter data
        if scatter_data:
            for coll in ax.collections:
                if isinstance(coll, PathCollection):
                    pts = np.asarray(coll.get_offsets(), dtype=float)
                    if pts.ndim == 2 and len(pts) >= 4:
                        rep = check_data(pts[:, 0], pts[:, 1])
                        prefix = "scatter" if where(ax) == "chart" else f"{where(ax)} scatter"
                        for i in rep.issues:
                            if i.severity != "info":
                                issues.append(Issue(i.severity, i.code, f"{prefix}: {i.message}"))

    # ---------------- dual axes (twinx / twiny)
    plot_axes = [a for a in axes if not _is_colorbar(a)]
    seen: set[int] = set()
    for i, a in enumerate(plot_axes):
        for b in plot_axes[i + 1:]:
            if id(b) in seen:
                continue
            same_box = np.allclose(a.get_position().bounds, b.get_position().bounds)
            shares = (a.get_shared_x_axes().joined(a, b) or a.get_shared_y_axes().joined(a, b))
            if same_box and shares:
                seen.add(id(b))
                issues.append(Issue("warning", "dual_axis",
                                    f"{where(a)}: two value axes share one plot; readers compare "
                                    "heights across unrelated scales. Use two panels or index both series."))

    metrics["lie_factor"] = (max(lie_values, key=lambda v: abs(np.log(v)) if 0 < v < np.inf
                                 else float("inf")) if lie_values else None)
    if data_ink:
        ratio = data_ink_ratio(figure, dpi=dpi)
        metrics["data_ink_ratio"] = ratio
        tips = _ink_suggestions(figure)
        if np.isfinite(ratio):
            msg = f"{ratio:.0%} of the ink shows data"
            if tips and ratio < 0.9:
                msg += "; to raise it: " + ", ".join(tips)
            sev = "warning" if ratio < 0.2 else "info"
            issues.append(Issue(sev, "data_ink_ratio", msg + "."))
    return Report("ChartReport", metrics, issues)
