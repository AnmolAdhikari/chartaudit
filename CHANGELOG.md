# Changelog

## 0.1.0

First release.

- `check(fig)` audits a matplotlib figure or Axes: lie factor, data-ink ratio, dual axes,
  3D projections, pies with many slices, rainbow colormaps, missing axis labels, and
  Anscombe checks on scatter data.
- `lie_factor(ax)`: Tufte's lie factor for bar charts (vertical, horizontal, negative bars;
  truncated and clipped axes).
- `data_ink_ratio(fig)`: Tufte's data-ink ratio, measured by rendering the figure.
- `check_data(x, y)`: flags curved relationships, influential outliers and high-leverage
  points hiding behind a correlation or regression line.
- `load_anscombe()`: Anscombe's quartet for teaching.
