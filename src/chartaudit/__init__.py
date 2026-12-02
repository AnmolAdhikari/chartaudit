"""chartaudit - catch misleading charts and misleading summary statistics.

* ``check(fig)``           audit a matplotlib figure (lie factor, data-ink ratio, ...)
* ``check_data(x, y)``     Anscombe checks: does r / the regression line tell the truth?
* ``lie_factor(ax)``       Tufte's lie factor for the bar series on an Axes
* ``data_ink_ratio(fig)``  Tufte's data-ink ratio of a rendered figure
* ``load_anscombe()``      Anscombe's quartet, for teaching and demos
"""

from __future__ import annotations

from ._chart import LieFactor, check, data_ink_ratio, lie_factor
from ._data import check_data, load_anscombe
from ._report import Issue, Report
from .exceptions import ChartAuditError

__all__ = [
    "ChartAuditError",
    "Issue",
    "LieFactor",
    "Report",
    "check",
    "check_data",
    "data_ink_ratio",
    "lie_factor",
    "load_anscombe",
]

__version__ = "0.1.0"
