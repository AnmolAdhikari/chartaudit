"""Exceptions raised by chartaudit."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._report import Issue, Report


class ChartAuditError(AssertionError):
    """Raised by ``Report.raise_for_issues()``; handy inside tests and CI.

    The full report is available as ``.report``.
    """

    def __init__(self, report: Report, issues: list[Issue]):
        self.report = report
        self.issues = issues
        lines = [f"Chart audit failed with {len(issues)} issue(s):"]
        lines += [f"  {i}" for i in issues]
        super().__init__("\n".join(lines))
