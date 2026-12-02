"""Report objects shared by chart and data checks."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]

_ORDER = {"error": 0, "warning": 1, "info": 2}
_LABEL = {"error": "[ERROR]", "warning": "[WARN ]", "info": "[INFO ]"}


@dataclass(frozen=True)
class Issue:
    """One finding.

    ``severity`` is ``"error"`` (the chart or statistic misleads),
    ``"warning"`` (likely to mislead) or ``"info"`` (worth knowing).
    ``code`` is a stable identifier such as ``"lie_factor"``.
    """

    severity: Severity
    code: str
    message: str

    def __str__(self) -> str:
        return f"{_LABEL[self.severity]} {self.code}: {self.message}"


@dataclass(frozen=True)
class Report:
    """Result of :func:`chartaudit.check` or :func:`chartaudit.check_data`."""

    kind: str
    metrics: dict[str, Any] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when there are no error-level issues."""
        return not self.errors

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    def has_issue(self, code: str) -> bool:
        return any(i.code == code for i in self.issues)

    def raise_for_issues(self, strict: bool = False) -> Report:
        """Raise :class:`ChartAuditError` on errors (and warnings if ``strict``)."""
        from .exceptions import ChartAuditError

        failing = self.errors + (self.warnings if strict else [])
        if failing:
            raise ChartAuditError(self, failing)
        return self

    # ------------------------------------------------------------ rendering
    def _metric_lines(self) -> list[tuple[str, str]]:
        out = []
        for k, v in self.metrics.items():
            if isinstance(v, float):
                v = f"{v:.3f}"
            elif v is None:
                v = "n/a"
            out.append((k, str(v)))
        return out

    def summary(self) -> str:
        lines = [f"{self.kind}", "-" * 60]
        rows = self._metric_lines()
        if rows:
            w = max(len(k) for k, _ in rows)
            lines += [f"{k:<{w}}  {v}" for k, v in rows]
            lines.append("")
        if self.issues:
            lines.append("Issues")
            lines += [f"  {i}" for i in sorted(self.issues, key=lambda i: _ORDER[i.severity])]
        else:
            lines.append("No issues found.")
        return "\n".join(lines)

    __str__ = summary

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        esc = html.escape
        colors = {"error": "#c0392b", "warning": "#b9770e", "info": "#5d6d7e"}
        rows = "".join(
            f"<tr><th style='text-align:left'>{esc(k)}</th><td>{esc(v)}</td></tr>"
            for k, v in self._metric_lines()
        )
        issues = "".join(
            f"<li><b style='color:{colors[i.severity]}'>{i.severity.upper()}</b> "
            f"<code>{esc(i.code)}</code> {esc(i.message)}</li>"
            for i in sorted(self.issues, key=lambda i: _ORDER[i.severity])
        ) or "<li>No issues found.</li>"
        return (
            f"<div class='chartaudit-report'><p><b>{esc(self.kind)}</b></p>"
            f"<table>{rows}</table><ul>{issues}</ul></div>"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "metrics": dict(self.metrics),
            "issues": [
                {"severity": i.severity, "code": i.code, "message": i.message}
                for i in self.issues
            ],
            "ok": self.ok,
        }
