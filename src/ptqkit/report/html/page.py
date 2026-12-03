"""The whole page: the stylesheet, the navigation, the verdict and every section."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from importlib import resources
from typing import Any

from ptqkit import __version__
from ptqkit.report.data import failures
from ptqkit.report.html import sections
from ptqkit.report.html.elements import el, text

# One colour per report group, in the order the groups appear. They stay apart in light and in dark mode.
_PALETTE = (
    "#6366f1", "#06b6d4", "#f59e0b", "#10b981", "#ec4899", "#8b5cf6",
    "#84cc16", "#ef4444", "#14b8a6", "#a855f7", "#eab308", "#3b82f6",
)  # fmt: skip

_STYLESHEET = "report.css"


@functools.cache
def _css() -> str:
    """The page's stylesheet, shipped next to this module and inlined into every page."""
    return resources.files(__package__).joinpath(_STYLESHEET).read_text(encoding="utf-8")


def render(report: Mapping[str, Any]) -> str:
    """The report as a complete HTML document, from the data `ptqkit.report.build()` returns."""
    colours = {
        group["role"]: _PALETTE[i % len(_PALETTE)] for i, group in enumerate(report["by_role"])
    }
    summary = (
        sections.summary_section(report)
        + sections.treatment_tiles(report)
        + sections.run_table(report)
    )
    content = {
        "summary": summary,
        "bytes": sections.bytes_section(report, colours),
        "groups": sections.groups_section(report, colours),
        "verify": sections.verification_section(report),
        "checks": sections.checks_section(report),
        "scales": sections.scales_section(report),
        "tensors": sections.tensors_section(report),
    }
    present = [anchor for anchor, body in content.items() if body]
    title = text(f"PTQ report: {report['model']}, recipe {report['recipe']}")
    footer = (
        "Counts, shapes, dtypes and sizes come from the safetensors headers of both checkpoints, so they are "
        "exact. The same data is in report.json and REPORT.md."
    )
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="generator" content="ptqkit {text(__version__)}">\n'
        f"<title>{title}</title>\n<style>{_css()}</style>\n</head>\n<body>\n"
        f"{sections.nav_bar(report, present)}\n<main>\n{sections.hero_banner(report, failures(report))}\n"
        + "\n".join(content.values())
        + f"\n{el('footer', footer)}\n</main>\n</body>\n</html>\n"
    )
