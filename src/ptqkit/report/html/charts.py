"""The drawings of the page: meters, the summary ring and the range of a scale. Inline CSS and SVG only."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ptqkit.report.html.elements import el

# The summary ring's radius is chosen so that its circumference is 100: a percentage is a dash length.
_RING_CIRCUMFERENCE = 100
_RANGE_WIDTH = 180  # of the scale range drawings, in SVG units
_RANGE_PAD = 7


def bar(share: float, *, failed: bool = False, mark: float | None = None) -> str:
    """A horizontal meter filled to `share` (0..1), with an optional tick at `mark`."""
    tick = el("i", style=f"left:{min(max(mark, 0), 1):.2%}") if mark is not None else ""
    fill = el("span", style=f"width:{min(max(share, 0), 1):.2%}")
    return el("div", fill, tick, class_="meter failed" if failed else "meter")


def ring(share: float) -> str:
    """A ring filled to `share`, labelled with the percentage."""
    dash = f"{min(max(share, 0), 1) * _RING_CIRCUMFERENCE:.1f} {_RING_CIRCUMFERENCE}"
    return (
        f'<svg class="ring" viewBox="0 0 36 36" role="img" aria-label="{share:.1%} of the size before">'
        '<circle class="track" cx="18" cy="18" r="15.9155"/>'
        f'<circle class="part" cx="18" cy="18" r="15.9155" stroke-dasharray="{dash}" '
        'transform="rotate(-90 18 18)"/>'
        f'<text x="18" y="21" text-anchor="middle">{share:.0%}</text></svg>'
    )


def magnitude(shown: str) -> float | None:
    """log10 of a scale value as the report shows it ('0.00123' or '2^-7'); None if it has none."""
    try:
        value = 2.0 ** int(shown[2:]) if shown.startswith("2^") else float(shown)
    except ValueError:
        return None
    return math.log10(value) if value > 0 else None


def range_plot(values: Sequence[float | None], axis: tuple[int, int]) -> str:
    """Minimum to maximum as a line with the median as a dot, on a logarithmic axis with a tick per decade."""
    if any(value is None for value in values):
        return ""
    low, middle, high = (float(value) for value in values if value is not None)
    span = (axis[1] - axis[0]) or 1

    def x(value: float) -> float:
        return _RANGE_PAD + (value - axis[0]) / span * (_RANGE_WIDTH - 2 * _RANGE_PAD)

    ticks = "".join(
        f'<line class="tick" x1="{x(decade):.1f}" y1="3" x2="{x(decade):.1f}" y2="15"/>'
        for decade in range(axis[0], axis[1] + 1)
    )
    drawing = (
        f'<svg class="range" viewBox="0 0 {_RANGE_WIDTH} 18" role="img" aria-label="range of the values">'
        f'<line class="axis" x1="{_RANGE_PAD}" y1="9" x2="{_RANGE_WIDTH - _RANGE_PAD}" y2="9"/>{ticks}'
        f'<line x1="{x(low):.1f}" y1="9" x2="{x(high):.1f}" y2="9"/>'
        f'<circle cx="{x(middle):.1f}" cy="9" r="4"/></svg>'
    )
    bounds = f"10<sup>{axis[0]}</sup> to 10<sup>{axis[1]}</sup>"
    return drawing + el("div", bounds, class_="note")
