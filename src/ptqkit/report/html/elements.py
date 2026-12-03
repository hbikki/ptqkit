"""Building blocks of the page: escaped text, elements, tags, chips and tables.

Every value that comes from a checkpoint goes through `text()`, or through `el()` as an attribute, so it is
escaped. Arguments called `children` or `content` are HTML already.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from typing import Any

from ptqkit.config.schemes import LABELS

_DTYPE_CLASS = {"BF16": "d-bf16", "F32": "d-f32", "U8": "d-u8", "F8_E4M3": "d-fp8"}

UNCHANGED = "unchanged"

_SHAPES_SHOWN = 2


def text(value: Any) -> str:
    """A value from a report as HTML text."""
    return html.escape(str(value), quote=True)


def el(name: str, *children: str, **attributes: str) -> str:
    """An element. `children` are HTML already; attribute values are escaped. `class_` is `class`."""
    rendered = "".join(
        f' {key.rstrip("_").replace("_", "-")}="{html.escape(value, quote=True)}"'
        for key, value in attributes.items()
    )
    return f"<{name}{rendered}>{''.join(children)}</{name}>"


def number(value: int) -> str:
    """An integer with thousands separators."""
    return f"{value:,}"


def tag(label: str, kind: str) -> str:
    """A rounded label. `kind` picks its colour: quant, added, same, ok or bad."""
    return el("span", text(label), class_=f"tag {kind}")


def dtype_chips(names: Iterable[str]) -> str:
    """One chip per dtype, or a dash for none."""
    chips = [
        el("span", text(name), class_=f"chip {_DTYPE_CLASS.get(name, 'd-other')}") for name in names
    ]
    return " ".join(chips) or el("span", "-", class_="muted")


def shape_list(shapes: Sequence[Sequence[int]]) -> str:
    """The first shapes of a kind of tensor, and how many more there are."""
    ordered = sorted(shapes, key=lambda shape: (len(shape), list(shape)))
    shown = ", ".join(str(list(shape)) for shape in ordered[:_SHAPES_SHOWN])
    more = len(ordered) - _SHAPES_SHOWN
    return shown + (f", +{more} more" if more > 0 else "")


def table(
    headers: Sequence[tuple[str, bool]], rows: Iterable[Sequence[str]], class_: str = "panel"
) -> str:
    """A table in a scrolling panel. headers: (title, right-aligned). Cells are HTML already."""

    def cell(name: str, column: int, content: str, **attributes: str) -> str:
        if headers[column][1]:
            attributes["class_"] = "num"
        return el(name, content, **attributes)

    head = "".join(cell("th", i, text(title), scope="col") for i, (title, _) in enumerate(headers))
    body = "".join(
        el("tr", *(cell("td", i, content) for i, content in enumerate(row))) for row in rows
    )
    return el("div", el("table", el("thead", el("tr", head)), el("tbody", body)), class_=class_)


def section(anchor: str, title: str, lead: str, *content: str) -> str:
    """A section of the page: its heading, an introduction and its content."""
    heading = el("h2", title, id=anchor)
    return heading + (el("p", lead, class_="lead") if lead else "") + "".join(content)


def what_happened(what: str) -> str:
    """The 'what happened' text of a tensor kind as a tag and, if there is one, its explanation."""
    if what.startswith("quantized"):
        return tag(what, "quant")
    if what.startswith("added"):
        head, _, meaning = what.partition(": ")
        return tag(head, "added") + (
            f" {el('span', text(meaning), class_='muted')}" if meaning else ""
        )
    if what.startswith(UNCHANGED):
        head, _, reason = what.partition(" (")
        note = f" {el('span', text('(' + reason), class_='muted')}" if reason else ""
        return tag(head, "same") + note
    return tag(what, "bad")


def is_quantized(treatment: str) -> bool:
    """Is a group's treatment one or more schemes, as opposed to 'unchanged'?"""
    return all(part in LABELS for part in treatment.split(" + "))


def treatment_tags(treatment: str) -> str:
    """A group's treatment as tags: one per scheme, or 'unchanged'."""
    if treatment == UNCHANGED:
        return tag(treatment, "same")
    if is_quantized(treatment):
        return " ".join(tag(part, "quant") for part in treatment.split(" + "))
    return tag(treatment, "bad")


def format_change(dtypes_before: Iterable[str], dtypes_after: Iterable[str], treatment: str) -> str:
    """'BF16 -> NVFP4': the dtype tensors had and the format they have now.

    A quantized group shows the scheme, not the dtype its packed codes are stored in. An unchanged group
    shows the same dtype on both sides.
    """
    after = treatment_tags(treatment) if is_quantized(treatment) else dtype_chips(dtypes_after)
    return f"{dtype_chips(dtypes_before)} &rarr; {after}"
