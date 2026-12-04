"""The sections of the page, in the order they appear. Each takes the report data and returns HTML."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ptqkit.config.schemes import SCHEMES
from ptqkit.report.data import size
from ptqkit.report.html import charts, elements
from ptqkit.report.html.elements import el, number, tag, text

_CHECK_LABELS = {
    "quant_algo": "Quantization algorithm the export declares",
    "nvfp4_modules": "NVFP4 modules found",
    "fp8_modules": "FP8 modules found",
    "fp8_block_modules": "Block-FP8 modules the recipe asks for",
    "kv_scale_tensors": "KV-cache scale tensors (must be 0)",
}

SECTIONS = (
    ("summary", "Summary"),
    ("bytes", "Bytes"),
    ("groups", "Groups"),
    ("verify", "Verification"),
    ("checks", "Checks"),
    ("scales", "Scales"),
    ("tensors", "Tensors"),
)

_LABEL_MIN_SHARE = 0.12  # a segment of the size bars this wide gets its group's name written in it


def nav_bar(report: Mapping[str, Any], present: Sequence[str]) -> str:
    """The sticky bar with a link to each section that is present."""
    links = "".join(
        el("a", text(title), href=f"#{anchor}") for anchor, title in SECTIONS if anchor in present
    )
    title = el("strong", text(f"{report['model']} · {report['recipe']}"))
    return el("nav", el("div", title, links))


def hero_banner(report: Mapping[str, Any], problems: Sequence[str]) -> str:
    """The banner: model, recipe and the verdict. A failed report lists its problems under it."""
    verified = report.get("verify") is not None
    if problems:
        verdict = el("b", "&#10007; FAIL") + el(
            "span", text(f"{len(problems)} problems, listed below")
        )
    elif verified:
        verdict = el("b", "&#10003; PASS") + el(
            "span", "bit-wise verification and structure checks"
        )
    else:
        verdict = el("b", "NOT VERIFIED") + el("span", "built without the weight comparison")
    failed = bool(problems) or not verified
    recipe = el("span", text(f"recipe {report['recipe']}"), class_="recipe")
    title = el(
        "div",
        el("div", "PTQ report", class_="eyebrow"),
        el("h1", text(report["model"]), recipe),
        el("p", text(report["recipe_title"])),
    )
    hero = el(
        "div",
        title,
        el("div", verdict, class_="verdict failed" if failed else "verdict"),
        class_="hero failed" if failed else "hero",
    )
    listed = "".join(el("li", text(problem)) for problem in problems)
    return hero + (el("ul", listed, class_="problems") if problems else "")


def _kpi(label: str, value: str, note: str, extra: str = "") -> str:
    body = el(
        "div",
        el("div", text(label), class_="label"),
        el("div", value, class_="value"),
        el("div", note, class_="note"),
    )
    return el("div", body, extra, class_="card kpi")


def _formats(report: Mapping[str, Any]) -> str:
    """The format change of the whole checkpoint: the dtypes that were quantized, and the schemes used."""
    quantized = [group for group in report["by_role"] if elements.is_quantized(group["treatment"])]
    if not quantized:
        return tag(elements.UNCHANGED, "same")
    before = sorted({dtype for group in quantized for dtype in group["dtypes_before"]})
    schemes = dict.fromkeys(part for group in quantized for part in group["treatment"].split(" + "))
    return el("span", elements.format_change(before, (), " + ".join(schemes)), class_="formats")


def summary_section(report: Mapping[str, Any]) -> str:
    """The summary cards: size, format, quantized, parameters, tensors, bias tensors."""
    totals = report["totals"]
    before, after, params = totals["bytes_before"], totals["bytes_after"], totals["params"]
    quantized = [(scheme, n) for scheme, n in totals["quantized"].items() if n]
    parts = " &middot; ".join(
        f"{number(n)} {SCHEMES[scheme].unit} {SCHEMES[scheme].label}" for scheme, n in quantized
    )
    bias = "all unchanged"
    if totals["bias_changed"]:
        bias = f"{totals['bias_changed']} CHANGED"
    kpis = [
        _kpi(
            "Size",
            f"{size(after)} <small>from {size(before)}</small>",
            f"{after / before:.1%} of the size before",
            charts.ring(after / before),
        ),
        _kpi(
            "Format",
            _formats(report),
            f"{8 * after / params:.2f} bits per parameter on average, {8 * before / params:.2f} before",
        ),
        _kpi(
            "Quantized",
            number(sum(n for _, n in quantized)) if quantized else "nothing",
            parts or "no group of the recipe matched",
        ),
        _kpi("Parameters", number(params), "the same before and after"),
        _kpi(
            "Tensors",
            f"{number(totals['tensors_after'])} <small>from {number(totals['tensors_before'])}</small>",
            "quantization adds scale tensors",
        ),
        _kpi("Bias tensors", number(totals["bias_tensors"]), bias),
    ]
    return el("div", *kpis, class_="grid kpis", id="summary")


def treatment_tiles(report: Mapping[str, Any]) -> str:
    """One tile per treatment: what the recipe did to how much of the model."""
    merged: dict[str, dict[str, int]] = {}
    dtypes: dict[str, tuple[set[str], set[str]]] = {}
    for group in report["by_role"]:
        treatment = group["treatment"]
        tile = merged.setdefault(
            treatment, dict.fromkeys(("groups", "params", "before", "after"), 0)
        )
        tile["groups"] += 1
        tile["params"] += group["params"]
        tile["before"] += group["bytes_before"]
        tile["after"] += group["bytes_after"]
        before, after = dtypes.setdefault(treatment, (set(), set()))
        before.update(group["dtypes_before"])
        after.update(group["dtypes_after"])
    whole = report["totals"]["params"]
    tiles = []
    for treatment, tile in merged.items():
        same = treatment == elements.UNCHANGED
        sizes = size(tile["before"])
        if not same:
            sizes += f" &rarr; {size(tile['after'])}"
        groups = "1 group" if tile["groups"] == 1 else f"{tile['groups']} groups"
        note = f"{groups} &middot; {tile['params'] / whole:.1%} of the parameters"
        if same:
            note += " &middot; byte-identical to the source"
        had, has = (sorted(names) for names in dtypes[treatment])
        tiles.append(
            el(
                "div",
                el(
                    "div",
                    el("span", elements.format_change(had, has, treatment)),
                    class_="cardhead",
                ),
                el("div", sizes, class_="value"),
                el("div", note, class_="note"),
                class_="card tile same" if same else "card tile",
            )
        )
    return el("div", *tiles, class_="grid tiles")


def run_table(report: Mapping[str, Any]) -> str:
    """Source, output and what is known about the run."""
    rows = [
        ("Source (before)", el("code", text(report["source"]))),
        ("Output (after)", el("code", text(report["output"]))),
        *((key, text(value)) for key, value in report["info"].items()),
    ]
    body = "".join(
        el("tr", el("th", text(key), scope="row"), el("td", value)) for key, value in rows
    )
    return el(
        "div",
        el("table", el("tbody", body), class_="meta"),
        class_="panel",
        style="margin-top:14px",
    )


def bytes_section(report: Mapping[str, Any], colours: Mapping[str, str]) -> str:
    """Two bars on one scale: where the bytes were, and where they are."""
    groups, totals = report["by_role"], report["totals"]
    whole = totals["bytes_before"]

    def bar(key: str) -> str:
        spans = []
        for group in groups:
            share = group[key] / whole
            label = text(group["role"]) if share >= _LABEL_MIN_SHARE else ""
            spans.append(
                el(
                    "span",
                    label,
                    class_="" if label else "thin",
                    style=f"width:{share:.4%};background:{colours[group['role']]}",
                    title=f"{group['role']}: {size(group[key])}",
                )
            )
        return el("div", *spans, class_="stack")

    def row(name: str, key: str, total: int) -> str:
        return el(
            "div",
            el("strong", name),
            bar(key),
            el("span", size(total), class_="num"),
            class_="stack-row",
        )

    legend = "".join(
        el(
            "div",
            el(
                "span",
                el("span", class_="swatch", style=f"background:{colours[group['role']]}"),
                text(group["role"]),
            ),
            el(
                "span",
                f"{size(group['bytes_before'])} &rarr; {size(group['bytes_after'])}",
                class_="num",
            ),
        )
        for group in groups
    )
    panel = el(
        "div",
        row("Before", "bytes_before", whole),
        row("After", "bytes_after", totals["bytes_after"]),
        el("div", legend, class_="legend"),
        class_="panel pad",
    )
    lead = "Both bars are on the scale of the source, so the empty part of the lower bar is what was saved."
    return elements.section("bytes", "Where the bytes are", lead, panel)


def groups_section(report: Mapping[str, Any], colours: Mapping[str, str]) -> str:
    """By group: a bar per group with its format change, and the table of exact numbers."""
    groups = report["by_role"]
    bits_before = {
        group["role"]: 8 * group["bytes_before"] / group["params"] if group["params"] else 0.0
        for group in groups
    }
    scale = max([*bits_before.values(), *(group["bits_per_param"] for group in groups), 1.0])
    chart = []
    for group in groups:
        before, after = bits_before[group["role"]], group["bits_per_param"]
        pair = el(
            "div",
            el("span", class_="before", style=f"width:{before / scale:.2%}"),
            el("span", style=f"width:{after / scale:.2%};background:{colours[group['role']]}"),
            class_="pair",
            title=f"{before:.2f} bits before, {after:.2f} after",
        )
        change = elements.format_change(
            group["dtypes_before"], group["dtypes_after"], group["treatment"]
        )
        chart += [
            el("div", text(group["role"])),
            pair,
            el("div", change),
        ]
    key = el(
        "div",
        el("span", "Bar length: storage per parameter."),
        el("span", el("span", class_="swatch", style="background:var(--track)"), "before"),
        el(
            "span",
            el("span", class_="swatch", style="background:var(--accent)"),
            "after (the group's colour)",
        ),
        class_="key",
    )
    bits = el("div", el("div", *chart, class_="bits"), key, class_="panel pad")

    rows = []
    for group in groups:
        ratio = group["bytes_after"] / group["bytes_before"] if group["bytes_before"] else 0.0
        swatch = el("span", class_="swatch", style=f"background:{colours[group['role']]}")
        if group["treatment"] == elements.UNCHANGED:
            stored = elements.UNCHANGED
        elif elements.is_quantized(group["treatment"]):
            stored = f"stored as {'/'.join(group['dtypes_after'])}"
        else:
            stored = group["treatment"]
        change = elements.format_change(
            group["dtypes_before"], group["dtypes_after"], group["treatment"]
        )
        rows.append(
            [
                swatch + el("strong", text(group["role"])),
                change + el("div", text(stored), class_="note"),
                f"{number(group['tensors_before'])} &rarr; {number(group['tensors_after'])}",
                number(group["params"]),
                size(group["bytes_before"]),
                size(group["bytes_after"]),
                el("div", f"{ratio:.1%}", charts.bar(ratio), class_="ratio"),
                f"{group['bits_per_param']:.2f}",
            ]
        )
    headers = [
        ("Group", False), ("Format", False), ("Tensors", True), ("Parameters", True),
        ("Size before", True), ("Size after", True), ("After / before", True), ("Bits / param", True),
    ]  # fmt: skip
    used = sorted({row["scheme"] for row in report["kinds"] if row["scheme"]})
    notes = "".join(
        el(
            "li",
            el("strong", SCHEMES[scheme].label),
            text(f": {SCHEMES[scheme].summary}."),
        )
        for scheme in used
    )
    notes += el("li", "Sizes after include the scale tensors of the group.")
    lead = (
        "What each part of the model was and what it is now. A quantized group shows its scheme; an unchanged "
        "group shows the same dtype on both sides. The table has the exact numbers."
    )
    return elements.section(
        "groups",
        "By group",
        lead,
        bits,
        el("div", elements.table(headers, rows), style="margin-top:14px"),
        el("ul", notes, class_="plain"),
    )


def _metric(label: str, value: str, bar: str, note: str = "") -> str:
    row = el("div", el("span", text(label)), el("b", value), class_="row")
    return el("div", row, bar, el("div", note, class_="note") if note else "", class_="metric")


def verification_section(report: Mapping[str, Any]) -> str:
    """One card for the unchanged tensors and one per scheme, with what was re-derived."""
    result = report.get("verify")
    if not result:
        return ""
    unchanged = result["unchanged"]
    different = unchanged.get("different_count", len(unchanged["different"]))
    reshaped = unchanged.get("missing_or_reshaped_count", len(unchanged["missing_or_reshaped"]))
    same = not (different or reshaped)
    extent = "every byte" if unchanged["in_full"] else "head and tail of large ones"
    verdict = tag("bit-identical", "ok") if same else tag("differs", "bad")
    outcome = "all equal to the source"
    if not same:
        outcome = f"{different} differ, {reshaped} missing or changed in dtype or shape"
    cards = [
        el(
            "div",
            el("div", el("h3", "Unchanged tensors"), verdict, class_="cardhead"),
            el(
                "div",
                f"{number(unchanged['compared'])} <small>of {number(unchanged['tensors'])} compared</small>",
                class_="value",
            ),
            el("div", f"{size(unchanged['bytes_compared'])} compared: {extent}", class_="note"),
            _metric(
                "Bytes equal to the source",
                text(outcome),
                charts.bar(1.0 if same else 0.0, failed=not same),
            ),
            class_="card",
        )
    ]
    for name, scheme in SCHEMES.items():
        if name not in result:
            continue
        measured = result[name]
        matches = [
            (what, measured[f"{what}_match_min"])
            for what in ("scale", "code", "byte")
            if f"{what}_match_min" in measured
        ]
        error = measured["rel_error_max"]
        reproduced = all(value >= scheme.min_match for _, value in matches)
        passed = reproduced and error <= scheme.max_relative_error
        sample = f"{result['rows']} rows each"
        if scheme.unit == "tensors":
            sample = "one expert, 256 inputs each"
        metrics = [
            _metric(
                f"{what.capitalize()}s re-derived from the source",
                f"{value:.4%}",
                charts.bar(value, failed=value < scheme.min_match),
                f"lowest of the compared; needs {scheme.min_match:.2%}",
            )
            for what, value in matches
        ]
        metrics.append(
            _metric(
                "Dequantized vs source, relative error",
                f"{measured['rel_error_median']:.4f} median",
                charts.bar(
                    error / scheme.max_relative_error / 2,
                    failed=error > scheme.max_relative_error,
                    mark=0.5,
                ),
                f"{error:.4f} at most; the tick is the format's bound, {scheme.max_relative_error}",
            )
        )
        cards.append(
            el(
                "div",
                el(
                    "div",
                    el("h3", text(f"{scheme.label} {scheme.unit}")),
                    tag("reproduced", "ok") if passed else tag("not reproduced", "bad"),
                    class_="cardhead",
                ),
                el(
                    "div",
                    f"{number(measured['compared'])} <small>of {number(measured['modules'])} compared</small>",
                    class_="value",
                ),
                el("div", text(sample), class_="note"),
                *metrics,
                class_="card",
            )
        )
    fails = "".join(el("li", text(fail)) for fail in result["fails"])
    lead = (
        "Quantized weights are computed again from the source weights and compared with what the checkpoint "
        "stores. A checkpoint made from other weights, even a fine-tune of the same model, does not reproduce."
    )
    return elements.section(
        "verify",
        "Bit-wise verification against the source",
        lead,
        el("div", *cards, class_="grid tiles"),
        el("ul", fails, class_="fails") if fails else "",
    )


def checks_section(report: Mapping[str, Any]) -> str:
    """The structure checks: verdict, facts, and what failed."""
    result = report.get("checks")
    if result is None:
        return ""
    fails = result.get("fails") or []
    rows = []
    for key, value in result.items():
        if key == "fails":
            continue
        if key == "input_scale" and isinstance(value, Mapping):
            median = "-" if value.get("p50") is None else f"{value['p50']:.6g}"
            rows.append(
                [
                    "Activation scales (input_scale)",
                    (
                        f"{number(value['n'])} present &middot; {number(value['ones'])} equal to "
                        f"1.0 &middot; median {median}"
                    ),
                ]
            )
        else:
            shown = (
                number(value)
                if isinstance(value, int) and not isinstance(value, bool)
                else str(value)
            )
            rows.append([text(_CHECK_LABELS.get(key, key)), text(shown)])
    verdict = tag("PASS", "ok") if not fails else tag("FAIL", "bad")
    listed = "".join(el("li", text(fail)) for fail in fails)
    lead = "Did the recipe quantize exactly what it names, and is what the server reads in place?"
    return elements.section(
        "checks",
        f"Structure checks {verdict}",
        lead,
        elements.table([("Check", False), ("Value", False)], rows) if rows else "",
        el("ul", listed, class_="fails") if listed else "",
    )


def scales_section(report: Mapping[str, Any]) -> str:
    """The scale tensors the quantization added, with the range of their values."""
    scales = report["scales"]
    if not scales:
        return ""
    magnitudes = [
        [charts.magnitude(scale[key]) for key in ("min", "median", "max")] for scale in scales
    ]
    # Scales that mean the same thing share an axis, so their rows can be compared with each other.
    axes: dict[str, tuple[int, int]] = {}
    for scale, row in zip(scales, magnitudes, strict=True):
        known = [value for value in row if value is not None]
        if known:
            low, high = axes.get(scale["note"], (math.floor(min(known)), math.ceil(max(known))))
            axes[scale["note"]] = (
                min(low, math.floor(min(known))),
                max(high, math.ceil(max(known))),
            )
    rows = []
    for scale, row in zip(scales, magnitudes, strict=True):
        if scale["read"] == scale["of"] and scale["whole"]:
            read = "all"
        else:
            read = f"{scale['read']} of {number(scale['of'])} tensors"
            if not scale["whole"]:
                read += ", first 64K values each"
        ones = (
            "" if scale["ones"] is None else f"{number(scale['ones'])} of {number(scale['values'])}"
        )
        rows.append(
            [
                el("code", text(scale["tensor"])) + el("div", text(scale["note"]), class_="note"),
                text(scale["role"]),
                number(scale["of"]),
                f"{elements.dtype_chips([scale['dtype']])} {el('code', text(scale['shape']))}",
                text(scale["min"]),
                text(scale["median"]),
                text(scale["max"]),
                charts.range_plot(row, axes[scale["note"]]) if scale["note"] in axes else "",
                ones,
                text(read),
            ]
        )
    headers = [
        ("Scale tensor", False), ("Group", False), ("Count", True), ("dtype, shape", False), ("Min", True),
        ("Median", True), ("Max", True), ("Range", False), ("Equal to 1.0", True), ("Values read", False),
    ]  # fmt: skip
    lead = (
        "The Range column draws minimum to maximum as a line and the median as a dot, on a logarithmic axis "
        "with a tick per power of ten. Scales with the same meaning share an axis. An activation scale equal "
        "to 1.0 was not calibrated: a calibrated recipe must have none, an uncalibrated one only those."
    )
    return elements.section(
        "scales", "Scales the quantization added", lead, elements.table(headers, rows)
    )


def _side(side: Mapping[str, Any]) -> str:
    if not side["count"]:
        return el("span", "not present", class_="muted")
    return f"{elements.dtype_chips(side['dtypes'])} {el('code', text(elements.shape_list(side['shapes'])))}"


def tensors_section(report: Mapping[str, Any]) -> str:
    """Every tensor kind, before and after, one collapsible block per group."""
    headers = [
        ("Tensor", False),
        ("Count", True),
        ("Before", False),
        ("After", False),
        ("What happened", False),
    ]
    by_role: dict[str, list[Mapping[str, Any]]] = {group["role"]: [] for group in report["by_role"]}
    for row in report["kinds"]:
        by_role.setdefault(row["role"], []).append(row)

    def touched_first(role: str) -> bool:
        return not any(row["scheme"] or row["is_scale"] for row in by_role[role])

    blocks = []
    for role in sorted((role for role in by_role if by_role[role]), key=touched_first):
        members = by_role[role]
        rows = [
            [
                el("code", text(row["tensor"])),
                number(max(row["before"]["count"], row["after"]["count"])),
                _side(row["before"]),
                _side(row["after"]),
                elements.what_happened(row["what"]),
            ]
            for row in members
        ]
        touched = any(row["scheme"] or row["is_scale"] for row in members)
        unexpected = any(
            not row["what"].startswith(("quantized", "added", elements.UNCHANGED))
            for row in members
        )
        if unexpected:
            state = tag("needs a look", "bad")
        else:
            state = tag("quantized", "quant") if touched else tag(elements.UNCHANGED, "same")
        summary = el(
            "summary",
            el("h3", text(role)),
            el("span", f"{len(members)} kinds", class_="muted"),
            state,
        )
        attributes = {"class_": "card"}
        if touched or unexpected:
            attributes["open"] = "open"
        blocks.append(
            el("details", summary, elements.table(headers, rows, "panel flat"), **attributes)
        )
    lead = (
        "Tensors that differ only by an index share a row: N is a layer index, E an expert index. "
        "Groups the recipe touched are open; the others open with a click."
    )
    return elements.section("tensors", "Every tensor kind, before and after", lead, *blocks)
