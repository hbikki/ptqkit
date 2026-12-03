"""The report as Markdown (REPORT.md), from the data `ptqkit.report.build()` returns."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ptqkit.config.schemes import SCHEMES
from ptqkit.report.data import size

_SHAPES_SHOWN = 2


def _shapes(shapes: Iterable[Sequence[int]]) -> str:
    ordered = sorted(shapes, key=lambda shape: (len(shape), shape))
    shown = ", ".join(str(list(shape)) for shape in ordered[:_SHAPES_SHOWN])
    more = len(ordered) - _SHAPES_SHOWN
    return shown + (f", +{more} more" if more > 0 else "")


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]], right: Sequence[int] = ()) -> str:
    """A Markdown table padded so it also reads as plain text. `right`: the columns aligned right."""
    cells = [[str(cell) for cell in row] for row in [headers, *rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(headers))]

    def line(row: Sequence[str]) -> str:
        padded = [
            cell.rjust(widths[column]) if column in right else cell.ljust(widths[column])
            for column, cell in enumerate(row)
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [
        "-" * (widths[column] - 1) + ":" if column in right else "-" * widths[column]
        for column in range(len(headers))
    ]
    return "\n".join([line(cells[0]), "| " + " | ".join(rule) + " |", *map(line, cells[1:])])


def _result(fails: Sequence[str]) -> str:
    if not fails:
        return "**Result: PASS**\n"
    return "**Result: FAIL**\n\n" + "\n".join(f"- {fail}" for fail in fails) + "\n"


def _header_section(report: Mapping[str, Any]) -> list[str]:
    rows = [
        ["Source (before)", f"`{report['source']}`"],
        ["Output (after)", f"`{report['output']}`"],
        *([key, str(value)] for key, value in report["info"].items()),
    ]
    return [
        f"# PTQ report: {report['model']}, recipe `{report['recipe']}`\n",
        report["recipe_title"] + "\n",
        table(["", ""], rows) + "\n",
    ]


def _summary_section(totals: Mapping[str, Any]) -> list[str]:
    bytes_before, bytes_after = totals["bytes_before"], totals["bytes_after"]
    params = totals["params"]
    quantized = ", ".join(
        f"{count:,} {SCHEMES[scheme].unit} {SCHEMES[scheme].label}"
        for scheme, count in totals["quantized"].items()
        if count
    )
    bias = "all unchanged"
    if totals["bias_changed"]:
        bias = f"{totals['bias_changed']} CHANGED"
    rows = [
        ["Tensors", f"{totals['tensors_before']:,}", f"{totals['tensors_after']:,}"],
        ["Parameters", f"{params:,}", "same"],
        [
            "Size",
            size(bytes_before),
            f"{size(bytes_after)} ({bytes_after / bytes_before:.1%} of before)",
        ],
        [
            "Bits per parameter",
            f"{8 * bytes_before / params:.2f}",
            f"{8 * bytes_after / params:.2f}",
        ],
        ["Quantized", "", quantized or "nothing"],
        ["Bias tensors", f"{totals['bias_tensors']:,}", bias],
    ]
    return ["## Summary\n", table(["", "Before", "After"], rows, right=(1, 2)) + "\n"]


def _groups_section(report: Mapping[str, Any]) -> list[str]:
    headers = [
        "Group", "Tensors before", "after", "Parameters", "dtype before", "after", "Size before",
        "after", "Bits/param", "Treatment",
    ]  # fmt: skip
    rows = [
        [
            group["role"],
            f"{group['tensors_before']:,}",
            f"{group['tensors_after']:,}",
            f"{group['params']:,}",
            "/".join(group["dtypes_before"]) or "-",
            "/".join(group["dtypes_after"]) or "-",
            size(group["bytes_before"]),
            size(group["bytes_after"]),
            f"{group['bits_per_param']:.2f}",
            group["treatment"],
        ]
        for group in report["by_role"]
    ]
    lines = ["## By group\n", table(headers, rows, right=(1, 2, 3, 6, 7, 8)) + "\n"]
    used = sorted({row["scheme"] for row in report["kinds"] if row["scheme"]})
    lines += [f"- **{SCHEMES[scheme].label}** = {SCHEMES[scheme].summary}." for scheme in used]
    lines.append(
        "- Sizes after include the scale tensors of the group. N = layer index, E = expert index.\n"
    )
    return lines


def _kinds_section(report: Mapping[str, Any]) -> list[str]:
    def layout(side: Mapping[str, Any]) -> str:
        if not side["count"]:
            return "-"
        return f"{'/'.join(side['dtypes'])} {_shapes(side['shapes'])}"

    lines = ["## Every tensor kind, before and after\n"]
    for role in dict.fromkeys(row["role"] for row in report["kinds"]):
        rows = [
            [
                f"`{row['tensor']}`",
                f"{max(row['before']['count'], row['after']['count']):,}",
                layout(row["before"]),
                layout(row["after"]),
                row["what"],
            ]
            for row in report["kinds"]
            if row["role"] == role
        ]
        lines.append(f"### {role}\n")
        headers = ["Tensor", "Count", "Before", "After", "What happened"]
        lines.append(table(headers, rows, right=(1,)) + "\n")
    return lines


def _scales_section(scales: Sequence[Mapping[str, Any]]) -> list[str]:
    if not scales:
        return []
    rows = []
    for scale in scales:
        if scale["read"] == scale["of"] and scale["whole"]:
            read = "all"
        else:
            read = f"{scale['read']} of {scale['of']:,} tensors"
            if not scale["whole"]:
                read += ", first 64K values each"
        ones = "" if scale["ones"] is None else f"{scale['ones']:,} of {scale['values']:,}"
        rows.append(
            [
                scale["role"],
                f"`{scale['tensor']}`",
                f"{scale['of']:,}",
                f"{scale['dtype']} {scale['shape']}",
                scale["min"],
                scale["median"],
                scale["max"],
                ones,
                read,
                scale["note"],
            ]
        )
    headers = [
        "Group", "Scale tensor", "Count", "dtype, shape", "min", "median", "max", "equal to 1.0",
        "Values read", "Meaning",
    ]  # fmt: skip
    return ["## Scales\n", table(headers, rows, right=(2, 4, 5, 6, 7)) + "\n"]


def _verification_section(verification: Mapping[str, Any] | None) -> list[str]:
    if not verification:
        return []
    unchanged = verification["unchanged"]
    extent = "every byte" if unchanged["in_full"] else "head and tail of large ones"
    if unchanged["different_count"] or unchanged["missing_or_reshaped_count"]:
        outcome = (
            f"{unchanged['different_count']} differ, {unchanged['missing_or_reshaped_count']} "
            f"missing or changed in dtype or shape"
        )
    else:
        outcome = "bit-identical"
    rows = [
        [
            "Unchanged tensors",
            f"{unchanged['tensors']:,}",
            f"{unchanged['compared']:,} ({size(unchanged['bytes_compared'])}, {extent})",
            outcome,
        ]
    ]
    for name, scheme in SCHEMES.items():
        if name not in verification:
            continue
        result = verification[name]
        parts = [
            f"{what}s reproduced from the source: {result[what + '_match_min']:.4%} (minimum)"
            for what in ("scale", "code", "byte")
            if what + "_match_min" in result
        ]
        parts.append(
            f"dequantized vs source: {result['rel_error_median']:.4f} relative error (median)"
        )
        if scheme.unit == "tensors":
            compared = f"{result['compared']:,} (one expert, 256 inputs each)"
        else:
            compared = f"{result['compared']:,} ({verification['rows']} rows each)"
        rows.append(
            [f"{scheme.label} {scheme.unit}", f"{result['modules']:,}", compared, "; ".join(parts)]
        )
    return [
        "## Bit-wise verification against the source\n",
        table(["What", "Total", "Compared", "Result"], rows, right=(1,)) + "\n",
        _result(verification["fails"]),
    ]


def _checks_section(checks: Mapping[str, Any] | None) -> list[str]:
    if checks is None:
        return []
    lines = ["## Structure checks\n", _result(checks.get("fails") or [])]
    facts = [[key, str(value)] for key, value in checks.items() if key != "fails"]
    if facts:
        lines.append(table(["Check", "Value"], facts) + "\n")
    return lines


def markdown(report: Mapping[str, Any]) -> str:
    """The report as Markdown, from the data `build()` returns."""
    return "\n".join(
        [
            *_header_section(report),
            *_summary_section(report["totals"]),
            *_groups_section(report),
            *_kinds_section(report),
            *_scales_section(report["scales"]),
            *_verification_section(report.get("verify")),
            *_checks_section(report.get("checks")),
        ]
    )
