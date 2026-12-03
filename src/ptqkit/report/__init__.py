"""The before/after report of a quantized checkpoint.

data       build(): the report as data (report.json)
markdown   markdown(): the data as Markdown (REPORT.md)
html       render_html(): the data as one self-contained page (REPORT.html)
"""

from ptqkit.report.data import Report, build, failures, kind, size
from ptqkit.report.html import render as render_html
from ptqkit.report.markdown import markdown, table

__all__ = ["Report", "build", "failures", "kind", "markdown", "render_html", "size", "table"]
