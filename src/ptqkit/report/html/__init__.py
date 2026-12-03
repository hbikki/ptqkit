"""The report as one self-contained HTML page (REPORT.html).

    elements   escaped text, elements, tags, chips, tables
    charts     meters, the summary ring, scale ranges
    sections   the sections of the page
    page       render(): the whole document, with report.css inlined

The page has no scripts and loads nothing from the network, so it opens from disk and can be attached to a
ticket or a review as a single file.
"""

from ptqkit.report.html.page import render

__all__ = ["render"]
