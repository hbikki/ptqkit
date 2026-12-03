"""Names of the files ptqkit reads and writes in a checkpoint folder.

An output folder is complete when it has `PROVENANCE`: that file is written and uploaded last. A staged input is
complete when it has `STAGED_MARKER`.
"""

CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
SHARD_SUFFIX = ".safetensors"

PROVENANCE = "provenance.json"
REPORT_MARKDOWN = "REPORT.md"
REPORT_HTML = "REPORT.html"
REPORT_JSON = "report.json"
STAGED_MARKER = "_STAGED.json"

# Markers a staged or copied source carries about itself; they are not part of the checkpoint.
SOURCE_MARKERS = ("_STAGED.json", "_COPIED.json")
