"""Compare two sets of PTQ outputs of the same source, recipe by recipe.

Tensor names, dtypes, shapes and bytes are compared, and the JSON files that describe the checkpoint. Used to
check one environment (image, torch version, tool version) against another: weight quantization must agree byte
for byte.

usage: compare_outputs.py <out-a> <out-b> [folder ...]

A folder is the name of one recipe's output folder in both outputs, or `<name in a>:<name in b>` when the two
outputs name it differently. Default: the output folders of the four GLM recipes.
"""

import collections
import json
import os
import re
import sys

from ptqkit import checkpoint as st
from ptqkit.storage import Store

DEFAULT_FOLDERS = (
    "nvfp4-uncalibrated",
    "nvfp4-calibrated",
    "nvfp4-mixed",
    "nvfp4-derived",
)
DESCRIBING_FILES = (
    "config.json",
    "hf_quant_config.json",
    "generation_config.json",
    "tokenizer_config.json",
)
# Written by one tool or the other about its own run.
RUN_RECORDS = {"provenance.json", "REPORT.md", "REPORT.html", "report.json", "_derive_report.json"}


def read_json(path):
    with open(path) as file:
        return json.load(file)


def other_files(directory):
    """The files of an output that are neither weights nor records of the run."""
    return {
        name
        for name in os.listdir(directory)
        if name not in RUN_RECORDS and not name.endswith(".safetensors") and name != st.INDEX
    }


def compare_folder(a, b, folder):
    """Print one line about `folder` in both outputs. Returns True if they are identical."""
    name_a, _, name_b = folder.partition(":")
    dir_a, dir_b = os.path.join(a, name_a), os.path.join(b, name_b or name_a)
    absent = [path for path in (dir_a, dir_b) if not os.path.isdir(path)]
    if absent:
        print(f"{folder}: not produced: {', '.join(absent)} => NOT COMPARED")
        return False
    ckpt_a, ckpt_b = st.Checkpoint(Store(), dir_a), st.Checkpoint(Store(), dir_b)
    meta_a, meta_b = ckpt_a.all_meta(), ckpt_b.all_meta()
    only_in_one = sorted(set(meta_a) ^ set(meta_b))
    different = collections.Counter()
    input_scale_gap = 0.0
    for name in sorted(set(meta_a) & set(meta_b)):
        kind = re.sub(r"^.*\.", "", name)
        if meta_a[name] != meta_b[name]:
            different[kind + " (dtype/shape)"] += 1
        elif ckpt_a.raw(name) != ckpt_b.raw(name):
            different[kind] += 1
            if kind == "input_scale":
                x, y = ckpt_a.scalar(name), ckpt_b.scalar(name)
                input_scale_gap = max(input_scale_gap, abs(x - y) / max(abs(y), 1e-30))
    json_equal = {}
    for name in DESCRIBING_FILES:
        path_a, path_b = os.path.join(dir_a, name), os.path.join(dir_b, name)
        if os.path.isfile(path_a) or os.path.isfile(path_b):
            both = os.path.isfile(path_a) and os.path.isfile(path_b)
            json_equal[name] = both and read_json(path_a) == read_json(path_b)
    files_a, files_b = other_files(dir_a), other_files(dir_b)
    same = not only_in_one and not different and all(json_equal.values()) and files_a == files_b
    gap = ""
    if different.get("input_scale"):
        gap = f" (input_scale max relative difference {input_scale_gap:.2e})"
    extra = "" if files_a == files_b else f" {sorted(files_a ^ files_b)}"
    print(
        f"{folder}: {len(meta_a)} tensors | names only in one: {len(only_in_one)} | "
        f"tensors that differ: {dict(different) or 0}{gap} | JSON equal: {json_equal} | "
        f"other files equal: {files_a == files_b}{extra} => {'IDENTICAL' if same else 'DIFFERENT'}"
    )
    return same


def main(a, b, folders):
    results = [compare_folder(a, b, folder) for folder in folders]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:] or DEFAULT_FOLDERS))
