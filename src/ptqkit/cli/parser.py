"""The arguments of every `ptq` command."""

from __future__ import annotations

import argparse

from ptqkit import __version__, verification
from ptqkit.cli import commands

USAGE = """ptq: post-training quantization of large MoE language models.

  ptq list                       the models and recipes this build knows
  ptq doctor [--src URI ...]     this machine's hardware, and whether a run fits on it
  ptq run    --src URI --out URI --recipe NAME [--recipe NAME ...]
  ptq report --src URI --ckpt URI --recipe NAME     before/after report with bit-wise verification
  ptq smoke  --url URL --served-model NAME          sanity test of a served checkpoint
  ptq mcp                        the same operations as an MCP server on stdio, for agents

Every URI is a local path or s3://bucket/prefix; report and doctor also read hf://org/model.
--model takes a name from `ptq list` or the path of your own model config (docs/models.md).

Exit codes: 0 success; 1 the run was started and failed (an engine step, a check, the verification);
2 nothing was started (the request, the model config or this machine does not allow it).
Progress goes to stderr; a command's result (a list, a plan, a report) goes to stdout.
"""
DEVICES = ("auto", "cpu", "cuda")
DEFAULT_SMOKE_TIMEOUT_SECONDS = 600


def _add_list(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("list", help="models and recipes")
    parser.add_argument("--model", help="show (and so validate) a config file of your own")
    parser.set_defaults(handler=commands.list_models)


def _add_doctor(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("doctor", help="hardware, and whether a run fits")
    parser.add_argument("--src", help="source checkpoint: local directory, s3:// or hf://")
    parser.add_argument("--recipe", action="append", help="repeat for several (default: the first)")
    parser.add_argument("--work", default=".", help="the work directory the run would use")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--model", help="model name, or the path of a model config")
    parser.add_argument("--src-profile", help="AWS profile that reads --src")
    parser.set_defaults(handler=commands.doctor)


def _add_run(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("run", help="quantize a checkpoint")
    parser.add_argument(
        "--src", required=True, help="source checkpoint: local directory or s3:// prefix"
    )
    parser.add_argument(
        "--out", required=True, help="where the outputs go: <out>/<recipe folder>/ per recipe"
    )
    parser.add_argument(
        "--recipe", action="append", required=True, help="repeat to run several, in order"
    )
    parser.add_argument(
        "--model",
        help="model config: a name from `ptq list`, or the path of your own YAML file; "
        "found from the checkpoint's config.json when omitted",
    )
    parser.add_argument(
        "--work", help="local scratch directory (default: --out if local, else ./ptq-work)"
    )
    parser.add_argument(
        "--calib",
        help="calibration data directory (local or s3://); datasets not found there are "
        "fetched from the Hugging Face Hub by ModelOpt",
    )
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument(
        "--calib-samples",
        type=int,
        help="calibrated recipes: samples per dataset instead of the recipe's (512); "
        "recorded in provenance.json",
    )
    parser.add_argument("--calib-seq", type=int, help="calibration sequence length instead of 512")
    parser.add_argument(
        "--batch-size", type=int, help="calibrated recipes: batch size instead of the plan's"
    )
    parser.add_argument("--src-profile", help="AWS profile that reads --src")
    parser.add_argument("--out-profile", help="AWS profile that writes --out")
    parser.add_argument(
        "--calib-profile", help="AWS profile that reads --calib (default: --out-profile)"
    )
    parser.add_argument(
        "--stage-inputs",
        action="store_true",
        help="also keep the source (and its BF16 form) under --out, with _STAGED.json",
    )
    parser.add_argument(
        "--ref-index", help="model.safetensors.index.json whose tensor names the BF16 must have"
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=verification.DEFAULT_SAMPLES,
        help="quantized modules compared per scheme (0 = all)",
    )
    parser.add_argument(
        "--verify-full", action="store_true", help="compare every byte of every unchanged tensor"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument(
        "--force", action="store_true", help="run even if the plan says it does not fit"
    )
    parser.set_defaults(handler=commands.run)


def _add_report(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "report", help="before/after report of an output, with bit-wise verification"
    )
    parser.add_argument("--src", required=True, help="the BF16 checkpoint the output was made from")
    parser.add_argument("--ckpt", required=True, help="the quantized output")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--model", help="model name, or the path of a model config")
    parser.add_argument("--src-profile", help="AWS profile that reads --src")
    parser.add_argument("--ckpt-profile", help="AWS profile that reads --ckpt")
    parser.add_argument(
        "--samples",
        type=int,
        default=verification.DEFAULT_SAMPLES,
        help="quantized modules compared per scheme (0 = all)",
    )
    parser.add_argument(
        "--full", action="store_true", help="compare every byte of every unchanged tensor"
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="headers and scales only; no weight comparison"
    )
    parser.add_argument("--out", help="write the report as Markdown here")
    parser.add_argument("--html", help="write the report as one self-contained HTML page here")
    parser.add_argument("--json", help="write the report data here")
    parser.set_defaults(handler=commands.report)


def _add_smoke(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "smoke", help="sanity test of an OpenAI-compatible endpoint serving the checkpoint"
    )
    parser.add_argument("--url", required=True, help="e.g. http://host:8000")
    parser.add_argument("--served-model", required=True)
    parser.add_argument(
        "--effort", help="chat_template_kwargs.reasoning_effort, for models that take it"
    )
    parser.add_argument("--timeout", type=int, default=DEFAULT_SMOKE_TIMEOUT_SECONDS)
    parser.set_defaults(handler=commands.smoke)


def build_parser() -> argparse.ArgumentParser:
    """The parser of the `ptq` command, with every subcommand."""
    parser = argparse.ArgumentParser(
        prog="ptq", description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"ptqkit {__version__}")
    volume = parser.add_mutually_exclusive_group()
    volume.add_argument("-v", "--verbose", action="store_true", help="log debug detail")
    volume.add_argument("-q", "--quiet", action="store_true", help="log warnings and errors only")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_list(subparsers)
    _add_doctor(subparsers)
    _add_run(subparsers)
    _add_report(subparsers)
    _add_smoke(subparsers)
    subparsers.add_parser("mcp", help="MCP server on stdio").set_defaults(handler=commands.mcp)
    return parser
