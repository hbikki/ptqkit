"""`main()`: parse the arguments, run the command, turn errors into exit codes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from ptqkit import logs
from ptqkit.cli.parser import build_parser
from ptqkit.errors import PtqError

EXIT_INTERRUPTED = 130
Handler = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `ptq` command. Returns its exit code."""
    args = build_parser().parse_args(argv)
    logs.configure(1 if args.verbose else -1 if args.quiet else 0)
    handler: Handler = args.handler
    try:
        return handler(args)
    except PtqError as error:
        print(f"ptq: error: {error}", file=sys.stderr)
        return error.exit_code
    except KeyboardInterrupt:
        print("ptq: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
