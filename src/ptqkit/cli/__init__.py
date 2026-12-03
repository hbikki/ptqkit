"""The `ptq` command.

main       main(): parse, run the command, turn errors into exit codes
parser     the arguments of every command
commands   one function per command
"""

from ptqkit.cli.main import main

__all__ = ["main"]
