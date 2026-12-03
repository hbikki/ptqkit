"""What the commands do: plan a run, run it, report on an output, smoke-test a served checkpoint.

    options      RunOptions and the results of the operations
    preflight    check(): the source, the plan and the model config's fit, before anything starts
    run          run(): plan, fetch, quantize, verify, report, publish
    inspection   inspect_output(): the report of an output that exists
    smoke        run(): three requests with known answers to a served checkpoint

From Python:

    from ptqkit.pipeline import RunOptions, run, inspect_output, preflight
"""

from ptqkit.pipeline.inspection import inspect_output
from ptqkit.pipeline.options import Inspection, RecipeOutcome, RunOptions, RunResult
from ptqkit.pipeline.run import run

__all__ = ["Inspection", "RecipeOutcome", "RunOptions", "RunResult", "inspect_output", "run"]
