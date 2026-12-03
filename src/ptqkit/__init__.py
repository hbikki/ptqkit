"""ptqkit: post-training quantization of large MoE language models.

The command line (`ptq`, or `python -m ptqkit`) is the main interface. From Python, the same operations are:

    from ptqkit.pipeline import RunOptions, run, inspect_output
    from ptqkit.preflight import check

This module stays import-light on purpose: the ModelOpt engine imports one of its submodules inside ModelOpt's own
process.
"""

__version__ = "0.2.0"
