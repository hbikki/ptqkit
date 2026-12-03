"""The ModelOpt engine: [block-FP8 -> BF16] -> NVIDIA ModelOpt's hf_ptq with a recipe -> postprocess.

    engine               the Engine the pipeline calls
    hf_ptq               ModelOpt's example script: where it is, its CPU copy, its calibration data
    postprocess          fixes that make an export servable by SGLang, and the structure checks
    process              running a step as a child process, with its output in the log
    dequant_fp8          `python -m` script: block-FP8 checkpoint -> BF16                      (needs torch)
    derive_scales        `python -m` script: one output with another's activation scales      (needs torch)
    cuda_div_semantics   makes a CPU export byte-identical to a GPU export; imported by hf_ptq's CPU copy

This file stays empty of imports: `cuda_div_semantics` is imported inside ModelOpt's own process.
"""
