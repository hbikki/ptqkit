"""The weight-only engine: quantization of fused MoE expert tensors from the weights alone. numpy only, CPU only.

No calibration and no model code: an expert tensor stored [experts, in, out] is read from its shard, quantized
one expert at a time and written back under the same name, with its scale tensors next to it.

e2m1      the 4-bit code both formats store weights in
mxfp4     the MXFP4 rule: one power-of-two scale per 32 weights
nvfp4     the NVFP4 rule: one FP8 scale per 16 weights and one float32 scale per expert
formats   what each format leaves in a checkpoint
convert   a checkpoint through a format, shard by shard, and the structure check of the result
engine    the Engine the pipeline calls
"""
