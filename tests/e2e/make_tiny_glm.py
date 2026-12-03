"""Build a GLM-5.x-shaped checkpoint small enough for a laptop, for an end-to-end run of the ModelOpt recipes.

It has GLM's real layout (78 layers: 3 dense + 75 MoE, plus the MTP layer 78 that transformers does not build),
real tensor names, the real tokenizer and chat template, and random weights at toy sizes. Two forms are written:

  <out>/bf16   BF16, as zai-org publishes it
  <out>/fp8    block-FP8 (128x128 blocks, weight_scale_inv), as training frameworks export it: what `ptq run`
               gets for fine-tuned checkpoints

usage (in the ptqkit image):
  python make_tiny_glm.py --template <dir with a GLM config.json, tokenizer.json, tokenizer_config.json,
                                      chat_template.jinja> --out <dir>
"""

import argparse
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
MTP = "model.layers.78."  # the MTP layer: transformers does not build it
LAST_LAYER = "model.layers.77."
MTP_SHARD = "model-extra-restored.safetensors"  # the MTP layer sits in its own file in such exports
BLOCK = 128
FP8_MAX = 448
TINY = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "n_routed_experts": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 32,
    "kv_lora_rank": 16,
    "qk_nope_head_dim": 24,
    "qk_rope_head_dim": 8,
    "qk_head_dim": 32,
    "v_head_dim": 32,
    "head_dim": 24,
    "index_head_dim": 16,
    "index_n_heads": 2,
}
NOT_MODEL_CONFIG = ("quantization_config", "transformers_version", "architectures")
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
FP8_WEIGHT = re.compile(
    r"\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj|gate_proj|up_proj|down_proj|wk|wq_b)"
    r"\.weight$"
)
FP8_QUANTIZATION_CONFIG = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [BLOCK, BLOCK],
}


def read_json(path):
    with open(path) as file:
        return json.load(file)


def write_json(path, data):
    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def load_all(directory):
    tensors = {}
    for name in sorted(n for n in os.listdir(directory) if n.endswith(".safetensors")):
        with safe_open(os.path.join(directory, name), "pt") as shard:
            for key in shard.keys():  # noqa: SIM118  a safetensors handle is not iterable
                tensors[key] = shard.get_tensor(key)
    return tensors


def save_sharded(tensors, directory, per_shard=5000):
    """Several shards plus an index, like a real checkpoint."""
    for name in os.listdir(directory):
        if name.endswith(".safetensors") or name == INDEX:
            os.remove(os.path.join(directory, name))
    keys = sorted(key for key in tensors if not key.startswith(MTP))
    mtp = sorted(key for key in tensors if key.startswith(MTP))
    chunks = [keys[i : i + per_shard] for i in range(0, len(keys), per_shard)]
    weight_map = {}
    for number, chunk in enumerate(chunks, 1):
        name = f"model-{number:05d}-of-{len(chunks):05d}.safetensors"
        shard = {key: tensors[key] for key in chunk}
        save_file(shard, os.path.join(directory, name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(chunk, name))
    if mtp:
        shard = {key: tensors[key] for key in mtp}
        save_file(shard, os.path.join(directory, MTP_SHARD), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(mtp, MTP_SHARD))
    total = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    write_json(os.path.join(directory, INDEX), index)


def build_model(config):
    """A randomly initialized GLM of this config, in BF16."""
    from transformers import AutoModelForCausalLM, GlmMoeDsaConfig

    model = AutoModelForCausalLM.from_config(GlmMoeDsaConfig(**config)).to(torch.bfloat16)
    # transformers initializes norms to 1 and biases to 0; real checkpoints do not have that, and a model of
    # constants hides errors. Every tensor of 2 or more dimensions is already random; perturb the rest.
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            if parameter.dim() < 2:
                parameter.add_(torch.randn_like(parameter.float()).to(parameter.dtype) * 0.05)
    return model


def add_mtp_layer(tensors, hidden_size):
    """Layer 77's tensors under index 78, re-drawn, plus the four tensors only the MTP layer has."""
    for key in [key for key in tensors if key.startswith(LAST_LAYER)]:
        tensor = tensors[key]
        tensors[key.replace(LAST_LAYER, MTP)] = (torch.randn(tensor.shape) * 0.02).to(tensor.dtype)
    tensors[MTP + "eh_proj.weight"] = (torch.randn(hidden_size, 2 * hidden_size) * 0.02).to(
        torch.bfloat16
    )
    for norm in ("enorm", "hnorm", "shared_head.norm"):
        tensors[f"{MTP}{norm}.weight"] = (1 + torch.randn(hidden_size) * 0.05).to(torch.bfloat16)


def to_block_fp8(weight):
    """(the F8_E4M3 weight, its scale_inv: one float32 per 128x128 block)."""
    w = weight.float()
    rows, cols = -(-w.shape[0] // BLOCK), -(-w.shape[1] // BLOCK)
    scale = torch.empty(rows, cols)
    for i in range(rows):
        for j in range(cols):
            block = w[i * BLOCK : (i + 1) * BLOCK, j * BLOCK : (j + 1) * BLOCK]
            scale[i, j] = block.abs().max().clamp_min(1e-12) / FP8_MAX
    full = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (w / full[: w.shape[0], : w.shape[1]]).to(torch.float8_e4m3fn), scale


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--experts", type=int, default=4, help="routed experts per layer (the real models have 256)"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    real = read_json(os.path.join(args.template, CONFIG))
    config = {key: value for key, value in real.items() if key not in NOT_MODEL_CONFIG}
    config.update(TINY, n_routed_experts=args.experts, num_experts=args.experts)
    model = build_model(config)
    bf16 = os.path.join(args.out, "bf16")
    shutil.rmtree(args.out, ignore_errors=True)
    model.save_pretrained(bf16, safe_serialization=True)
    tensors = load_all(bf16)
    # The router's correction bias is float32 in real checkpoints (moe_router_dtype), as the model keeps it;
    # .to(bfloat16) above converted it.
    for key in tensors:
        if key.endswith("e_score_correction_bias"):
            tensors[key] = tensors[key].float()
    fused = [key for key in tensors if key.endswith(("experts.gate_up_proj", "experts.down_proj"))]
    dtypes = sorted({str(tensor.dtype) for tensor in tensors.values()})
    print(
        f"saved by transformers: {len(tensors)} tensors; fused expert tensors: {len(fused)}; "
        f"dtypes {dtypes}"
    )
    layer_3 = {
        key.split(".", 3)[3].replace(".weight", "")
        for key in tensors
        if key.startswith("model.layers.3.") and ".experts." not in key
    }
    print("layer 3:", sorted(layer_3))

    add_mtp_layer(tensors, config["hidden_size"])
    save_sharded(tensors, bf16)
    saved = read_json(os.path.join(bf16, CONFIG))
    print(
        "config as transformers wrote it: head_dim",
        saved.get("head_dim"),
        "| transformers",
        saved.get("transformers_version"),
    )
    source_config = {**saved, "head_dim": config["head_dim"]}
    source_config["num_nextn_predict_layers"] = config["num_nextn_predict_layers"]
    source_config.pop("transformers_version", None)
    write_json(os.path.join(bf16, CONFIG), source_config)
    for name in TOKENIZER_FILES:
        if os.path.isfile(os.path.join(args.template, name)):
            shutil.copy2(os.path.join(args.template, name), os.path.join(bf16, name))

    # The block-FP8 export: attention and MLP projection weights in block-FP8, everything else as it is.
    fp8 = os.path.join(args.out, "fp8")
    shutil.copytree(bf16, fp8)
    exported, quantized = {}, 0
    for key, tensor in tensors.items():
        if FP8_WEIGHT.search(key) and tensor.dim() == 2:
            exported[key], exported[key + "_scale_inv"] = to_block_fp8(tensor)
            quantized += 1
        else:
            exported[key] = tensor
    save_sharded(exported, fp8)
    fp8_config = {**source_config, "quantization_config": FP8_QUANTIZATION_CONFIG}
    write_json(os.path.join(fp8, CONFIG), fp8_config)
    print(f"bf16: {len(tensors)} tensors; fp8: {quantized} of them block-FP8 -> {args.out}")


if __name__ == "__main__":
    main()
