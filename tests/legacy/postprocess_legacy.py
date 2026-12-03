#!/usr/bin/env python3
"""Fix a ModelOpt NVFP4 export of GLM-5.2 / GLM-5.3 so SGLang serves it, then check the recipe did what it should.

1. Carry over tensors present in the BF16 source but missing from the export: the MTP (NextN) layer
   `model.layers.78.*`, which transformers never builds (GlmMoeDsa sets
   `_keys_to_ignore_on_load_unexpected = [r"model\\.layers\\.78.*"]`). Copied byte for byte into extra shards; the
   index is updated.
2. config.json: every key the source defines keeps the source value (transformers re-serializes GlmMoeDsaConfig with
   head_dim=64; the source has 192). quantization_config and keys only in the export are kept.
3. Copy tokenizer / chat template / generation config from the source if the export lacks them, and remove files
   hf_ptq copied from the source that describe the source (`_SHA256SUMS`, `_dequant_report.json`).
4. Add "model.layers.78*" to the exclude lists. ModelOpt lists the MTP layer per sub-module
   ("model.layers.78.mlp.experts.0.down_proj", ...), but SGLang asks about the fused MoE prefix
   "model.layers.78.mlp.experts", which none of those match, so it would allocate FP4 params for the BF16 MTP experts.
   --scope nv53 (MIXED_PRECISION, recipe C6) makes quantized_layers match NVIDIA's GLM-5.3 release, which SGLang
   resolves by prefix: a fused "model.layers.<n>.mlp.experts" entry per MoE layer, "<layer 0-2>.mlp.gate_up_proj"
   (SGLang fuses gate/up; the GLM model class has no packed-module mapping for it) and packed_modules_mapping.
5. Checks, exit 1 on failure: FP8 KV; no k_scale / v_scale tensors (calibrated KV scales make SGLang decode garbage);
   exactly the 57,600 routed-expert projections of layers 3-77 are NVFP4; --scope experts: quant_algo NVFP4 and
   nothing else quantized; --scope nv53: quant_algo MIXED_PRECISION and exactly the 9 dense-MLP projections of layers
   0-2 are FP8 per-tensor; every input_scale is 1.0 (--expect-uncalibrated 1, recipe C0) or finite, positive and not
   1.0 (C2, C6).

usage: postprocess.py --src <bf16 dir> --export <export dir> --scope experts|nv53 --expect-uncalibrated 0|1
                      --report <json>
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys

from safetensors import safe_open
from safetensors.torch import save_file

AUX = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
]
SHARD_BYTES = 5 * 2**30
MTP = 78
EXP_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$")
NVFP4_MODULES = 75 * 256 * 3  # layers 3-77 x 256 routed experts x gate/up/down
FP8_DENSE = [f"model.layers.{i}.mlp.{p}_proj" for i in range(3) for p in ("gate", "up", "down")]


def load_index(d):
    p = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(p):
        return json.load(open(p))
    wm = {}  # single-file export
    for f in sorted(x for x in os.listdir(d) if x.endswith(".safetensors")):
        with safe_open(os.path.join(d, f), "pt") as s:
            for k in s.keys():
                wm[k] = f
    return {"metadata": {}, "weight_map": wm}


def tensor_bytes(path):
    """Sum of the tensor data sizes in a .safetensors file, read from its header (what index total_size counts)."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__")


def carry_missing(a, src, exp, rep):
    missing = sorted(set(src["weight_map"]) - set(exp["weight_map"]))
    # The export keeps the source's tensor names (quantized in place), so a missing name was dropped, not renamed.
    rep["unexpected_missing"] = [k for k in missing if not k.startswith(f"model.layers.{MTP}.")]
    if not missing:
        return
    by_shard = {}
    for k in missing:
        by_shard.setdefault(src["weight_map"][k], []).append(k)
    buf, size, n = {}, 0, 0

    def flush():
        nonlocal buf, size, n
        if not buf:
            return
        n += 1
        name = f"model-carried-{n:05d}.safetensors"
        save_file(buf, os.path.join(a.export, name), metadata={"format": "pt"})
        for kk in buf:
            exp["weight_map"][kk] = name
        buf, size = {}, 0

    for shard, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(a.src, shard), "pt") as s:
            for k in keys:
                t = s.get_tensor(k)
                buf[k] = t.contiguous()
                b = t.numel() * t.element_size()
                size += b
                rep["carried"] += 1
                rep["carried_bytes"] += b
                if size >= SHARD_BYTES:
                    flush()
    flush()
    meta = exp.setdefault("metadata", {})
    if "total_size" in meta:
        meta["total_size"] += rep["carried_bytes"]
    else:  # single-file export: no index yet, so count every tensor's bytes
        meta["total_size"] = sum(tensor_bytes(os.path.join(a.export, f)) for f in set(exp["weight_map"].values()))
    json.dump(exp, open(os.path.join(a.export, "model.safetensors.index.json"), "w"), indent=2)


def fix_mixed(q, qc, rep):
    """MIXED_PRECISION: the quantized_layers entries SGLang resolves by prefix, as in nvidia/GLM-5.3-NVFP4."""
    rep["added_quantized_layers"] = 0
    for d in (q.get("quantized_layers"), qc.get("quantized_layers")):
        if not isinstance(d, dict):
            continue
        add = {}
        for k, v in d.items():
            e = EXP_RE.match(k)
            if e and f"model.layers.{e.group(1)}.mlp.experts" not in d:
                add.setdefault(f"model.layers.{e.group(1)}.mlp.experts", dict(v))
            if k.endswith(".gate_proj") and not e:
                base = k[: -len(".gate_proj")]
                up = d.get(base + ".up_proj")
                if up and up.get("quant_algo") == v.get("quant_algo") and base + ".gate_up_proj" not in d:
                    add[base + ".gate_up_proj"] = dict(v)
        d.update(add)
        rep["added_quantized_layers"] = max(rep["added_quantized_layers"], len(add))
    pat = f"model.layers.{MTP}*"
    # The same in hf_quant_config.json and in config.json's quantization_config, as NVIDIA's release has them.
    for d, key in ((q, "exclude_modules"), (qc, "ignore")):
        d.setdefault("packed_modules_mapping", {"gate_up_proj": ["gate_proj", "up_proj"]})
        if pat not in (d.get(key) or []):
            d[key] = (d.get(key) or []) + [pat]
            rep["added_exclude"].append(f"{key}:{pat}")
    for g in (qc.get("config_groups") or {}).values():  # FP8 group targets: the fused gate_up_proj too
        t = g.get("targets") or []
        fused = [x[: -len(".gate_proj")] + ".gate_up_proj" for x in t if x.endswith(".gate_proj")]
        g["targets"] = sorted(set(t) | {f for f in fused if f[: -len(".gate_up_proj")] + ".up_proj" in t})


def check(a, exp, q, rep):
    fails = []
    if q.get("kv_cache_quant_algo") != "FP8":
        fails.append(f"kv_cache_quant_algo {q.get('kv_cache_quant_algo')}")
    wm = exp["weight_map"]
    kv = [k for k in wm if re.search(r"\.(k_scale|v_scale|kv_scale)$", k)]
    if kv:
        fails.append(f"{len(kv)} KV-cache scale tensors, e.g. {kv[0]}")
    want_algo = "MIXED_PRECISION" if a.scope == "nv53" else "NVFP4"
    if q.get("quant_algo") != want_algo:
        fails.append(f"quant_algo {q.get('quant_algo')}, want {want_algo}")
    mods = sorted(k[: -len(".weight_scale_2")] for k in wm if k.endswith(".weight_scale_2"))
    off_scope = [m for m in mods if not ((e := EXP_RE.match(m)) and 3 <= int(e.group(1)) <= 77)]
    if len(mods) != NVFP4_MODULES or off_scope:
        fails.append(f"{len(mods)} NVFP4 modules (want {NVFP4_MODULES}), {len(off_scope)} outside the routed experts")
    # FP8 per-tensor modules: a weight_scale but no weight_scale_2
    fp8 = sorted(k[: -len(".weight_scale")] for k in wm if k.endswith(".weight_scale") and k + "_2" not in wm)
    want_fp8 = sorted(FP8_DENSE) if a.scope == "nv53" else []
    if fp8 != want_fp8:
        fails.append(f"FP8 modules {fp8[:4]}... ({len(fp8)}), want {len(want_fp8)} dense-MLP projections")
    if a.scope == "nv53":
        ql = q.get("quantized_layers") or {}
        algo = {k: str(v.get("quant_algo")).upper() for k, v in ql.items()}
        miss = [
            f"model.layers.{i}.mlp.experts"
            for i in range(3, 78)
            if algo.get(f"model.layers.{i}.mlp.experts") != "NVFP4"
        ]
        miss += [
            m for m in FP8_DENSE + [f"model.layers.{i}.mlp.gate_up_proj" for i in range(3)] if algo.get(m) != "FP8"
        ]
        if miss:
            fails.append(f"{len(miss)} quantized_layers entries SGLang looks up are missing or wrong, e.g. {miss[0]}")
    by_shard = {}
    for m in mods + fp8:
        if m + ".input_scale" not in wm:
            fails.append(f"no input_scale for {m}")
            break
        by_shard.setdefault(wm[m + ".input_scale"], []).append(m + ".input_scale")
    vals = []
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(a.export, shard), "pt") as s:
            vals += [s.get_tensor(k).float().item() for k in keys]
    ones = sum(v == 1.0 for v in vals)
    bad = sum(not (math.isfinite(v) and v > 0) for v in vals)
    if a.expect_uncalibrated and ones != len(vals):
        fails.append(f"uncalibrated recipe, but {len(vals) - ones} input_scale values are not 1.0")
    if not a.expect_uncalibrated and (ones or bad):
        fails.append(f"calibrated recipe, but {ones} input_scale values are 1.0 and {bad} are not finite and > 0")
    vals.sort()
    rep["checks"] = {
        "quant_algo": q.get("quant_algo"),
        "nvfp4_modules": len(mods),
        "fp8_modules": len(fp8),
        "kv_scale_tensors": len(kv),
        "input_scale": {"n": len(vals), "ones": ones, "p50": vals[len(vals) // 2] if vals else None},
        "fails": fails,
    }
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--scope", choices=["experts", "nv53"], required=True)
    ap.add_argument("--expect-uncalibrated", type=int, choices=[0, 1], required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--check-only", action="store_true", help="run the checks (step 5) only; change nothing")
    a = ap.parse_args()
    if a.check_only:
        exp, rep = load_index(a.export), {}
        q = json.load(open(os.path.join(a.export, "hf_quant_config.json")))["quantization"]
        fails = check(a, exp, q, rep)
        json.dump(rep, open(a.report, "w"), indent=1)
        print(json.dumps(rep))
        if fails:
            sys.exit("FAILED: " + "; ".join(fails))
        return
    rep = {"carried": 0, "carried_bytes": 0, "config_changes": {}, "aux_copied": [], "removed": [], "added_exclude": []}

    # 1. MTP carry-over
    exp = load_index(a.export)
    carry_missing(a, load_index(a.src), exp, rep)

    # 2. config.json from the source
    cfg_p = os.path.join(a.export, "config.json")
    cfg = json.load(open(cfg_p))
    for k, v in json.load(open(os.path.join(a.src, "config.json"))).items():
        if k not in ("quantization_config", "transformers_version") and cfg.get(k) != v:
            rep["config_changes"][k] = [cfg.get(k), v]
            cfg[k] = v

    # 3. tokenizer / chat template / generation config
    for f in AUX:
        if os.path.exists(os.path.join(a.src, f)) and not os.path.exists(os.path.join(a.export, f)):
            shutil.copy2(os.path.join(a.src, f), os.path.join(a.export, f))
            rep["aux_copied"].append(f)
    for f in sorted(os.listdir(a.export)):
        if f.startswith("_") and os.path.isfile(os.path.join(a.src, f)):
            os.remove(os.path.join(a.export, f))
            rep["removed"].append(f)

    # 4. MTP exclude pattern SGLang matches
    hq_p = os.path.join(a.export, "hf_quant_config.json")
    hq = json.load(open(hq_p))
    q, qc = hq["quantization"], cfg.get("quantization_config", {})
    pat = f"model.layers.{MTP}*"
    for d, key in ((q, "exclude_modules"), (qc, "ignore"), (qc, "exclude_modules")):
        lst = d.get(key)
        if isinstance(lst, list) and any(x.startswith(f"model.layers.{MTP}.") for x in lst) and pat not in lst:
            lst.append(pat)
            rep["added_exclude"].append(f"{key}:{pat}")
    if q.get("quant_algo") == "MIXED_PRECISION":
        fix_mixed(q, qc, rep)
    json.dump(cfg, open(cfg_p, "w"), indent=2)
    json.dump(hq, open(hq_p, "w"), indent=4)

    # 5. checks
    fails = check(a, exp, q, rep)
    if rep["unexpected_missing"]:
        fails.append(f"{len(rep['unexpected_missing'])} non-MTP source tensors missing from the export")
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 8 else f"{len(v)} items") for k, v in rep.items()}))
    if fails:
        sys.exit("FAILED: " + "; ".join(fails))


if __name__ == "__main__":
    main()
