"""The ModelOpt path without ModelOpt: postprocess against the reference script, and verify and
report on synthetic NVFP4 / FP8 exports, FP8 -> BF16, and deriving scales. The calibration step itself (ModelOpt's
hf_ptq) needs the image and a real model, and is not covered here."""

import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import (
    GLM_CFG,
    bf16,
    flip_bit,
    read_json,
    tiny_glm,
    write_ckpt,
    write_json,
    write_text,
)
from ptqkit import checkpoint as st
from ptqkit import cli, config, engines, report
from ptqkit import verification as verify
from ptqkit.engines import RunContext
from ptqkit.engines.modelopt import block_fp8, hf_ptq, postprocess
from ptqkit.errors import EngineError, UsageError
from ptqkit.hardware import Plan
from ptqkit.storage import Store
from ptqkit.verification import rederive

LEGACY = os.path.join(os.path.dirname(__file__), "legacy", "postprocess_legacy.py")
# the legacy script counts on 75 x 256 x 3 expert projections
FULL = dict(GLM_CFG, n_routed_experts=256)


def _raw_export(tmp_path, mixed):
    """A BF16 source and a ModelOpt export of it as hf_ptq leaves it, before postprocess.

    GLM's real tensor names, toy shapes. The export lacks the MTP layer, has head_dim rewritten, and carries
    two files that describe the source.
    """
    rng = np.random.default_rng(1)
    attention = np.random.default_rng(2)
    src, exp, ql = {}, {}, {}

    def f32(value):
        return ("F32", np.array(value, np.float32))

    for layer in range(79):
        p = f"model.layers.{layer}."
        t = {
            p + "self_attn.q_b_proj.weight": ("BF16", bf16(rng, 2, 4)),
            p + "self_attn.o_proj.weight": ("BF16", bf16(attention, 130, 200)),
            p + "input_layernorm.weight": ("BF16", bf16(rng, 4)),
        }
        src.update(t)
        if layer < 78:
            exp.update(t)
        if layer < 3:
            for proj in ("gate", "up", "down"):
                m = p + f"mlp.{proj}_proj"
                src[m + ".weight"] = ("BF16", bf16(rng, 2, 4))
                if mixed:
                    exp.update(
                        {
                            m + ".weight": ("F8_E4M3", np.zeros((2, 4), np.uint8)),
                            m + ".weight_scale": f32(0.01),
                            m + ".input_scale": f32(0.02),
                        }
                    )
                    ql[m] = {"quant_algo": "FP8"}
                else:
                    exp[m + ".weight"] = src[m + ".weight"]
            continue
        if layer < 78:
            ql[p + "mlp.experts"] = {"quant_algo": "NVFP4", "group_size": 16}
        for e in range(256):
            for proj in ("gate", "up", "down"):
                m = p + f"mlp.experts.{e}.{proj}_proj"
                src[m + ".weight"] = ("BF16", np.zeros((1, 16), np.uint16))
                if layer < 78:
                    exp.update(
                        {
                            m + ".weight": ("U8", np.zeros((1, 8), np.uint8)),
                            m + ".weight_scale": ("F8_E4M3", np.zeros((1, 1), np.uint8)),
                            m + ".weight_scale_2": f32(1e-4),
                            m + ".input_scale": f32(0.001 + e * 1e-6 if mixed else 1.0),
                        }
                    )
    mtp = [
        f"model.layers.78.mlp.experts.{e}.{p}_proj"
        for e in range(2)
        for p in ("gate", "up", "down")
    ]
    q = {"quant_algo": "MIXED_PRECISION" if mixed else "NVFP4", "kv_cache_quant_algo": "FP8"}
    qc = {
        "quant_method": "modelopt",
        "quant_algo": q["quant_algo"],
        "producer": {"name": "modelopt"},
    }
    if mixed:
        q["quantized_layers"] = ql
        qc.update(
            quantized_layers=copy.deepcopy(ql),
            ignore=[],
            config_groups={
                "group_0": {
                    "weights": {"num_bits": 8},
                    "targets": sorted(k for k in ql if "experts" not in k),
                },
                "group_1": {
                    "weights": {"num_bits": 4},
                    "targets": sorted(k for k in ql if "experts" in k),
                },
            },
        )
    else:  # ModelOpt lists the layer it did not quantize per sub-module
        q.update(group_size=16, exclude_modules=["lm_head", *mtp])
        qc["ignore"] = ["lm_head", *mtp]
    s = write_ckpt(
        str(tmp_path / "src"),
        {
            "model-00001-of-00002.safetensors": dict(list(src.items())[: len(src) // 2]),
            "model-00002-of-00002.safetensors": dict(list(src.items())[len(src) // 2 :]),
        },
        FULL,
        {
            "tokenizer.json": "{}",
            "chat_template.jinja": "t",
            "generation_config.json": "{}",
            "_SHA256SUMS": "x",
            "_dequant_report.json": "{}",
        },
    )
    e = write_ckpt(
        str(tmp_path / "exp"),
        {"model-00001-of-00001.safetensors": exp},
        dict(FULL, head_dim=64, transformers_version="5.0", quantization_config=qc),
        {
            "_SHA256SUMS": "x",
            "_dequant_report.json": "{}",
            "hf_quant_config.json": json.dumps(
                {"producer": {"name": "modelopt"}, "quantization": q}
            ),
        },
    )
    return s, e


def _state(d):
    """Everything postprocess may change, in a comparable form."""
    ck = st.Checkpoint(Store(), d)
    carried = {k: (ck.meta(k)[:2], ck.raw(k)) for k, f in ck.weight_map.items() if "carried" in f}
    return {
        "files": sorted(os.listdir(d)),
        "config": read_json(os.path.join(d, "config.json")),
        "quant": read_json(os.path.join(d, "hf_quant_config.json")),
        "weight_map": ck.weight_map,
        "index_meta": read_json(os.path.join(d, st.INDEX))["metadata"],
        "carried": carried,
    }


@pytest.mark.parametrize(
    ("recipe", "scope", "uncal"),
    [("mixed", "nv53", 0), ("uncalibrated", "experts", 1)],
)
def test_postprocess_matches_the_reference_script(tmp_path, recipe, scope, uncal):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    src, exp = _raw_export(tmp_path, mixed=recipe == "mixed")
    old = shutil.copytree(exp, str(tmp_path / "exp-legacy"))
    legacy_report = str(tmp_path / "legacy.json")
    subprocess.run(
        [
            sys.executable,
            LEGACY,
            "--src",
            src,
            "--export",
            old,
            "--scope",
            scope,
            "--expect-uncalibrated",
            str(uncal),
            "--report",
            legacy_report,
        ],
        check=True,
        capture_output=True,
    )
    model = config.load_all()["glm5"]
    rep = postprocess.run(src, exp, model, model.recipes[recipe], FULL)
    assert rep["checks"]["fails"] == []
    new, was = _state(exp), _state(old)
    for key in was:
        assert new[key] == was[key], key
    want = read_json(legacy_report)
    assert {k: rep[k] for k in want if k != "added_exclude"} == {
        k: v for k, v in want.items() if k != "added_exclude"
    }
    assert sorted(rep["added_exclude"]) == sorted(want["added_exclude"])
    assert rep["carried"] == 3 + 256 * 3
    assert "model.layers.78*" in new["quant"]["quantization"]["exclude_modules"]
    assert new["config"]["head_dim"] == 192
    if recipe == "mixed":
        ql = new["quant"]["quantization"]["quantized_layers"]
        assert ql["model.layers.0.mlp.gate_up_proj"] == {"quant_algo": "FP8"}
        assert len(ql) == 75 + 9 + 3


def test_postprocess_checks_catch_a_wrong_export(tmp_path):
    src, exp = _raw_export(tmp_path, mixed=True)
    model = config.load_all()["glm5"]
    # a `mixed` export, `calibrated` expected
    fails = postprocess.run(src, exp, model, model.recipes["calibrated"], FULL)["checks"]["fails"]
    assert any("quant_algo MIXED_PRECISION, want NVFP4" in f for f in fails)
    assert any("FP8 modules" in f for f in fails)
    hq = os.path.join(exp, "hf_quant_config.json")
    q = read_json(hq)
    q["quantization"]["kv_cache_quant_algo"] = None
    write_json(hq, q)
    fails = postprocess.run(src, exp, model, model.recipes["uncalibrated"], FULL, check_only=True)[
        "checks"
    ]["fails"]
    assert "kv_cache_quant_algo None" in fails
    assert any("uncalibrated recipe, but" in f for f in fails)


def test_verify_and_report_on_nvfp4_and_fp8(tmp_path, capsys):
    src, out = tiny_glm(tmp_path)
    model = config.load_all()["glm5"]
    s, c = st.Checkpoint(Store(), src), st.Checkpoint(Store(), out)
    v = verify.verify(s, c, model, model.recipes["mixed"], GLM_CFG, samples=0, full=True)
    assert v["fails"] == []
    assert v["nvfp4"]["modules"] == 75 * 2 * 3
    assert v["fp8"]["compared"] == 9
    assert v["nvfp4"]["scale_match_min"] == 1.0
    assert v["nvfp4"]["code_match_min"] == 1.0
    assert v["fp8"]["byte_match_min"] == 1.0
    assert 0.05 < v["nvfp4"]["rel_error_median"] < 0.15
    assert v["fp8"]["rel_error_median"] < 0.05
    data = report.build(s, c, model, model.recipes["mixed"], GLM_CFG, verification=v)
    t, groups = data["totals"], {g["role"]: g for g in data["by_role"]}
    assert t["tensors_before"] == len(s.weight_map)
    assert t["quantized"] == {"nvfp4": 450, "fp8": 9}
    assert t["bias_tensors"] == 76
    assert t["bias_changed"] == 0
    ex = groups["Routed experts (layers 3-77)"]
    assert ex["params"] == 450 * 16 * 64
    assert ex["dtypes_before"] == ["BF16"]
    assert ex["dtypes_after"] == ["U8"]
    assert ex["bytes_after"] == 450 * (16 * 32 + 16 * 4 + 4 + 4)
    assert ex["treatment"] == "NVFP4"
    assert groups["MTP layer 78 (draft head)"]["treatment"] == "unchanged"
    assert groups["Dense MLP (layers 0-2)"]["treatment"] == "FP8"
    md = report.markdown(data)
    assert "`model.layers.N.mlp.experts.E.gate_proj.weight_scale_2`" in md
    assert "global weight scale of the module" in md
    assert "activation scale of the module" in md
    assert "| Bias tensors" in md

    # the same layout with different weights: not the source
    other, _ = tiny_glm(tmp_path / "other", seed=4)
    wrong = verify.verify(st.Checkpoint(Store(), other), c, model, model.recipes["mixed"], GLM_CFG)
    assert report.failures({"verify": wrong, "checks": {"fails": ["x"]}}) == [*wrong["fails"], "x"]
    assert any("nvfp4: scale match below" in f for f in wrong["fails"])
    assert any("not bit-identical" in f for f in wrong["fails"])
    # count, not examples
    assert wrong["unchanged"]["different_count"] > len(wrong["unchanged"]["different"]) == 10
    assert cli.main(["report", "--src", other, "--ckpt", out, "--recipe", "mixed"]) == 1
    md = capsys.readouterr().out
    assert "**Result: FAIL**" in md
    assert f"{wrong['unchanged']['different_count']} differ, 0 missing" in md


def test_fp8_bytes_reproduce_with_the_scale_as_stored_or_rounded_to_bf16(tmp_path):
    """An export divides by the float32 scale it stores (ptqkit's, made on CPU) or by that scale rounded to
    BF16 (nvidia/GLM-5.3-NVFP4). Both are quantized from the source; bytes made with another scale are not."""
    rng = np.random.default_rng(6)
    bits = bf16(rng, 64, 96)
    weights = st.f32(bits, "BF16")
    scale = np.float32(np.abs(weights).max() / 448)
    rounded = st.f32(st.bf16_bits(scale), "BF16")
    assert rounded != scale

    def fp8(divisor):
        quotient = st.f32(st.bf16_bits(weights / np.float32(divisor)), "BF16")
        return st.e4m3_bits(np.clip(quotient, -448, 448))

    stored = {
        "as stored": fp8(scale),
        "rounded to BF16": fp8(rounded),
        "another": fp8(scale * 1.01),
    }
    # the two are not the same bytes
    assert 0.9 < np.mean(stored["as stored"] == stored["rounded to BF16"]) < 1
    name = "model.layers.0.mlp.down_proj"
    shard = "model.safetensors"
    source = write_ckpt(str(tmp_path / "src"), {shard: {name + ".weight": ("BF16", bits)}}, GLM_CFG)
    matches = {}
    for label, values in stored.items():
        tensors = {
            name + ".weight": ("F8_E4M3", values),
            name + ".weight_scale": ("F32", np.array(scale, np.float32)),
        }
        out = write_ckpt(str(tmp_path / label.replace(" ", "-")), {shard: tensors}, GLM_CFG)
        measured = rederive.fp8_module(
            st.Checkpoint(Store(), source), st.Checkpoint(Store(), out), name
        )
        matches[label] = measured["byte_match"]
        assert measured["rel_error"] < 0.04
    assert (matches["as stored"], matches["rounded to BF16"]) == (1.0, 1.0)
    assert matches["another"] < 0.9


def test_calibration_data_resolution(tmp_path):
    model = config.load_all()["glm5"]
    calibration = model.recipes["mixed"].calibration
    d = tmp_path / "calib"
    (d / "nemotron-post-training-dataset-v2").mkdir(parents=True)
    (d / "nemotron-post-training-dataset-v2" / "_REVISION").write_text("abc123\n")
    (d / "cnn_dailymail-512.jsonl").write_text('{"text": "x"}\n')
    paths, offline, rec = hf_ptq.resolve_calibration(calibration, str(d))
    assert offline
    assert paths == [
        str(d / "cnn_dailymail-512.jsonl"),
        str(d / "nemotron-post-training-dataset-v2"),
    ]
    assert rec["nemotron-post-training-dataset-v2"]["revision"] == "abc123"
    assert len(rec["cnn_dailymail"]["sha256"]) == 64
    paths, offline, rec = hf_ptq.resolve_calibration(calibration, None)  # nothing staged: the Hub
    assert not offline
    assert paths == ["cnn_dailymail", "nemotron-post-training-dataset-v2"]
    assert rec == dict.fromkeys(paths, "Hugging Face Hub")


HF_PTQ = '''"""ModelOpt example."""

import argparse
import torch


def main(args):
    if not torch.cuda.is_available():
        raise OSError("GPU is required for inference.")
    for _ in range(1):
        if True:
            launch_memory_monitor()
'''


def test_cpu_copy_of_hf_ptq(tmp_path, monkeypatch):
    """On CPU the engine runs a patched copy of ModelOpt's script; on GPU, the script itself."""
    home = tmp_path / "Model-Optimizer"
    monkeypatch.setenv("MODELOPT_HOME", str(home))
    with pytest.raises(EngineError, match=r"no ModelOpt checkout at .*set MODELOPT_HOME"):
        hf_ptq.script("cpu")
    script = home / "examples" / "hf_ptq" / "hf_ptq.py"
    script.parent.mkdir(parents=True)
    script.write_text(HF_PTQ)
    assert hf_ptq.script("cuda") == str(script)
    assert os.listdir(script.parent) == ["hf_ptq.py"]
    cpu = hf_ptq.script("cpu")
    # beside the original: it imports its neighbours
    assert cpu == str(script.parent / "hf_ptq_cpu.py")
    patched = (script.parent / "hf_ptq_cpu.py").read_text()
    assert "GPU is required" not in patched
    assert "launch_memory_monitor()" not in patched
    shim = patched.index("import ptqkit.engines.modelopt.cuda_div_semantics as _ptqkit_division")
    assert shim < patched.index("_ptqkit_division.install()") < patched.index("import argparse")
    compile(patched, cpu, "exec")  # still Python
    # an up-to-date copy is not rewritten, so a read-only checkout works
    os.chmod(script.parent, 0o555)
    try:
        assert hf_ptq.script("cpu") == cpu
    finally:
        os.chmod(script.parent, 0o755)
    script.write_text(HF_PTQ.replace("launch_memory_monitor()", "start_monitor()"))
    with pytest.raises(EngineError, match=r"hf_ptq\.py changed upstream"):
        hf_ptq.script("cpu")


def test_cuda_division_semantics_on_cpu():
    """amax / 2688 on CPU must equal amax * float32(1 / 2688), which is what a GPU computes."""
    pytest.importorskip("torch")
    code = (
        "import torch\n"
        "from ptqkit.engines.modelopt import cuda_div_semantics as d\n"
        "torch.manual_seed(0)\n"
        "a = torch.rand(4096) * 10\n"
        "exact = a / 2688\n"
        "d.install(); d.install()\n"
        "want = a * (torch.tensor(1.0) / torch.tensor(2688.0))\n"
        "assert torch.equal(a / 2688, want) and torch.equal(torch.div(a, 2688), want)\n"
        "assert torch.equal(a.div(2688), want) and torch.equal(a.clone().div_(2688), want)\n"
        "assert not torch.equal(exact, want)\n"
        "assert torch.equal(a / torch.tensor(2688.0), exact)\n"
        "assert torch.equal(a.double() / 2688, a.double() / torch.tensor(2688.0, dtype=torch.float64))\n"
        "assert torch.equal(torch.div(a, 3, rounding_mode='floor'), torch.floor_divide(a, 3))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("CUDA scalar-division semantics enabled") == 1  # installed once


def test_derive_scales_with_the_model_configs_expert_pattern(tmp_path):
    """The step of the `derived` recipe: the uncalibrated export's files with the calibrated export's expert
    input_scale tensors, using the regex built from glm5.yaml."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    try:
        torch.zeros(1).numpy()
    except RuntimeError:  # e.g. torch 2.2 (the last build for Intel macOS) with numpy 2
        pytest.skip(
            "this torch build cannot hand tensors to the installed numpy, which derive_scales needs"
        )
    _, base = tiny_glm(tmp_path / "uncalibrated", mixed=False, calibrated=False)
    # same seed: the same expert weights
    src, scales = tiny_glm(tmp_path / "mixed", mixed=True, calibrated=True)
    model = config.load_all()["glm5"]
    groups = model.recipes["derived"].groups("nvfp4")
    rx = "|".join(model.pattern(g).pattern.rstrip("$") + r"\." for g in groups)
    out = str(tmp_path / "derived")
    cmd = [
        sys.executable,
        "-m",
        "ptqkit.engines.modelopt.derive_scales",
        "--base",
        base,
        "--scales",
        scales,
    ]
    cmd += ["--out", out, "--expert-regex", rx]
    subprocess.run(cmd, check=True, capture_output=True)
    a, b, c = (st.Checkpoint(Store(), d) for d in (base, scales, out))
    m = "model.layers.40.mlp.experts.1.up_proj"
    assert (
        c.scalar(m + ".input_scale")
        == b.scalar(m + ".input_scale")
        != a.scalar(m + ".input_scale")
        == 1.0
    )
    assert c.raw(m + ".weight") == a.raw(m + ".weight")
    assert c.raw(m + ".weight_scale") == a.raw(m + ".weight_scale")
    # experts only: the dense MLP stays BF16
    assert c.meta("model.layers.0.mlp.gate_proj.weight")[0] == "BF16"
    # compared: weight, weight_scale and weight_scale_2 of the 450 quantized modules, and the MTP layer's 6 BF16
    # expert weights, which the expert pattern also matches
    assert read_json(os.path.join(out, "_derive_report.json")) == {
        "replaced_input_scales": 450,
        "expert_weight_tensors_identical": 450 * 3 + 6,
    }
    v = verify.verify(st.Checkpoint(Store(), src), c, model, model.recipes["derived"], GLM_CFG)
    assert v["fails"] == []
    # a base of other weights: derive must refuse
    _, other_base = tiny_glm(tmp_path / "y", seed=9, mixed=False, calibrated=False)
    bad = subprocess.run(
        [*cmd[:4], other_base, *cmd[5:]], capture_output=True, text=True, check=False
    )
    assert bad.returncode != 0
    assert "expert weight tensors differ" in bad.stderr


def test_dequant_fp8_matches_a_numpy_dequant(tmp_path):
    """Block-FP8 (128x128 blocks, F32 scale_inv) -> BF16: the first step for an FP8 source."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    import ml_dtypes

    rng = np.random.default_rng(5)
    # not a multiple of 128: cropped
    w8 = (rng.standard_normal((200, 300)) * 40).astype(ml_dtypes.float8_e4m3fn)
    inv = (rng.random((2, 3)) * 0.01 + 1e-4).astype(np.float32)
    norm = bf16(rng, 300)
    w8b = (rng.standard_normal((64, 32)) * 40).astype(ml_dtypes.float8_e4m3fn)
    invb = np.array([[0.003]], np.float32)
    up, down = (
        "model.layers.3.mlp.experts.0.up_proj.weight",
        "model.layers.3.mlp.experts.0.down_proj.weight",
    )
    src = write_ckpt(
        str(tmp_path / "fp8"),
        # its weight is in the other shard
        {
            "model-00001-of-00002.safetensors": {
                up: ("F8_E4M3", w8.view(np.uint8)),
                up + "_scale_inv": ("F32", inv),
                "model.norm.weight": ("BF16", norm),
                down: ("F8_E4M3", w8b.view(np.uint8)),
            },
            "model-00002-of-00002.safetensors": {down + "_scale_inv": ("F32", invb)},
        },
        dict(GLM_CFG, quantization_config={"quant_method": "fp8"}),
        {"tokenizer.json": "{}"},
    )
    out = str(tmp_path / "bf16")
    dequant = [
        sys.executable,
        "-m",
        "ptqkit.engines.modelopt.dequant_fp8",
        src,
        out,
        "--workers",
        "2",
    ]
    subprocess.run(dequant, check=True, capture_output=True)
    ck = st.Checkpoint(Store(), out)
    assert sorted(ck.weight_map) == [down, up, "model.norm.weight"]
    full = np.repeat(np.repeat(inv, 128, 0), 128, 1)[:200, :300]
    want = st.bf16_bits(w8.astype(np.float32) * full)
    assert np.array_equal(ck.read(up), want.reshape(-1))
    assert np.array_equal(
        ck.read(down), st.bf16_bits(w8b.astype(np.float32) * invb[0, 0]).reshape(-1)
    )
    assert ck.raw("model.norm.weight") == norm.tobytes()
    assert "quantization_config" not in ck.json("config.json")
    rep = read_json(os.path.join(out, "_dequant_report.json"))
    assert rep["tensors"] == 3
    assert rep["fp8_dequantized"] == 2
    assert os.path.isfile(os.path.join(out, "tokenizer.json"))
    # the result must have the tensors a reference index names: here it lacks one
    reference = str(tmp_path / "reference.json")
    write_json(
        reference, {"weight_map": dict.fromkeys([up, down, "model.norm.weight", "extra"], "x")}
    )
    refused = subprocess.run(
        [*dequant[:-2], "--ref-index", reference], capture_output=True, text=True, check=False
    )
    assert refused.returncode == 1
    assert "only ours 0, only ref 1" in refused.stderr


# ---- block FP8 of dense layers: the rule, and a recipe made from a finished output ----------------------

BLOCK_FP8_REFERENCE = os.path.join(os.path.dirname(__file__), "fixtures", "block_fp8_reference.npz")
O_PROJ = "model.layers.{}.self_attn.o_proj"


def test_block_fp8_reproduces_sglangs_load_time_conversion():
    """A 140 x 260 matrix (2 x 3 blocks, partial at both edges, one all zero) against the bytes and scales of
    the torch code SGLang converts such a layer with at load, with the division a GPU does."""
    reference = np.load(BLOCK_FP8_REFERENCE)
    stored, scales = block_fp8.quantize(reference["weights"])
    assert np.array_equal(stored, reference["stored"])
    assert scales.tobytes() == reference["scales"].tobytes()
    assert scales.shape == (2, 3) == tuple(block_fp8.scale_shape((140, 260)))
    back = block_fp8.dequantize(stored, scales)
    error = np.linalg.norm(back - reference["weights"]) / np.linalg.norm(reference["weights"])
    assert 0.01 < error < 0.04


def test_block_fp8_scale_and_rounding_rules():
    w = np.zeros((129, 256), np.float32)
    w[0, 0], w[1, 1], w[2, 2] = (
        448,
        -224,
        1.0,
    )  # block (0, 0): maximum 448, so scale 1 and the values as stored
    w[5, 130] = 0.007  # block (0, 1): one weight, which becomes +448 of its block's scale
    w[128, 3] = -3.5  # block (1, 0) is one row of the matrix; the rest of it is padding
    stored, scales = block_fp8.quantize(w)
    assert (stored.dtype, stored.shape, scales.dtype, scales.shape) == (
        np.uint8,
        (129, 256),
        np.float32,
        (2, 2),
    )
    values = st.f32(stored, "F8_E4M3")
    assert (scales[0, 0], values[0, 0], values[1, 1], values[2, 2]) == (1, 448, -224, 1)
    # A scale is the block's maximum times the float32 reciprocal of 448, as a GPU computes it
    assert scales[0, 1] == np.float32(0.007) * (np.float32(1) / np.float32(448))
    assert (values[5, 130], values[128, 3]) == (448, -448)
    assert scales[1, 1] == np.float32(1e-12) * (
        np.float32(1) / np.float32(448)
    )  # an all-zero block
    assert not values[:, 128:][w[:, 128:] == 0].any()
    back = block_fp8.dequantize(stored, scales)
    assert back[0, 0] == 448
    assert back[128, 3] == pytest.approx(-3.5, rel=1e-6)


def test_mixed_attention_is_made_from_a_finished_mixed_output(tmp_path):
    src, exp = _raw_export(tmp_path, mixed=True)
    model = config.load_all()["glm5"]
    assert postprocess.run(src, exp, model, model.recipes["mixed"], FULL)["checks"]["fails"] == []
    work = tmp_path / "work"
    base = str(work / model.recipes["mixed"].out)
    recipe = model.recipes["mixed-attention"]
    out = str(work / recipe.out)
    plan = Plan(device="cpu", batch_size=None, workers=1, offload_gib=0, need_ram=0, need_disk=0)
    ctx = RunContext(model, FULL, "bf16", src, str(work), plan, bf16_dir=src)
    engine = engines.get("modelopt")
    os.makedirs(work)
    with pytest.raises(UsageError, match=r"mixed-attention needs a finished .*nvfp4-mixed"):
        engine.quantize(ctx, recipe, out)
    shutil.move(exp, base)
    write_json(os.path.join(base, "provenance.json"), {"recipe": "mixed"})
    write_text(os.path.join(base, "REPORT.md"), "the report of the mixed run")
    before = _state(base)

    produced = engine.quantize(ctx, recipe, out)
    assert produced["checks"]["fails"] == []
    assert produced["checks"]["fp8_block_modules"] == 78
    assert produced["block_fp8"] == {"block_fp8_modules": 78, "shards_rewritten": 1}
    assert produced["derived_from"] == {"mixed": {"recipe": "mixed"}}
    assert _state(base) == before  # the base output is read, never changed
    source, base_ckpt, ck = (st.Checkpoint(Store(), d) for d in (src, base, out))
    for layer in (0, 40, 77):
        weight = O_PROJ.format(layer) + ".weight"
        assert ck.meta(weight)[:2] == ("F8_E4M3", [130, 200])
        assert ck.meta(weight + "_scale_inv")[:2] == ("F32", [2, 2])
        stored, scales = block_fp8.quantize(st.f32(source.read(weight), "BF16").reshape(130, 200))
        assert ck.raw(weight) == stored.tobytes()
        assert ck.raw(weight + "_scale_inv") == scales.tobytes()
    # The MTP layer keeps its output projection, in the shard postprocess carried it in: not rewritten
    mtp = O_PROJ.format(78) + ".weight"
    assert ck.meta(mtp)[:2] == ("BF16", [130, 200])
    assert os.path.samefile(
        os.path.join(out, ck.meta(mtp).file), os.path.join(base, ck.meta(mtp).file)
    )
    unchanged = [name for name in base_ckpt.weight_map if ".o_proj." not in name or name == mtp]
    assert all(ck.meta(name)[:2] == base_ckpt.meta(name)[:2] for name in unchanged)
    assert all(ck.raw(name) == base_ckpt.raw(name) for name in unchanged[::97])
    index = read_json(os.path.join(out, st.INDEX))
    assert (
        set(index["weight_map"])
        == set(ck.weight_map)
        == set(base_ckpt.weight_map)
        | {O_PROJ.format(layer) + ".weight_scale_inv" for layer in range(78)}
    )
    assert index["metadata"]["total_size"] == sum(h.nbytes for h in ck.all_meta().values())
    # Listed for the server in both files, next to what mixed lists; the base's own records stay behind
    entry = {"quant_algo": "FP8_PB_WO", "group_size": 128}
    quantization = read_json(os.path.join(out, "hf_quant_config.json"))["quantization"]
    described = read_json(os.path.join(out, "config.json"))["quantization_config"]
    for layers in (quantization["quantized_layers"], described["quantized_layers"]):
        assert layers[O_PROJ.format(77)] == entry
        assert O_PROJ.format(78) not in layers
        assert layers["model.layers.5.mlp.experts"] == {"quant_algo": "NVFP4", "group_size": 16}
        assert len(layers) == len(before["quant"]["quantization"]["quantized_layers"]) + 78
    assert described["config_groups"]["group_2"]["targets"] == sorted(
        O_PROJ.format(n) for n in range(78)
    )
    assert quantization["quant_algo"] == "MIXED_PRECISION"
    assert quantization["exclude_modules"] == before["quant"]["quantization"]["exclude_modules"]
    assert {"provenance.json", "REPORT.md"}.isdisjoint(os.listdir(out))
    assert "tokenizer.json" in os.listdir(out)
    # A mixed output is not a mixed-attention one
    fails = postprocess.run(src, base, model, recipe, FULL, check_only=True)["checks"]["fails"]
    assert fails == [
        (
            "78 of 78 block-FP8 modules are not stored as E4M3 with block scales, or not listed as "
            "FP8_PB_WO, e.g. model.layers.0.self_attn.o_proj"
        )
    ]
    fails = postprocess.run(src, out, model, model.recipes["mixed"], FULL, check_only=True)[
        "checks"
    ]["fails"]
    assert fails == [
        (
            "78 block-scale tensors outside the recipe's groups, e.g. "
            "model.layers.0.self_attn.o_proj.weight_scale_inv"
        )
    ]


def test_block_fp8_is_verified_against_the_source_and_reported(tmp_path, capsys):
    src, base = tiny_glm(tmp_path)
    write_json(
        os.path.join(base, "hf_quant_config.json"),
        {"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {}}},
    )
    model = config.load_all()["glm5"]
    recipe = model.recipes["mixed-attention"]
    modules = model.members(recipe, "fp8_block", GLM_CFG)
    out = str(tmp_path / "out")
    assert block_fp8.convert(base, out, modules)["block_fp8_modules"] == 78
    s, c = st.Checkpoint(Store(), src), st.Checkpoint(Store(), out)
    v = verify.verify(s, c, model, recipe, GLM_CFG, samples=0, full=True)
    assert v["fails"] == []
    assert v["fp8_block"]["modules"] == v["fp8_block"]["compared"] == 78
    assert (v["fp8_block"]["scale_match_min"], v["fp8_block"]["byte_match_min"]) == (1.0, 1.0)
    assert 0.01 < v["fp8_block"]["rel_error_max"] < 0.05
    assert v["nvfp4"]["compared"] == 450
    assert v["unchanged"]["different"] == []

    data = report.build(s, c, model, recipe, GLM_CFG, verification=v)
    assert report.failures(data) == []
    assert data["totals"]["quantized"] == {"nvfp4": 450, "fp8": 9, "fp8_block": 78}
    group = next(g for g in data["by_role"] if g["role"] == "Attention output projections")
    # 78 of them: the MTP layer's is in the MTP group, and stays BF16
    assert (group["treatment"], group["tensors_before"], group["tensors_after"]) == (
        "Block FP8",
        78,
        156,
    )
    # 8 bits per weight, and four float32 scales for 26,000 weights
    assert group["bits_per_param"] == pytest.approx(8 + 4 * 32 / 26000)
    assert next(g for g in data["by_role"] if g["role"] == "Attention")["treatment"] == "unchanged"
    markdown = report.markdown(data)
    assert "78 modules Block FP8" in markdown
    assert "quantized to Block FP8" in markdown
    assert "added: block scale, one per 128x128 weights (float32)" in markdown
    assert "| Block FP8 modules " in markdown
    page = report.render_html(data)
    assert 'BF16</span> &rarr; <span class="tag quant">Block FP8</span>' in page
    assert "Block FP8 modules" in page

    # One stored byte of one module, then one block scale of another: both are found
    flip_bit(c, O_PROJ.format(3) + ".weight")
    fails = verify.verify(s, c, model, recipe, GLM_CFG, samples=0)["fails"]
    assert len(fails) == 1
    assert "fp8_block: byte match below 100.0000% in 1 of 78 compared" in fails[0]
    flip_bit(c, O_PROJ.format(3) + ".weight")
    flip_bit(c, O_PROJ.format(60) + ".weight_scale_inv", at=1)
    fails = verify.verify(s, c, model, recipe, GLM_CFG, samples=0)["fails"]
    assert any("fp8_block: scale match below" in fail for fail in fails)
    # The base, which has no block FP8, is reported as the output of another recipe
    assert cli.main(["report", "--src", src, "--ckpt", base, "--recipe", "mixed-attention"]) == 1
    assert "fp8_block: the output does not hold what this recipe writes" in capsys.readouterr().out
