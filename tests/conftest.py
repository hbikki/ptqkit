"""Builders of small synthetic checkpoints (random weights, real tensor names) for the tests."""

import json
import os

import numpy as np
import pytest

from ptqkit import checkpoint as st


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


def write_text(path, text):
    with open(path, "w") as f:
        f.write(text)


def flip_bit(ck, tensor, at=5, bit=0x10):
    """Flip one bit of a tensor of a local checkpoint: of byte `at` of its data."""
    info = ck.meta(tensor)
    with open(os.path.join(ck.uri, info.file), "r+b") as file:
        file.seek(info.offset + at)
        byte = file.read(1)
        file.seek(info.offset + at)
        file.write(bytes([byte[0] ^ bit]))


def bf16(rng, *shape, scale=0.02):
    """Random BF16 bits of the given shape, as a uint16 array."""
    return st.bf16_bits((rng.standard_normal(shape) * scale).astype(np.float32)).reshape(shape)


def write_ckpt(d, shards, config, extra_files=None, index=True):
    """shards: {file: {tensor: (dtype, array)}}. Arrays hold storage bits (uint16 for BF16, uint8 for FP8)."""
    os.makedirs(d, exist_ok=True)
    wm, total = {}, 0
    for f, tensors in shards.items():
        entries = [(k, dt, list(a.shape)) for k, (dt, a) in tensors.items()]
        with st.Writer(os.path.join(d, f), entries, metadata={"format": "pt"}) as w:
            for k, (_, a) in tensors.items():
                w.write(k, np.ascontiguousarray(a))
                wm[k] = f
                total += a.nbytes
    if index:
        write_json(os.path.join(d, st.INDEX), {"metadata": {"total_size": total}, "weight_map": wm})
    write_json(os.path.join(d, "config.json"), config)
    for name, text in (extra_files or {}).items():
        write_text(os.path.join(d, name), text)
    return d


ERGO_CFG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "num_hidden_layers": 3,
    "num_dense_blocks": 1,
    "num_experts": 4,
    "hidden_size": 64,
    "moe_intermediate_size": 32,
}


@pytest.fixture
def tiny_ergo(tmp_path):
    """Ergo's layout at toy size: 1 dense layer + 2 MoE layers of 4 experts, experts stored [experts, in, out]."""
    rng = np.random.default_rng(7)
    h, m, e = 64, 32, 4
    shards = {
        "model-00001-of-00004.safetensors": {
            "tok_embeddings.weight": ("F32", rng.standard_normal((50, h)).astype(np.float32)),
            "output.weight": ("BF16", bf16(rng, 50, h)),
            "norm.weight": ("F32", np.ones(h, np.float32)),
        }
    }
    for layer in range(3):
        t = {
            f"layers.{layer}.attention.wqkv.weight": ("BF16", bf16(rng, 80, h)),
            f"layers.{layer}.attention.q_norm.weight": ("F32", np.ones(16, np.float32)),
            f"layers.{layer}.ffn_norm.weight": ("F32", np.ones(h, np.float32)),
        }
        if layer == 0:
            t["layers.0.feed_forward.up.weight"] = ("BF16", bf16(rng, 128, h))
            t["layers.0.feed_forward.down.weight"] = ("BF16", bf16(rng, h, 128))
        else:
            p = f"layers.{layer}.feed_forward."
            t[p + "up_proj"] = ("BF16", bf16(rng, e, h, m))
            t[p + "down_proj"] = ("BF16", bf16(rng, e, m, h))
            t[p + "expert_output_norm.scale"] = ("F32", np.ones((e, h), np.float32))
            t[p + "gate_kernel"] = ("BF16", bf16(rng, h, e))
            t[p + "router_bias"] = ("F32", np.zeros(e, np.float32))
            t[p + "shared_up_proj"] = ("BF16", bf16(rng, h, h))
            t[p + "shared_down_proj"] = ("BF16", bf16(rng, h, h))
        shards[f"model-{layer + 2:05d}-of-00004.safetensors"] = t
    return write_ckpt(
        str(tmp_path / "ergo-bf16"),
        shards,
        ERGO_CFG,
        {"tokenizer.json": "{}", "chat_template.jinja": "x", "LICENSE.md": "license"},
    )


def _e4m3(x):
    import ml_dtypes

    return x.astype(ml_dtypes.float8_e4m3fn)


def nvfp4_reference(w):
    """NVFP4 of a float32 [out, in] weight by the rule ptqkit.verify checks (measured on ModelOpt exports)."""
    s2 = np.float32(np.abs(w).max() / (6 * 448))
    amax = np.abs(w).reshape(w.shape[0], -1, 16).max(-1)
    ws = _e4m3(amax / np.float32(6.0 * float(s2)))
    blk = np.repeat(ws.astype(np.float32), 16, 1) * s2
    y = np.where(blk > 0, w / np.where(blk > 0, blk, 1), 0)
    mag = np.abs(
        np.minimum(np.abs(y), 6)[..., None] - np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    ).argmin(-1)
    code = (mag | ((y < 0) & (mag > 0)) << 3).astype(np.uint8)
    return code[:, 0::2] | (code[:, 1::2] << 4), ws.view(np.uint8), np.array(s2, np.float32)


GLM_CFG = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "num_hidden_layers": 78,
    "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1,
    "n_routed_experts": 2,
    "head_dim": 192,
}


def tiny_glm(tmp_path, cfg=GLM_CFG, seed=3, mixed=True, calibrated=True):
    """(source dir, export dir) of GLM's layout at toy size, the export quantized by `nvfp4_reference` and, with
    `mixed`, FP8 dense MLP: what a finished
    output of the `mixed` recipe looks like to ptqkit.verification and ptqkit.report."""
    rng = np.random.default_rng(seed)
    attention = np.random.default_rng(
        seed + 1000
    )  # its own stream: the other tensors keep their values
    src, out = {}, {}
    for layer in range(79):
        p = f"model.layers.{layer}."
        common = {
            p + "self_attn.q_b_proj.weight": ("BF16", bf16(rng, 8, 16)),
            # 2 x 2 blocks of 128 x 128, the last of each side partial
            p + "self_attn.o_proj.weight": ("BF16", bf16(attention, 130, 200)),
            p + "input_layernorm.weight": ("BF16", bf16(rng, 16)),
        }
        src.update(common)
        out.update(common)
        if layer < 3:
            for proj in ("gate", "up", "down"):
                bits = bf16(rng, 16, 32)
                src[p + f"mlp.{proj}_proj.weight"] = ("BF16", bits)
                if mixed:
                    w = st.f32(bits, "BF16")
                    sc = np.float32(np.abs(w).max() / 448)
                    q = _e4m3(np.clip(st.f32(st.bf16_bits(w / sc), "BF16"), -448, 448)).view(
                        np.uint8
                    )
                    out[p + f"mlp.{proj}_proj.weight"] = ("F8_E4M3", q.reshape(16, 32))
                    out[p + f"mlp.{proj}_proj.weight_scale"] = ("F32", np.array(sc, np.float32))
                    out[p + f"mlp.{proj}_proj.input_scale"] = ("F32", np.array(0.01, np.float32))
                else:
                    out[p + f"mlp.{proj}_proj.weight"] = ("BF16", bits)
            continue
        src[p + "mlp.gate.e_score_correction_bias"] = out[
            p + "mlp.gate.e_score_correction_bias"
        ] = ("F32", rng.standard_normal(2).astype(np.float32))
        for e in range(cfg["n_routed_experts"]):
            for proj in ("gate", "up", "down"):
                name = p + f"mlp.experts.{e}.{proj}_proj"
                bits = bf16(rng, 16, 64)
                src[name + ".weight"] = ("BF16", bits)
                if layer == 78:  # the MTP layer is never quantized
                    out[name + ".weight"] = ("BF16", bits)
                    continue
                packed, ws, s2 = nvfp4_reference(st.f32(bits, "BF16"))
                out[name + ".weight"] = ("U8", packed)
                out[name + ".weight_scale"] = ("F8_E4M3", ws)
                out[name + ".weight_scale_2"] = ("F32", s2)
                out[name + ".input_scale"] = (
                    "F32",
                    np.array(0.001 + 0.0001 * e if calibrated else 1.0, np.float32),
                )
    s = write_ckpt(str(tmp_path / "glm-bf16"), {"model-00001-of-00001.safetensors": src}, cfg)
    o = write_ckpt(str(tmp_path / "glm-nvfp4"), {"model-00001-of-00001.safetensors": out}, cfg)
    return s, o


@pytest.fixture
def s3(monkeypatch):
    moto = pytest.importorskip("moto")
    fake = {
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
        "AWS_DEFAULT_REGION": "us-west-2",
    }
    for k, v in fake.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    with moto.mock_aws():
        import boto3

        boto3.client("s3", region_name="us-west-2").create_bucket(
            Bucket="ptq-test", CreateBucketConfiguration={"LocationConstraint": "us-west-2"}
        )
        yield "s3://ptq-test"
