"""The weight-only engine: each format's rule against reference bytes and on its edge cases, and whole runs on a
toy Ergo."""

import json
import os

import numpy as np
import pytest

from conftest import ERGO_CFG, bf16, read_json, write_ckpt
from ptqkit import checkpoint as st
from ptqkit import cli, config, verification
from ptqkit.engines.weight_only import convert, e2m1, formats, mxfp4, nvfp4
from ptqkit.storage import Store, join

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
FIXTURE = os.path.join(FIXTURES, "ergo_layer1_expert0.npz")
# What NVIDIA ModelOpt's NVFP4QTensor.quantize gives for the same weights, with the division a GPU does.
NVFP4_REFERENCE = os.path.join(FIXTURES, "ergo_layer1_expert0_nvfp4.npz")
E4M3_ONE = 0x38  # 1.0 as an E4M3 byte


@pytest.mark.parametrize("proj", ["up_proj", "down_proj"])
def test_reproduces_amazons_release_bytes(proj):
    """48 output rows x 256 inputs of layer 1, expert 0: weights from Amazon-FMR/Ergo-bf16, bytes from
    Amazon-FMR/Ergo. The slice holds ties and blocks whose maximum sits exactly on a scale boundary."""
    d = np.load(FIXTURE)
    packed, scale = mxfp4.quantize(d[proj + "_w"])
    assert np.array_equal(packed, d[proj + "_packed"])
    assert np.array_equal(scale, d[proj + "_scale"])


def test_rounding_scale_and_sign_rules():
    w = np.zeros((1, 64), np.float32)
    #            ties round to the even mantissa:  0   1.0   1.0   2.0  2.0  4.0  4.0     and exact values
    w[0, :12] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.75, -0.2, 3.0, 0.5]
    w[0, 32:36] = [12.0, 12.1, -1e-30, 0.0]  # block 2: max 12.1 needs scale 2^2 (12 would fit 2^1)
    packed, scale = mxfp4.quantize(w)
    code = e2m1.unpack(packed).reshape(-1)
    assert list(scale[0]) == [127, 129]  # 2^0 and 2^2
    # -0.2 rounds to zero: no sign bit
    assert list(code[:12]) == [0, 2, 2, 4, 4, 6, 6, 7, 2 | 8, 0, 5, 1]
    # 12/4 = 3 and 12.1/4 = 3.025 -> 3; tiny negative -> +0
    assert list(code[32:36]) == [5, 5, 0, 0]
    back = mxfp4.dequantize(packed, scale)
    assert list(back[0, :9]) == [0, 1, 1, 2, 2, 4, 4, 6, -1]
    assert list(back[0, 32:34]) == [12, 12]
    edge = np.zeros((1, 32), np.float32)
    edge[0, 0] = 6.0  # exactly 6 * 2^0: stays at 2^0
    assert mxfp4.quantize(edge)[1][0, 0] == 127
    assert mxfp4.quantize(edge * 0)[1][0, 0] == 0
    with pytest.raises(ValueError, match="multiple of 32"):
        mxfp4.quantize(np.zeros((2, 48), np.float32))


@pytest.mark.parametrize("proj", ["up_proj", "down_proj"])
def test_nvfp4_reproduces_modelopts_bytes(proj):
    """The same slice of Amazon-FMR/Ergo-bf16, against the bytes ModelOpt's NVFP4 weight quantization gives
    for it: packed codes, block scales and the matrix scale."""
    weights, reference = np.load(FIXTURE)[proj + "_w"], np.load(NVFP4_REFERENCE)
    packed, block_scale, matrix_scale = nvfp4.quantize(weights)
    assert np.array_equal(packed, reference[proj + "_packed"])
    assert np.array_equal(block_scale, reference[proj + "_scale"])
    assert matrix_scale.tobytes() == reference[proj + "_scale_2"].tobytes()
    assert matrix_scale == nvfp4.matrix_scale(weights)
    # Closer to the weights than MXFP4: a scale per 16 weights that is not a power of two.
    error = np.linalg.norm(nvfp4.dequantize(packed, block_scale, matrix_scale) - weights)
    mxfp4_error = np.linalg.norm(mxfp4.dequantize(*mxfp4.quantize(weights)) - weights)
    assert 0.07 < error / np.linalg.norm(weights) < 0.10
    assert error < 0.85 * mxfp4_error


def test_nvfp4_rounding_scale_and_sign_rules():
    w = np.zeros((1, 48), np.float32)
    # With matrix scale 1 and a block maximum of 6, the block scale is 1.0 and a weight is its own code value.
    #            ties round to the even code:      0   1.0   1.0   2.0  2.0  4.0  4.0     and exact values
    w[0, :12] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.75, -0.2, 3.0, 0.5]
    w[0, 16:19] = [
        3.0,
        -1e-30,
        1.6,
    ]  # block 2: maximum 3, so scale 0.5 and codes of twice the weights
    packed, scale, matrix_scale = nvfp4.quantize(w, np.float32(1))  # block 3 is all zero
    code = e2m1.unpack(packed).reshape(-1)
    assert matrix_scale == 1
    assert list(st.f32(scale, "F8_E4M3")[0]) == [1.0, 0.5, 1.0]
    assert scale[0, 2] == E4M3_ONE
    # -0.2 rounds to zero and keeps its sign bit, unlike MXFP4
    assert list(code[:12]) == [0, 2, 2, 4, 4, 6, 6, 7, 2 | 8, 0 | 8, 5, 1]
    # 3 / 0.5 = 6; a tiny negative is -0; 1.6 / 0.5 = 3.2 -> 3
    assert list(code[16:19]) == [7, 8, 5]
    assert not code[32:].any()
    back = nvfp4.dequantize(packed, scale, matrix_scale)
    assert list(back[0, :9]) == [0, 1, 1, 2, 2, 4, 4, 6, -1]
    assert list(back[0, 16:19]) == [3, 0, 1.5]

    # The matrix scale is max|w| times the float32 reciprocal of 6 * 448: what a GPU computes. For this
    # maximum it is one float32 step away from the division.
    largest = np.float32(33 / 1024)
    matrix = np.array([[largest, 0.01]], np.float32)
    assert nvfp4.matrix_scale(matrix) == largest * (np.float32(1) / np.float32(2688))
    assert nvfp4.matrix_scale(matrix) != largest / np.float32(2688)
    # The largest block of a matrix has block scale 448, the top of E4M3, and its maximum has code 6.
    w = np.full((2, 16), 0.001, np.float32)
    w[0, 3] = -0.02
    packed, scale, matrix_scale = nvfp4.quantize(w)
    assert st.f32(scale, "F8_E4M3")[0, 0] == 448
    assert e2m1.unpack(packed)[0, 3] == 7 | 8
    # A block far below the matrix maximum: its scale stops at 2^-9, the smallest E4M3 value.
    w[1] = 1e-9
    assert st.f32(nvfp4.quantize(w)[1], "F8_E4M3")[1, 0] == 2.0**-9
    # A value above 6 block scales (the block scale was rounded down to E4M3) is stored as 6.
    assert list(nvfp4._codes(np.array([6.2, -7.0, 100.0], np.float32))) == [7, 7 | 8, 7]
    # An all-zero matrix: scale 0, block scales 1.0, zero codes
    packed, scale, matrix_scale = nvfp4.quantize(np.zeros((2, 32), np.float32))
    assert (packed.any(), set(scale.ravel()), matrix_scale) == (False, {E4M3_ONE}, 0)
    assert not nvfp4.dequantize(packed, scale, matrix_scale).any()
    with pytest.raises(ValueError, match="multiple of 16"):
        nvfp4.quantize(np.zeros((2, 24), np.float32))


def _run(*args):
    return cli.main(list(args))


def store_json(store, uri):
    return json.loads(store.read(uri))


def _flip(ck, tensor, at=5, bit=0x10):
    """Flip one bit of a tensor of a local checkpoint: of byte `at` of its data."""
    info = ck.meta(tensor)
    with open(os.path.join(ck.uri, info.file), "r+b") as file:
        file.seek(info.offset + at)
        byte = file.read(1)
        file.seek(info.offset + at)
        file.write(bytes([byte[0] ^ bit]))


def test_run_on_a_toy_ergo_local(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4") == 0
    d = os.path.join(out, "mxfp4")
    src, ck = st.Checkpoint(Store(), tiny_ergo), st.Checkpoint(Store(), d)
    # [experts, out, in/2]
    assert ck.meta("layers.1.feed_forward.up_proj")[:2] == ("U8", [4, 32, 32])
    # [experts, out, in/32]
    assert ck.meta("layers.2.feed_forward.down_proj_scale")[:2] == ("U8", [4, 64, 1])
    assert ck.json("config.json")["quantization_config"] == {"quant_method": "mxfp4"}
    for name in (
        "layers.0.feed_forward.up.weight",
        "layers.1.feed_forward.gate_kernel",
        "tok_embeddings.weight",
    ):
        assert ck.raw(name) == src.raw(name)
        assert ck.meta(name)[:2] == src.meta(name)[:2]
    # expert 2 as [out, in]
    w = st.f32(src.read("layers.1.feed_forward.up_proj"), "BF16").reshape(4, 64, 32)[2].T
    packed = ck.read("layers.1.feed_forward.up_proj").reshape(4, 32, 32)[2]
    scale = ck.read("layers.1.feed_forward.up_proj_scale").reshape(4, 32, 2)[2]
    assert np.array_equal(mxfp4.quantize(np.ascontiguousarray(w))[0], packed)
    assert np.abs(mxfp4.dequantize(packed, scale) - w).max() <= np.abs(w).max() / 4
    prov = read_json(os.path.join(d, "provenance.json"))
    assert prov["verify"]["fails"] == []
    assert prov["verify"]["mxfp4"]["code_match_min"] == 1.0
    assert prov["checks"]["fails"] == []
    assert prov["expert_tensors"] == 4
    assert prov["tool"].startswith("ptqkit ")
    assert prov["engine"] == "weight_only"
    assert prov["device"] == "cpu"
    written = set(os.listdir(d))
    assert {
        "tokenizer.json",
        "chat_template.jinja",
        "LICENSE.md",
        "REPORT.md",
        "REPORT.html",
        "report.json",
    } <= written
    assert not [name for name in written if name.endswith(".part")]
    first = capsys.readouterr()
    assert f"mxfp4: completed -> {d}" in first.out
    assert "checks and verification passed" in first.err
    # nothing to do the second time
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4") == 0
    assert f"mxfp4: done already -> {d}" in capsys.readouterr().out


def test_structure_check_names_what_is_wrong(tiny_ergo, tmp_path):
    out = str(tmp_path / "out")
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4") == 0
    src, ck = st.Checkpoint(Store(), tiny_ergo), st.Checkpoint(Store(), os.path.join(out, "mxfp4"))
    experts = ["layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj"]
    # layer 2's experts were quantized too
    fails = convert.check_structure(ck, src, experts, formats.MXFP4)
    assert len(fails) == 2
    assert "should be unchanged" in fails[0]
    assert "not in the source" in fails[1]
    assert convert.check_structure(src, src, experts, formats.MXFP4)[0].startswith(
        "layers.1.feed_forward.down_proj: want ('U8', [4, 64, 16]), got ('BF16', [4, 32, 64])"
    )


def test_report_catches_a_flipped_byte_and_a_wrong_source(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4") == 0
    d = os.path.join(out, "mxfp4")
    assert (
        _run("report", "--src", tiny_ergo, "--ckpt", d, "--recipe", "mxfp4", "--samples", "0") == 0
    )
    md = capsys.readouterr().out
    assert "## By group" in md
    assert "Routed experts (layers 1-63)" in md
    assert "**Result: PASS**" in md
    ck = st.Checkpoint(Store(), d)
    _flip(ck, "layers.1.attention.wqkv.weight")  # an unchanged tensor
    assert (
        _run(
            "report",
            "--src",
            tiny_ergo,
            "--ckpt",
            d,
            "--recipe",
            "mxfp4",
            "--samples",
            "0",
            "--full",
        )
        == 1
    )
    assert "unchanged tensors are not bit-identical" in capsys.readouterr().out
    _flip(ck, "layers.1.attention.wqkv.weight")  # back
    for e in range(4):  # one FP4 code in every expert of one tensor
        _flip(ck, "layers.2.feed_forward.down_proj", at=e * 64 * 16 + 3)
    assert (
        _run("report", "--src", tiny_ergo, "--ckpt", d, "--recipe", "mxfp4", "--samples", "0") == 1
    )
    assert "not quantized from this source" in capsys.readouterr().out


def test_nvfp4_run_on_a_toy_ergo(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "nvfp4") == 0
    d = os.path.join(out, "nvfp4")
    src, ck = st.Checkpoint(Store(), tiny_ergo), st.Checkpoint(Store(), d)
    # The layout of the MXFP4 output: the codes under the tensor's name, [experts, out, in/2] ...
    assert ck.meta("layers.1.feed_forward.up_proj")[:2] == ("U8", [4, 32, 32])
    # ... with a block scale per 16 inputs, [experts, out, in/16], and a scale per expert
    assert ck.meta("layers.1.feed_forward.up_proj_scale")[:2] == ("F8_E4M3", [4, 32, 4])
    assert ck.meta("layers.1.feed_forward.up_proj_scale_2")[:2] == ("F32", [4])
    assert ck.json("config.json")["quantization_config"] == {"quant_method": "nvfp4"}
    for name in (
        "layers.0.feed_forward.up.weight",
        "layers.1.feed_forward.gate_kernel",
        "tok_embeddings.weight",
    ):
        assert ck.raw(name) == src.raw(name)
        assert ck.meta(name)[:2] == src.meta(name)[:2]
    # Every expert of a tensor is what the rule gives for its matrix, [out, in], with its own scale.
    name = "layers.2.feed_forward.down_proj"
    weights = st.f32(src.read(name), "BF16").reshape(4, 32, 64)
    packed = ck.read(name).reshape(4, 64, 16)
    block_scale = ck.read(name + "_scale").reshape(4, 64, 2)
    expert_scale = ck.read(name + "_scale_2")
    assert len(set(expert_scale)) == 4
    for expert in range(4):
        w = np.ascontiguousarray(weights[expert].T)
        expected = nvfp4.quantize(w)
        assert np.array_equal(expected[0], packed[expert])
        assert np.array_equal(expected[1], block_scale[expert])
        assert expected[2] == expert_scale[expert]
        back = nvfp4.dequantize(packed[expert], block_scale[expert], expert_scale[expert])
        assert np.linalg.norm(back - w) < 0.12 * np.linalg.norm(w)
    prov = read_json(os.path.join(d, "provenance.json"))
    assert prov["verify"]["fails"] == []
    assert prov["verify"]["nvfp4_fused"]["scale_match_min"] == 1.0
    assert prov["verify"]["nvfp4_fused"]["code_match_min"] == 1.0
    assert prov["checks"]["fails"] == []
    assert (prov["engine"], prov["expert_tensors"]) == ("weight_only", 4)
    data = read_json(os.path.join(d, "report.json"))
    assert data["totals"]["quantized"] == {"nvfp4_fused": 4}
    assert data["by_role"][0]["treatment"] == "NVFP4"
    # 4 bits per weight, 8 per 16 weights, and 32 per expert of 2048 weights
    assert data["by_role"][0]["bits_per_param"] == pytest.approx(4.5 + 32 / 2048)
    with open(os.path.join(d, "REPORT.md")) as file:
        markdown = file.read()
    assert "4 tensors NVFP4" in markdown
    assert "quantized to NVFP4" in markdown
    assert "added: expert scale, one per expert (float32)" in markdown
    assert "**Result: PASS**" in markdown
    with open(os.path.join(d, "REPORT.html")) as file:
        page = file.read()
    assert 'BF16</span> &rarr; <span class="tag quant">NVFP4</span>' in page
    assert "NVFP4 tensors" in page
    assert f"nvfp4: completed -> {d}" in capsys.readouterr().out
    # Both formats into one output location: this one is done already
    assert (
        _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4", "--recipe", "nvfp4") == 0
    )
    printed = capsys.readouterr().out
    assert f"mxfp4: completed -> {os.path.join(out, 'mxfp4')}" in printed
    assert f"nvfp4: done already -> {d}" in printed


def test_nvfp4_report_catches_wrong_codes_scales_and_structure(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "nvfp4") == 0
    d = os.path.join(out, "nvfp4")
    report = ["report", "--src", tiny_ergo, "--ckpt", d, "--recipe", "nvfp4", "--samples", "0"]
    assert _run(*report) == 0
    assert "**Result: PASS**" in capsys.readouterr().out
    ck = st.Checkpoint(Store(), d)
    name = "layers.2.feed_forward.down_proj"
    for expert in range(4):  # one FP4 code in every expert of one tensor
        _flip(ck, name, at=expert * 64 * 16 + 3)
    assert _run(*report) == 1
    assert "nvfp4_fused: code match below" in capsys.readouterr().out
    for expert in range(
        4
    ):  # back, and now every expert's scale: half as large again, or two thirds
        _flip(ck, name, at=expert * 64 * 16 + 3)
        _flip(ck, name + "_scale_2", at=expert * 4 + 2, bit=0x40)
    assert _run(*report) == 1
    assert "nvfp4_fused: scale match below" in capsys.readouterr().out
    # An MXFP4 output is not an NVFP4 one, and the other way round
    assert _run("run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4") == 0
    src = st.Checkpoint(Store(), tiny_ergo)
    mxfp4_output = st.Checkpoint(Store(), os.path.join(out, "mxfp4"))
    experts = config.load_all()["ergo"].expand("experts", src.json("config.json"))
    fails = convert.check_structure(mxfp4_output, src, experts, formats.NVFP4)
    assert (
        "layers.1.feed_forward.down_proj_scale: want ('F8_E4M3', [4, 64, 2]), got ('U8'" in fails[0]
    )
    assert any("down_proj_scale_2: want ('F32', [4]), got ('missing',)" in fail for fail in fails)
    assert any("quant_method is mxfp4, want nvfp4" in fail for fail in fails)
    assert _run("report", "--src", tiny_ergo, "--ckpt", mxfp4_output.uri, "--recipe", "nvfp4") == 1
    printed = capsys.readouterr().out
    assert "nvfp4_fused: the output does not hold what this recipe writes" in printed
    assert "quant_method is mxfp4, want nvfp4" in printed
    # Not a quantized checkpoint at all
    assert _run("report", "--src", tiny_ergo, "--ckpt", tiny_ergo, "--recipe", "mxfp4") == 1
    assert "is it the output of another recipe?" in capsys.readouterr().out


@pytest.mark.parametrize("recipe", ["mxfp4", "nvfp4"])
def test_verification_compares_a_run_of_inputs_anywhere_in_a_wide_expert(tmp_path, recipe):
    """An expert with more inputs than the 256 that are compared: the run compared starts at a different
    input each time, so a wrong code far into a row is found."""
    rng = np.random.default_rng(5)
    tensors = {}
    for layer in (1, 2):
        tensors[f"layers.{layer}.feed_forward.up_proj"] = ("BF16", bf16(rng, 2, 512, 8))
        tensors[f"layers.{layer}.feed_forward.down_proj"] = ("BF16", bf16(rng, 2, 32, 16))
    src = write_ckpt(str(tmp_path / "wide"), {"model.safetensors": tensors}, ERGO_CFG)
    out = str(tmp_path / "out")
    assert _run("-q", "run", "--src", src, "--out", out, "--recipe", recipe) == 0
    model = config.load_all()["ergo"]
    source, output = st.Checkpoint(Store(), src), st.Checkpoint(Store(), os.path.join(out, recipe))

    def fails(seed):
        result = verification.verify(
            source, output, model, model.recipes[recipe], ERGO_CFG, samples=0, seed=seed
        )
        return result["fails"]

    seeds = range(12)
    assert not any(fails(seed) for seed in seeds)
    # The code of input 400 of every output of every expert of one tensor, stored [experts, out 8, in/2 256]
    for row in range(2 * 8):
        _flip(output, "layers.1.feed_forward.up_proj", at=row * 256 + 200)
    found = [bool(fails(seed)) for seed in seeds]
    assert any(found)  # by a run of inputs that starts after the first
    assert not all(found)  # and not by one that ends before input 400


def test_run_with_source_and_output_on_s3(tiny_ergo, tmp_path, monkeypatch, capsys):
    moto = pytest.importorskip("moto")
    for k, v in {
        "AWS_ACCESS_KEY_ID": "t",
        "AWS_SECRET_ACCESS_KEY": "t",
        "AWS_DEFAULT_REGION": "us-east-2",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    with moto.mock_aws():
        import boto3

        for b, region in (
            ("src-bucket", "us-east-2"),
            ("out-bucket", "us-west-2"),
        ):  # two regions, no flags
            boto3.client("s3", region_name=region).create_bucket(
                Bucket=b, CreateBucketConfiguration={"LocationConstraint": region}
            )
        store, src, out = Store(), "s3://src-bucket/ckpt/ergo", "s3://out-bucket/ptq/ergo-test"
        store.upload(tiny_ergo, src)
        work = str(tmp_path / "work")
        assert _run("doctor", "--src", src, "--recipe", "mxfp4", "--work", work) == 0
        assert (
            _run(
                "run",
                "--src",
                src,
                "--out",
                out,
                "--recipe",
                "mxfp4",
                "--work",
                work,
                "--stage-inputs",
            )
            == 0
        )
        got = store.list(out)
        assert "mxfp4/provenance.json" in got
        assert "mxfp4/REPORT.md" in got
        assert "mxfp4/REPORT.html" in got
        assert "bf16/_STAGED.json" in got
        assert store_json(store, join(out, "mxfp4/provenance.json"))["source"] == src
        # by range reads
        assert _run("report", "--src", src, "--ckpt", join(out, "mxfp4"), "--recipe", "mxfp4") == 0
        capsys.readouterr()
        assert _run("run", "--src", src, "--out", out, "--recipe", "mxfp4", "--work", work) == 0
        assert "done already" in capsys.readouterr().out
        # an upload that never finished: files but no provenance.json. The run stops and leaves it alone.
        boto3.client("s3", region_name="us-west-2").delete_object(
            Bucket="out-bucket", Key="ptq/ergo-test/mxfp4/provenance.json"
        )
        before = store.list(join(out, "mxfp4"))
        capsys.readouterr()
        assert _run("run", "--src", src, "--out", out, "--recipe", "mxfp4", "--work", work) == 2
        assert "unfinished upload" in capsys.readouterr().err
        assert store.list(join(out, "mxfp4")) == before
