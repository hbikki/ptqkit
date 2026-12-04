"""Bring your own model: a config file outside the package, given by path or found through $PTQ_MODEL_PATH."""

import os

import numpy as np
import pytest

from conftest import bf16, read_json, write_ckpt, write_json, write_text
from ptqkit import checkpoint as st
from ptqkit import cli, config
from ptqkit.errors import ModelConfigError, UsageError
from ptqkit.storage import Store

NVFP4_RECIPE = '  nvfp4: { title: "experts to NVFP4", out: nvfp4, nvfp4_fused: [experts] }\n'

# A model this package has never heard of: other tensor names, another config.json key for the layer count.
TOY = r"""
name: toymoe
title: Toy MoE
match: { architectures: [ToyMoeForCausalLM] }
engine: weight_only
source_formats: [bf16]
groups:
  experts:
    name: "blocks.{L}.moe.{P}"
    L: "1..n_blocks-1"
    P: [w_in, w_out]
recipes:
  mxfp4: { title: "experts to MXFP4", out: mxfp4, mxfp4: [experts] }
{NVFP4_RECIPE}roles:
  - { role: "Experts", match: '\.moe\.w_(in|out)' }
  - { role: "Everything else", match: "." }
""".replace("{NVFP4_RECIPE}", NVFP4_RECIPE)


@pytest.fixture
def toy(tmp_path):
    rng = np.random.default_rng(11)
    t = {
        "embed.weight": ("BF16", bf16(rng, 20, 64)),
        "blocks.0.dense.weight": ("BF16", bf16(rng, 64, 64)),
    }
    for b in (1, 2):
        t[f"blocks.{b}.moe.w_in"] = ("BF16", bf16(rng, 3, 64, 32))
        t[f"blocks.{b}.moe.w_out"] = ("BF16", bf16(rng, 3, 32, 64))
        t[f"blocks.{b}.moe.router.bias"] = ("F32", rng.standard_normal(3).astype(np.float32))
    checkpoint_config = {"architectures": ["ToyMoeForCausalLM"], "n_blocks": 3}
    ckpt = write_ckpt(str(tmp_path / "toy"), {"model.safetensors": t}, checkpoint_config)
    os.makedirs(tmp_path / "configs")
    yaml_path = str(tmp_path / "configs" / "toymoe.yaml")
    write_text(yaml_path, TOY)
    return ckpt, yaml_path


def test_a_config_file_given_by_path_is_all_a_new_model_needs(toy, tmp_path, capsys):
    ckpt, yaml_path = toy
    # unknown without the file: nothing starts
    assert cli.main(["doctor", "--src", ckpt, "--work", str(tmp_path / "w")]) == 2
    assert "ptq: error: 0 model configs match" in capsys.readouterr().err
    assert cli.main(["list", "--model", yaml_path]) == 0
    assert "toymoe: Toy MoE" in capsys.readouterr().out
    assert (
        cli.main(["doctor", "--src", ckpt, "--model", yaml_path, "--work", str(tmp_path / "w")])
        == 0
    )
    assert "group experts: 4 names, all in the checkpoint" in capsys.readouterr().out
    out = str(tmp_path / "out")
    assert (
        cli.main(["run", "--src", ckpt, "--out", out, "--recipe", "mxfp4", "--model", yaml_path])
        == 0
    )
    ck = st.Checkpoint(Store(), os.path.join(out, "mxfp4"))
    assert ck.meta("blocks.2.moe.w_in")[:2] == ("U8", [3, 32, 32])
    assert ck.meta("blocks.2.moe.w_in_scale").shape == [3, 32, 2]
    assert ck.meta("blocks.0.dense.weight").dtype == "BF16"
    assert read_json(out + "/mxfp4/provenance.json")["model"] == "toymoe"
    capsys.readouterr()
    report = ["report", "--src", ckpt, "--ckpt", out + "/mxfp4", "--recipe", "mxfp4"]
    assert cli.main([*report, "--model", yaml_path]) == 0
    md = capsys.readouterr().out
    assert "| Experts " in md
    assert "| Everything else " in md
    assert "**Result: PASS**" in md
    # the other format of the weight-only engine, for the same model
    run = ["run", "--src", ckpt, "--out", out, "--recipe", "nvfp4", "--model", yaml_path]
    assert cli.main(run) == 0
    ck = st.Checkpoint(Store(), os.path.join(out, "nvfp4"))
    assert ck.meta("blocks.2.moe.w_in")[:2] == ("U8", [3, 32, 32])
    assert ck.meta("blocks.2.moe.w_in_scale")[:2] == ("F8_E4M3", [3, 32, 4])
    assert ck.meta("blocks.2.moe.w_in_scale_2")[:2] == ("F32", [3])
    assert read_json(out + "/nvfp4/provenance.json")["verify"]["fails"] == []


def test_configs_on_the_model_path_are_found_from_the_checkpoint(
    toy, tmp_path, monkeypatch, capsys
):
    ckpt, yaml_path = toy
    monkeypatch.setenv("PTQ_MODEL_PATH", os.path.dirname(yaml_path))
    assert set(config.load_all()) == {"ergo", "glm5", "toymoe"}
    # no --model
    assert (
        cli.main(["run", "--src", ckpt, "--out", str(tmp_path / "out"), "--recipe", "mxfp4"]) == 0
    )
    assert "Toy MoE" in capsys.readouterr().err


def test_a_config_that_does_not_fit_the_checkpoint_stops_before_any_work(toy, tmp_path, capsys):
    ckpt, yaml_path = toy
    cfg = os.path.join(ckpt, "config.json")
    # the config now names block 3
    write_json(cfg, {"architectures": ["ToyMoeForCausalLM"], "n_blocks": 4})
    out = str(tmp_path / "out")
    run = ["run", "--src", ckpt, "--out", out, "--recipe", "mxfp4", "--model", yaml_path]
    assert cli.main(run) == 2
    text = capsys.readouterr().err
    assert "the model config does not describe this checkpoint (Toy MoE)" in text
    assert "2 of its 6 names are not in the checkpoint, e.g. blocks.3.moe.w_in" in text
    assert not os.path.exists(out)
    # the key the range refers to is gone
    write_json(cfg, {"architectures": ["ToyMoeForCausalLM"]})
    assert (
        cli.main(["doctor", "--src", ckpt, "--model", yaml_path, "--work", str(tmp_path / "w")])
        == 2
    )
    text = capsys.readouterr().out
    assert "group 'experts': 'n_blocks' in 'n_blocks-1' is not an integer in config.json" in text


def test_config_mistakes_are_reported_with_the_file_name(tmp_path):
    def load(text):
        p = str(tmp_path / "m.yaml")
        write_text(p, text)
        return config.load(p)

    with pytest.raises(ValueError, match="needs the keys"):
        load("name: x\n")
    with pytest.raises(ModelConfigError, match=r"m\.yaml: not valid YAML"):
        load("name: [x\n")
    with pytest.raises(ModelConfigError, match="recipe mxfp4 has unknown keys \\['outt'\\]"):
        load(TOY.replace("out: mxfp4", "outt: mxfp4"))
    with pytest.raises(ModelConfigError, match="recipe mxfp4 needs `out`"):
        load(TOY.replace("out: mxfp4, ", ""))
    with pytest.raises(
        ModelConfigError, match="uses `derive`, which the weight_only engine does not have"
    ):
        load(
            TOY.replace(
                "mxfp4: [experts] }", "mxfp4: [experts], derive: { base: mxfp4, scales: mxfp4 } }"
            )
        )
    with pytest.raises(ModelConfigError, match="writes one format per output"):
        load(TOY.replace("mxfp4: [experts] }", "mxfp4: [experts], nvfp4_fused: [experts] }"))
    with pytest.raises(ModelConfigError, match="group 'experts' needs `name`"):
        load(TOY.replace('name: "blocks.{L}.moe.{P}"', 'names: "blocks.{L}.moe.{P}"'))
    with pytest.raises(ValueError, match="names group 'nope'"):
        load(TOY.replace("mxfp4: [experts]", "mxfp4: [nope]"))
    with pytest.raises(ValueError, match="must quantize something with mxfp4"):
        load(TOY.replace("mxfp4: [experts] }", "nvfp4: [experts] }"))
    with pytest.raises(ValueError, match="engine 'magic'"):
        load(TOY.replace("engine: weight_only", "engine: magic"))
    with pytest.raises(UsageError, match="no model config file"):
        config.find({}, str(tmp_path / "missing.yaml"))
    with pytest.raises(UsageError, match="no model config file"):
        config.load(str(tmp_path / "missing.yaml"))
    # ModelOpt engine: the recipe file sits next to the config file
    calib = "calib: { datasets: [cnn_dailymail], samples: [8] }"
    mo = (TOY.replace("engine: weight_only", "engine: modelopt").replace(NVFP4_RECIPE, "")).replace(
        'mxfp4: { title: "experts to MXFP4", out: mxfp4, mxfp4: [experts] }',
        'q: { title: "t", out: nvfp4, file: my-recipe.yaml, quant_algo: NVFP4, nvfp4: [experts], '
        + calib
        + " }",
    )
    with pytest.raises(ValueError, match="needs `file`, a ModelOpt recipe next to the config file"):
        load(mo)
    write_text(tmp_path / "my-recipe.yaml", "quantize: {}\n")
    assert load(mo).recipes["q"].file == str(tmp_path / "my-recipe.yaml")

    # Block FP8 is made from a finished output: it needs a base, and a derivation needs something to do
    def with_recipe(recipe):
        return mo.replace(
            "\nroles:", f"\n  r: {{ title: t, out: r, nvfp4: [experts], {recipe} }}\nroles:"
        )

    with pytest.raises(ValueError, match="made from a finished output"):
        load(with_recipe("fp8_block: [experts]"))
    with pytest.raises(ValueError, match="needs either `scales`"):
        load(with_recipe("derive: { base: q }"))
    with pytest.raises(ValueError, match="needs either `scales`"):
        load(with_recipe("fp8_block: [experts], derive: { base: q, scales: q }"))
    with pytest.raises(ModelConfigError, match="derives from recipes that are not defined"):
        load(with_recipe("fp8_block: [experts], derive: { base: nope }"))
    assert load(with_recipe("fp8_block: [experts], derive: { base: q }")).recipes[
        "r"
    ].depends_on == ("q",)
    with pytest.raises(ModelConfigError, match="recipe q needs `calib`"):
        load(mo.replace(", " + calib, ""))
    with pytest.raises(ModelConfigError, match="one `samples` count per dataset"):
        load(mo.replace("samples: [8]", "samples: [8, 8]"))
    shipped = config.load_all()["glm5"].recipes["mixed"].file
    assert shipped.endswith("ptqkit/config/recipes/glm5/mixed.yaml")


def test_an_unreadable_model_path_directory_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv("PTQ_MODEL_PATH", str(tmp_path / "missing"))
    with pytest.raises(UsageError, match=r"cannot read the model config directory .*missing"):
        config.load_all()
