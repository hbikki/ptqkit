"""The shipped model configs, and finding the config for a checkpoint."""

import os

import pytest

from ptqkit import config, engines
from ptqkit.config import Derivation
from ptqkit.errors import ModelConfigError, UsageError


def test_engines_are_found_by_name():
    assert engines.names() == ("modelopt", "weight_only")
    assert engines.get("weight_only").schemes == ("mxfp4", "nvfp4_fused")
    assert engines.get("weight_only").weight_suffix == ""
    assert engines.get("modelopt").schemes == ("nvfp4", "fp8", "fp8_block")
    assert engines.get("modelopt") is engines.get("modelopt")
    with pytest.raises(KeyError):
        engines.get("magic")


def test_shipped_model_configs():
    models = config.load_all()
    glm, ergo = models["glm5"], models["ergo"]
    real = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "num_hidden_layers": 78,
        "first_k_dense_replace": 3,
        "num_nextn_predict_layers": 1,
        "n_routed_experts": 256,
    }
    assert config.find(real).name == "glm5"
    assert config.find(real, "glm5").name == "glm5"
    experts = glm.expand("experts", real)
    assert len(experts) == 57600
    assert experts[0] == "model.layers.3.mlp.experts.0.gate_proj"
    assert experts[-1] == "model.layers.77.mlp.experts.255.down_proj"
    assert len(glm.expand("dense_mlp", real)) == 9
    assert glm.members(glm.recipes["mixed"], "nvfp4", real) == experts
    assert len(glm.members(glm.recipes["mixed"], "fp8", real)) == 9
    assert glm.members(glm.recipes["uncalibrated"], "fp8", real) == []
    assert glm.weight_name(experts[0]) == experts[0] + ".weight"
    assert glm.carry_prefixes(real) == ["model.layers.78."]
    assert glm.pattern("experts").match(experts[5])["E"] == "1"
    assert glm.role("model.layers.78.mlp.experts.3.up_proj.weight") == "MTP layer 78 (draft head)"
    assert glm.role("model.layers.9.mlp.gate.e_score_correction_bias") == "Router"
    assert glm.role("something.else") == "Other"
    assert [r.derive for r in glm.recipes.values()] == [
        None,
        None,
        None,
        Derivation("uncalibrated", "mixed"),
        Derivation("mixed"),
    ]
    # mixed-attention: what mixed quantizes, and the output projection of every layer but the MTP layer
    attention = glm.recipes["mixed-attention"]
    assert attention.depends_on == ("mixed",)
    assert dict(attention.schemes) == {
        "nvfp4": ("experts",),
        "fp8": ("dense_mlp",),
        "fp8_block": ("attention_out",),
    }
    assert glm.members(attention, "fp8_block", real) == [
        f"model.layers.{layer}.self_attn.o_proj" for layer in range(78)
    ]
    assert glm.role("model.layers.5.self_attn.o_proj.weight") == "Attention output projections"
    assert glm.role("model.layers.5.self_attn.q_b_proj.weight") == "Attention"
    assert glm.recipes["derived"].depends_on == (
        "uncalibrated",
        "mixed",
    )
    assert glm.recipes["mixed"].depends_on == ()
    assert all(os.path.isfile(r.file) for r in glm.recipes.values() if not r.derive)
    calibration = glm.recipes["mixed"].calibration
    assert calibration.datasets == ("cnn_dailymail", "nemotron-post-training-dataset-v2")
    assert (calibration.samples, calibration.seq_len, calibration.batch_size) == (
        (512, 512),
        512,
        None,
    )
    assert glm.recipes["uncalibrated"].calibration.batch_size == 1

    cfg = {"architectures": ["ErgoForCausalLM"], "num_hidden_layers": 64, "num_dense_blocks": 1}
    assert config.find(cfg).name == "ergo"
    assert len(ergo.expand("experts", cfg)) == 126
    assert ergo.expand("experts", cfg)[:2] == [
        "layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.down_proj",
    ]
    assert ergo.weight_name("layers.1.feed_forward.up_proj") == "layers.1.feed_forward.up_proj"
    assert ergo.role("layers.5.feed_forward.shared_up_proj") == "Shared expert"
    assert ergo.role("layers.5.feed_forward.up_proj_scale") == "Routed experts (layers 1-63)"
    assert ergo.role("layers.5.feed_forward.up_proj_scale_2") == "Routed experts (layers 1-63)"
    # One format per recipe: Amazon's release format, and NVFP4 in the same layout
    assert {name: dict(recipe.schemes) for name, recipe in ergo.recipes.items()} == {
        "mxfp4": {"mxfp4": ("experts",)},
        "nvfp4": {"nvfp4_fused": ("experts",)},
    }


def test_unknown_or_mismatched_checkpoints_are_refused():
    with pytest.raises(UsageError, match="0 model configs match"):
        config.find({"architectures": ["LlamaForCausalLM"]})
    with pytest.raises(UsageError, match="unknown model 'nope'"):
        config.find({"architectures": ["LlamaForCausalLM"]}, "nope")
    with pytest.raises(ModelConfigError, match="not a GLM"):
        config.find({"architectures": ["GlmMoeDsaForCausalLM"], "num_hidden_layers": 40}, "glm5")
    with pytest.raises(ModelConfigError, match="n_routed_experts"):
        config.load_all()["glm5"].expand(
            "experts", {"num_hidden_layers": 78, "first_k_dense_replace": 3}
        )
    assert config.source_format({"quantization_config": {"quant_method": "fp8"}}) == "fp8"
    assert config.source_format({}) == "bf16"


def test_group_fit_says_what_a_checkpoint_lacks():
    ergo = config.load_all()["ergo"]
    cfg = {"num_hidden_layers": 3, "num_dense_blocks": 1}
    names = {
        "layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.down_proj",
        "layers.2.feed_forward.up_proj",
    }
    fit = config.group_fit(ergo, cfg, names)["experts"]
    assert (fit.names, fit.missing, fit.example) == (4, 1, "layers.2.feed_forward.down_proj")
    assert not fit.all_present
    assert "1 of its 4 names are not in the checkpoint" in fit.problem("experts")
    broken = config.group_fit(ergo, {"num_hidden_layers": 3}, names)["experts"]
    assert broken.error
    assert "num_dense_blocks" in broken.problem("experts")
    whole = config.group_fit(ergo, cfg, names | {"layers.2.feed_forward.down_proj"})["experts"]
    assert whole.all_present
    assert whole.problem("experts") is None
    assert whole.to_dict() == {"names": 4, "missing": 0, "example": None, "error": None}
