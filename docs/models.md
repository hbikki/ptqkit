# Model configs: bring your own model

A model is one YAML file. Point at it and run. Nothing in the package changes.

```bash
ptq list   --model ./my-model.yaml                           # does the file load?
ptq doctor --model ./my-model.yaml --src s3://bucket/ckpt/   # does it describe this checkpoint?
ptq run    --model ./my-model.yaml --src s3://bucket/ckpt/ --out s3://bucket/ptq/name/ --recipe mxfp4
```

- [A complete example](#a-complete-example)
- [Where configs are found](#where-configs-are-found)
- [Reference: the model](#reference-the-model)
- [Reference: groups](#reference-groups)
- [Reference: recipes](#reference-recipes)
- [What each engine handles](#what-each-engine-handles)
- [Block FP8 for dense layers](#block-fp8-for-dense-layers)
- [The weight-only formats](#the-weight-only-formats)
- [Checklist for a new model](#checklist-for-a-new-model)

## A complete example

```yaml
name: toymoe
title: Toy MoE
match: { architectures: [ToyMoeForCausalLM] }    # what identifies the family in the checkpoint's config.json
engine: weight_only                              # weight_only (built in) or modelopt
source_formats: [bf16]
groups:                                          # what a recipe may quantize
  experts:
    name: "blocks.{L}.moe.{P}"                   # tensor names (weight_only) or module names (modelopt)
    L: "1..n_blocks-1"                           # ranges may use integer keys of config.json
    P: [w_in, w_out]
recipes:
  mxfp4: { title: "experts to MXFP4", out: mxfp4, mxfp4: [experts] }
roles:                                           # the groups of the report; the first match wins
  - { role: "Experts", match: '\.moe\.w_(in|out)' }
```

The shipped configs are fuller examples: [`glm5.yaml`](../src/ptqkit/config/models/glm5.yaml)
(ModelOpt engine, four recipes) and [`ergo.yaml`](../src/ptqkit/config/models/ergo.yaml) (weight-only engine, two recipes).

## Where configs are found

| Source                                   | How it is used                                                                    |
| ---------------------------------------- | --------------------------------------------------------------------------------- |
| `ptqkit/config/models/*.yaml`            | Shipped with the package. Found from the checkpoint's `config.json`.              |
| Directories in `$PTQ_MODEL_PATH`         | Found the same way. A config there replaces a shipped one of the same `name`.     |
| `--model ./file.yaml`                    | Used directly. It must still match the checkpoint.                                |
| `--model name`                           | Forces one of the known configs by name.                                          |

`$PTQ_MODEL_PATH` holds directories separated like `$PATH`. Files ending in `.yaml` or `.yml` are loaded.

A ModelOpt recipe's `file` is looked up next to the config file first, then among the recipes shipped under
`ptqkit/config/recipes/`.

## Reference: the model

| Key              | Required | Type            | Meaning                                                                                           |
| ---------------- | :------: | --------------- | ------------------------------------------------------------------------------------------------- |
| `name`           |   yes    | string          | Short name. Recorded in `provenance.json`; accepted by `--model`.                                 |
| `title`          |   yes    | string          | Name for people. Shown in logs and reports.                                                       |
| `match`          |   yes    | map             | `config.json` keys and the values they must have. All must be equal for the config to apply.      |
| `engine`         |   yes    | string          | `weight_only` or `modelopt`.                                                                      |
| `source_formats` |   yes    | list            | Formats the engine reads: `bf16`, `fp8`. A checkpoint's format is `quantization_config.quant_method` in its `config.json`, or `bf16` without one. |
| `groups`         |   yes    | map             | Named sets of modules or tensors a recipe may quantize. See below.                                |
| `recipes`        |   yes    | map             | The recipes. See below.                                                                           |
| `roles`          |    no    | list            | Report groups: `{ role, match }`, `match` a regular expression searched in the tensor name. The first match wins; a tensor that matches none is in "Other". |
| `carry`          |    no    | list            | ModelOpt engine. Name prefixes of source tensors the export lacks. They are copied byte for byte. `{key}` is replaced with that `config.json` value. |
| `packed_modules` |    no    | map             | ModelOpt engine. Names the server fuses: `{ gate_up_proj: [gate_proj, up_proj] }`.                 |
| `kv_cache`       |    no    | string          | ModelOpt engine. The `kv_cache_quant_algo` the export must declare.                               |
| `validated`      |    no    | map             | What the recipes were validated against. `notes` is shown to agents by `list_models`.             |
| `serving`        |    no    | string          | How to serve the result. Shown by `ptq list`.                                                     |

## Reference: groups

A group is a name pattern with placeholders, and the values of each placeholder.

```yaml
groups:
  experts:
    name: "model.layers.{L}.mlp.experts.{E}.{P}_proj"
    L: "first_k_dense_replace..num_hidden_layers-1"
    E: "0..n_routed_experts-1"
    P: [gate, up, down]
```

| Placeholder value | Meaning                                                                                               |
| ----------------- | ----------------------------------------------------------------------------------------------------- |
| A list            | Those values.                                                                                         |
| An integer        | That value.                                                                                           |
| `"low..high"`     | Every integer from `low` to `high`, both included.                                                    |

`low` and `high` are integers, integer keys of the checkpoint's `config.json`, or sums and differences of
them: `num_hidden_layers-1`. So one config describes the real model and a tiny test model.

| Engine        | What a group names                                                        |
| ------------- | ------------------------------------------------------------------------- |
| `weight_only` | Tensors. `blocks.1.moe.w_in` is a tensor in the checkpoint.               |
| `modelopt`    | Modules. The weight of `...experts.0.gate_proj` is `...gate_proj.weight`. |

For the ModelOpt engine, call the expert index placeholder `E`. The postprocess uses it to find the fused
expert container the server asks about.

Every name a group expands to must exist in the checkpoint. `ptq doctor` shows the fit, and `ptq run` stops on a
mismatch before any work:

```console
$ ptq doctor --model ./my-model.yaml --src ./ckpt
...
group experts: 6 names, MISMATCH
ERROR: model config: group 'experts': 2 of its 6 names are not in the checkpoint, e.g. blocks.3.moe.w_in
```

## Reference: recipes

```yaml
recipes:
  mixed:
    title: "experts NVFP4 + dense MLP FP8, calibrated"
    out: nvfp4-mixed
    nvfp4: [experts]
    fp8: [dense_mlp]
    file: glm5/mixed.yaml
    quant_algo: MIXED_PRECISION
    calibrated: true
    calib: { datasets: [cnn_dailymail, nemotron-post-training-dataset-v2], samples: [512, 512] }
```

| Key                            | Engine      | Required            | Meaning |
| ------------------------------ | ----------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `title`                        | both        | yes                 | What the recipe does, in one line. Shown by `ptq list` and in the report. |
| `out`                          | both        | yes                 | The output folder name under `--out`. |
| `mxfp4` or `nvfp4_fused`       | weight_only | one of them         | The groups quantized to MXFP4, or to NVFP4 in the same layout. One format per recipe. |
| `nvfp4`, `fp8`                 | modelopt    | at least one        | The groups quantized to NVFP4, and to FP8. |
| `fp8_block`                    | modelopt    | no                  | Groups of dense linears converted to block FP8 from the weights of a finished output. Needs `derive.base`, without `derive.scales`. |
| `file`                         | modelopt    | yes, unless derived | The ModelOpt recipe file that does the quantization. |
| `quant_algo`                   | modelopt    | yes                 | What the export's `hf_quant_config.json` must say: `NVFP4`, `MIXED_PRECISION`. |
| `calibrated`                   | both        | no (`false`)        | Whether activation scales are calibrated. The checks expect 1.0 everywhere when `false`. |
| `calib.datasets`               | modelopt    | yes, unless derived | ModelOpt dataset names. See [the calibration step](usage.md#3-get-the-calibration-data-glm-calibrated-and-mixed-only). |
| `calib.samples`                | modelopt    | yes, unless derived | Samples per dataset, one count per dataset. |
| `calib.seq_len`                | modelopt    | no (512)            | Calibration sequence length. |
| `calib.batch_size`             | modelopt    | no (the plan's)     | Calibration batch size. |
| `derive.base`                  | modelopt    | no                  | Build this recipe from the finished output of the recipe `base` instead of a quantization run. |
| `derive.scales`                | modelopt    | no                  | With `derive.base`: take the expert activation scales of this recipe's finished output. Without it, the recipe's `fp8_block` groups are converted in the base's output. |

The groups a recipe names and the ModelOpt recipe file must agree: the structure checks compare what ModelOpt
quantized with what the groups say, module for module.

An uncalibrated ModelOpt recipe still needs `calib`: `hf_ptq` reads one sample. The `uncalibrated` recipe in
`glm5.yaml` shows it.

Name a recipe for what it does (`uncalibrated`, `mixed`), not with a code: the name is what people type after
`--recipe` and read in the output folder.

A mistake in a config is reported with the file name when the config loads:

```console
$ ptq list --model ./my-model.yaml
ptq: error: ./my-model.yaml: recipe mxfp4 names group 'expert', which is not defined
```

## What each engine handles

A config file is enough when an engine already handles the model's layers.

| Engine        | Handles                                                                                                 |
| ------------- | ------------------------------------------------------------------------------------------------------- |
| `weight_only` | Expert weights stored as one BF16 tensor `[experts, in, out]` (Ergo's layout), with `in` a multiple of 32 for MXFP4 and of 16 for NVFP4. |
| `modelopt`    | Whatever the pinned ModelOpt quantizes: linear layers, and the fused MoE experts it has wrappers for.   |

It is not enough when the quantizer does not know the layer type. ModelOpt has no wrapper for Ergo's transposed,
non-gated experts, for example. That needs code in ModelOpt, not a line here. The weight-only engine does not
run the model, so it needs no wrapper: it quantizes from the weights alone, without activation calibration.

Check the serving side too. A checkpoint is only useful in a format the server loads. Ergo's `mxfp4` recipe
writes the format Amazon publishes, which SGLang's Ergo support loads. Its `nvfp4` recipe writes a layout that
no server loads yet.

## Block FP8 for dense layers

The ModelOpt engine can add one more format to a finished MIXED_PRECISION output: block FP8 for dense linears
the export left in BF16. It works from the weights alone, like the weight-only engine, so it runs in minutes.

| In the output                | Content                                                                    |
| ---------------------------- | -------------------------------------------------------------------------- |
| `<module>.weight`            | F8_E4M3 `[out, in]`                                                        |
| `<module>.weight_scale_inv`  | F32 `[ceil(out/128), ceil(in/128)]`: a weight is the stored value x its block's scale |
| `quantized_layers[<module>]` | `{ "quant_algo": "FP8_PB_WO", "group_size": 128 }`, in `hf_quant_config.json` and `config.json` |

A block's scale is the largest magnitude in it, divided by 448. This is the layout of the block-FP8 Hugging Face
exports of GLM, and the rule is the one SGLang applies when it converts such a layer at load: every byte equals
that conversion's, as a GPU computes it. Activations are not quantized in the checkpoint; the server does that
as it runs.

A recipe asks for it with `fp8_block: [<groups>]` and `derive: { base: <recipe> }`. `mixed-attention` in
`glm5.yaml` is the example, and [usage.md](usage.md#mixed-attention-fp8-gemms-for-the-attention-output-projections)
says which layers are worth it.

## The weight-only formats

Both formats store a group's tensor `<name>`, BF16 `[experts, in, out]` in the source, the same way. Each
expert's matrix is transposed to `[out, in]`, so the weights that share a block scale are a run of inputs of
one output. Every other tensor of the checkpoint is copied byte for byte.

| Tensor in the output | `mxfp4`                                             | `nvfp4_fused`                                   |
| -------------------- | --------------------------------------------------- | ----------------------------------------------- |
| `<name>`             | U8 `[experts, out, in/2]`: two 4-bit codes per byte | The same                                        |
| `<name>_scale`       | U8 `[experts, out, in/32]`: block exponent, E8M0    | F8_E4M3 `[experts, out, in/16]`: block scale    |
| `<name>_scale_2`     | Not written                                         | F32 `[experts]`: one scale per expert           |
| `config.json`        | `quantization_config: { quant_method: mxfp4 }`      | `quantization_config: { quant_method: nvfp4 }`  |

A 4-bit code is E2M1: bit 3 is the sign, bits 0 to 2 select the magnitude 0, 0.5, 1, 1.5, 2, 3, 4 or 6. The
code of an even input is in the low nibble of its byte, the code of the next input in the high nibble.

| Format        | A weight is                                                                    | Bits per weight |
| ------------- | ------------------------------------------------------------------------------ | :-------------: |
| `mxfp4`       | code value x 2^(`<name>_scale` - 127)                                          |      4.25       |
| `nvfp4_fused` | code value x `<name>_scale` x `<name>_scale_2` of its expert                   |       4.5       |

| Format        | Where the rule comes from                                                                              |
| ------------- | ------------------------------------------------------------------------------------------------------ |
| `mxfp4`       | Found by reproducing `Amazon-FMR/Ergo` from `Amazon-FMR/Ergo-bf16`. Every sampled byte matches.        |
| `nvfp4_fused` | NVIDIA ModelOpt's NVFP4 weight quantization as a GPU computes it, applied to each expert's matrix. Every byte matches ModelOpt's on a slice of Ergo's experts. The tensor names and shapes are this package's: no released Ergo NVFP4 checkpoint or loader exists to follow. |

NVFP4 has a finer scale than MXFP4: one per 16 weights that is not limited to powers of two. On layer 1,
expert 0, `down_proj` of the public Ergo checkpoint, the relative error of the dequantized weights is 0.074 for
NVFP4 and 0.121 for MXFP4.

Adding an engine is code: [architecture.md](architecture.md#adding-an-engine).

## Checklist for a new model

1. Write the config. Start from the shipped one that is closest.
2. `ptq list --model ./my-model.yaml`. It must load.
3. `ptq doctor --model ./my-model.yaml --src <checkpoint>`. Every group must say `all in the checkpoint`.
4. Run it on a small or a real checkpoint. Read `REPORT.md`: every tensor kind must be `quantized`, `added` or
   `unchanged`, and both results must be `PASS`.
5. Validate the recipe the way the shipped ones were. Quantize a public BF16 release and compare with the
   vendor's quantized release:

   ```bash
   ptq report --model ./my-model.yaml --src hf://vendor/model-bf16 --ckpt hf://vendor/model --recipe <name>
   ```

6. Serve the output and run `ptq smoke`.
7. To share the config, put it in a directory named in `$PTQ_MODEL_PATH`, or add it to
   `src/ptqkit/config/models/` with a test.
