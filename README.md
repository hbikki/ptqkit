# ptqkit

Post-training quantization of large MoE language models: one config file per model, one command, local paths or
S3, on CPU or GPU, with the result checked bit-wise against its source before it is published.

It ships recipes for GLM-5.2 / GLM-5.3 and Amazon Ergo. Where the vendor publishes a quantized release, the
recipe is validated against it.

| Model             | Recipes                                          | Engine                        | Validated against                                                                                               |
| ----------------- | ------------------------------------------------ | ----------------------------- | --------------------------------------------------------------------------------------------------------------- |
| GLM-5.2 / GLM-5.3 | `uncalibrated`, `calibrated`, `mixed`, `derived` | NVIDIA ModelOpt (NVFP4, FP8)  | `uncalibrated` reproduces `nvidia/GLM-5.2-NVFP4` byte for byte; `mixed` matches `nvidia/GLM-5.3-NVFP4`'s layout |
| GLM-5.2 / GLM-5.3 | `mixed-attention`                                | block FP8 of `mixed`'s `o_proj` | no release exists. Its bytes are those of SGLang's load-time conversion; not loaded in a server yet            |
| Amazon Ergo       | `mxfp4`                                          | built in (weight-only)        | reproduces `Amazon-FMR/Ergo` from `Amazon-FMR/Ergo-bf16`: every sampled scale byte and FP4 code                 |
| Amazon Ergo       | `nvfp4`                                          | built in (weight-only)        | no release exists. Its numbers are ModelOpt's NVFP4, byte for byte; its layout is not loaded by any server yet  |

## Quick start

```bash
docker build -t ptqkit .        # everything, for GLM. Or: pip install .   (enough for Ergo, doctor and report)

ptq list                                                    # models and recipes
ptq doctor --src s3://bucket/ckpt/ --recipe mixed              # hardware, and whether the run fits
ptq run    --src s3://bucket/ckpt/ --out s3://bucket/ptq/my-model/ --recipe mixed --calib s3://bucket/calib/
ptq report --src s3://bucket/ptq/my-model/bf16 --ckpt s3://bucket/ptq/my-model/nvfp4-mixed --recipe mixed
ptq smoke  --url http://host:8000 --served-model my-model   # after serving it
```

Every path is a local directory or an `s3://` prefix, in any mix. `report` and `doctor` also read
`hf://org/model` straight from Hugging Face. With the image, put `docker run --rm ptqkit` in front of each
command.

## Documentation

| Read                                           | For                                                                                   |
| ---------------------------------------------- | ------------------------------------------------------------------------------------- |
| [docs/usage.md](docs/usage.md)                 | Installing, running by hand step by step, the image, every option, troubleshooting.   |
| [docs/models.md](docs/models.md)               | Quantizing another model: the model config file, key by key.                          |
| [docs/python-api.md](docs/python-api.md)       | Calling ptqkit from Python.                                                           |
| [docs/examples/](docs/examples/README.md)      | Report pages for the public GLM-5.2, GLM-5.3 and Ergo checkpoints.                    |
| [docs/architecture.md](docs/architecture.md)   | How the code is organized; adding an engine.                                          |
| [CONTRIBUTING.md](CONTRIBUTING.md)             | Development setup, tests, conventions.                                                |
| [CHANGELOG.md](CHANGELOG.md)                   | What changed between versions.                                                        |

## What a run does

1. **Plan.** Detects CPUs, RAM, GPUs and free disk (container limits included) and picks the device, batch size
   and worker count. A run that does not fit stops here with the numbers, not hours in.
2. **Quantize** with the model's engine.
3. **Structure checks**: the quantized modules are exactly the recipe's groups, nothing else changed type, scales
   are present and sane.
4. **Bit-wise verification against the source**: unchanged tensors must be bit-identical; quantized tensors are
   re-derived from the source weights and compared with what was written. A checkpoint made from other weights
   fails this, even a fine-tune of the same model.
5. **Report**: `REPORT.html` (a page for the browser), `REPORT.md` and `report.json`. Before and after, by
   group and by tensor kind: counts, shapes, dtypes, sizes, bits per parameter, the added scale tensors, and
   the verification result.
6. **Publish**: upload, `provenance.json` last. An output that fails step 3 or 4 is not uploaded.

`ptq report` runs steps 4 and 5 on any existing output, reading remote checkpoints by byte range, so a
multi-terabyte model is verified from a laptop in minutes. `--html FILE` writes the page.

## For agents

`ptq mcp` serves the same operations over MCP on stdio (no network port): `list_models`, `doctor`, `report`,
`run_start` / `run_status` (a run takes hours, so it starts in the background) and `smoke`. It needs the `mcp`
extra: `pip install '.[mcp]'`. The image has it.

```json
{ "mcpServers": { "ptqkit": { "command": "ptq", "args": ["mcp"] } } }
```

## Status

| Part                                                      | State                                                                                       |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Weight-only engine, MXFP4 (Ergo)                          | Tested: a slice of Amazon's release bytes; a toy checkpoint end to end, local and S3        |
| Weight-only engine, NVFP4 (Ergo)                          | Tested: ModelOpt's NVFP4 bytes for a slice of Ergo's experts; a toy checkpoint end to end. One whole expert of the public checkpoint was quantized: relative error 0.074, against 0.121 for MXFP4 |
| The four GLM recipes (ModelOpt) through `ptq run`         | Tested end to end in the image, on CPU, on a tiny GLM-shaped checkpoint (`tests/e2e/`). All four outputs are byte-identical to those of the reference scripts this package grew out of, run in their own image |
| `mixed-attention` (block FP8 of the attention output projections) | Tested: the rule against the torch code of SGLang's load-time conversion, byte for byte; a toy checkpoint; end to end in the image. Not loaded in SGLang yet, so its speed and quality are not measured |
| Verification and report                                   | Tested on synthetic data; run on the public releases of Ergo, GLM-5.2 and GLM-5.3: pass ([pages](docs/examples/README.md)) |
| Postprocess (ModelOpt exports)                            | Tested: the same output as the reference script in `tests/legacy/`                          |
| Model configs given by path                               | Tested with a model the package does not know                                               |
| Storage, hardware plan, smoke test, MCP                   | Tested (S3 writes against a mock, reads against real S3; MCP with `mcp` 1.x and 2.x)        |
| Image                                                     | Built from this Dockerfile; the test suite passes inside it                                 |
| A full-size GLM run with this image                       | Not run yet. Full-size GLM-5.3 runs were made with the reference scripts, in another image   |
| Full Ergo conversion (2.0 TiB), either format             | Not run; the rules are verified on samples of the public release                            |
| Serving an Ergo NVFP4 output                              | Not possible yet: no server loads the layout. [docs/models.md](docs/models.md#the-weight-only-formats) describes it for whoever writes the loader |
| GPU runs                                                  | Not run from this package; the plan's GPU numbers are estimates                             |
| The Kubernetes Job in the user guide                      | Not run with this image; it has the shape of the Jobs that ran GLM-5.3 at full size         |
