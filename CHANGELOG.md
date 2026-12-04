# Changelog

## 0.2.0

The code was restructured for maintenance: one folder per responsibility, in layers that a check enforces
([docs/architecture.md](docs/architecture.md)). The quantization itself is unchanged: every output file is
byte-identical to what 0.1.0 writes.

### Changed for users

| Change                                                                               | Before                                   |
| ------------------------------------------------------------------------------------ | ---------------------------------------- |
| The progress log goes to stderr. stdout holds only a command's result.               | Both went to stdout.                     |
| `ptq run` prints one result line per recipe on stdout, and the plan for `--dry-run`. | Nothing but the log.                     |
| A request that cannot start exits with 2: unknown recipe, not a checkpoint, an unfinished upload. | Some of these exited with 1. |
| Errors print as `ptq: error: <message>`.                                             | A bare message.                          |
| Log lines start with the UTC time.                                                   | They started with `== ` and the time.    |

### Renamed recipes

The GLM recipes are named for what they do. What each one does is unchanged.

| 0.1.0 | 0.2.0          | Output folder                          |
| ----- | -------------- | -------------------------------------- |
| `c0`  | `uncalibrated` | `nvfp4-uncalibrated/` (was `nvfp4/`)   |
| `c2`  | `calibrated`   | `nvfp4-calibrated/` (was `nvfp4-c2/`)  |
| `c6`  | `mixed`        | `nvfp4-mixed/` (was `nvfp4-c6/`)       |
| `c7`  | `derived`      | `nvfp4-derived/` (was `nvfp4-c7/`)     |

`ptq report` takes an output written under an old folder name as it is: `--ckpt <out>/nvfp4-c6 --recipe mixed`.
`ptq run` looks for finished outputs under the new folder names, so rename the folders of an output location to
have it skip or reuse them.

### Added

- `docs/examples/`: the report pages for the public GLM-5.2, GLM-5.3 and Ergo checkpoints.
- GLM recipe `mixed-attention`: `mixed` with the attention output projections in block FP8, so a server runs
  them as FP8 GEMMs without converting them at load. Made from a finished `mixed` output in minutes. The bytes
  are those of SGLang's load-time conversion; no server has loaded the result yet. `docs/usage.md` has the
  estimate behind the choice of layers.
- Ergo recipe `nvfp4`: the routed experts to NVFP4 from the weights alone, in the layout of Amazon's MXFP4
  release with NVFP4's scales (`<name>_scale` in E4M3 per 16 weights, `<name>_scale_2` per expert). The numbers
  are ModelOpt's NVFP4 weight quantization, byte for byte. No server loads the layout yet:
  `docs/models.md` describes it.
- `REPORT.html`: the report as one self-contained page with the verdict first, charts of where the bytes went
  and of each group's format change (`BF16 → NVFP4`), and the verification results. `ptq run` writes it next to `REPORT.md`;
  `ptq report --html FILE` writes it for an existing output. It has no scripts and loads nothing from the network.
- `ptq report --json FILE` no longer needs `--out`.
- `python -m ptqkit`, `ptq --version`, `ptq -q` and `ptq -v`.
- A Python interface: `ptqkit.pipeline.run(RunOptions(...))`, `inspect_output`, `preflight.check`, and typed
  errors in `ptqkit.errors`. See `docs/python-api.md`.
- `docs/`: a user guide, the model config reference, the Python interface and an architecture note.
- `make check`, what a change must pass: ruff (style, complexity, docstrings, likely bugs), mypy in strict mode,
  import-linter (the layers of the package, and no torch in the `ptq` process) and the tests with a coverage
  threshold. `make hooks` runs the fast ones on every commit. See `CONTRIBUTING.md`.
- The package ships type information (`py.typed`).

### Stricter model configs

A config that would have failed during a run now fails when it loads:

- A recipe with a key ptqkit does not know.
- A ModelOpt recipe without `calib`, or with a different number of `datasets` and `samples`.
- An MXFP4 recipe with `derive`.

### Fixed

- `ptq report` on an MXFP4 output checked the group named `experts` whatever the recipe's groups were called. It
  now checks the recipe's groups.
- `ptq report` with a recipe that did not make the checkpoint in `--ckpt` stopped with a Python traceback. It
  now reports the mismatch as a failed verification.
- `ptq report` failed the FP8 modules of `nvidia/GLM-5.3-NVFP4` against their own source. That release divided
  the weights by the scale rounded to BF16, where ptqkit's exports divide by the scale as stored. The
  verification now accepts both.
- The MCP server left a log file handle open for each run it started.
- The CPU copy of ModelOpt's `hf_ptq.py` was rewritten on every run. It is now left alone when it is up to
  date, so a read-only ModelOpt checkout works after the first run.

### Moved

Code that imports ptqkit modules must follow these moves. The command line is not affected.

| 0.1.0                                    | 0.2.0                                              |
| ---------------------------------------- | -------------------------------------------------- |
| `ptqkit.st`                              | `ptqkit.checkpoint`                                |
| `ptqkit.verify`                          | `ptqkit.verification`                              |
| `ptqkit.smoke`                           | `ptqkit.pipeline.smoke`                            |
| `ptqkit.mxfp4`                           | `ptqkit.engines.weight_only.mxfp4` and `.convert`  |
| `ptqkit.modelopt_engine`                 | `ptqkit.engines.modelopt.engine` and `.hf_ptq`     |
| `ptqkit.postprocess`                     | `ptqkit.engines.modelopt.postprocess`              |
| `ptqkit.dequant_fp8`, `ptqkit.derive_scales` | `ptqkit.engines.modelopt.dequant_fp8`, `.derive_scales` |
| `ptqkit.cuda_div_semantics`              | `ptqkit.engines.modelopt.cuda_div_semantics` (call `install()`) |
| `ptqkit.pipeline.doctor`                 | `ptqkit.pipeline.preflight.check`                  |
| `ptqkit.pipeline.inspect`                | `ptqkit.pipeline.inspect_output`                   |
| `ptqkit.hardware.plan(hw, engine=...)`   | `ptqkit.engines.get(name).plan(hw, PlanRequest(...))` |
| `ptqkit/models/`, `ptqkit/recipes/` (files) | `ptqkit/config/models/`, `ptqkit/config/recipes/` |
| `python -m ptqkit.cli`                   | `python -m ptqkit`                                 |

The engine that was called `mxfp4` is `weight_only`, now that it writes two formats: a model config says
`engine: weight_only`.

`cli`, `config`, `hardware`, `mcp_server`, `pipeline`, `report` and `storage` keep their names and are now
folders. Options of `preflight.check`, `inspect_output` and `report.build` are passed by name.

The build backend is hatchling (it was setuptools). `pip install .` works as before.

## 0.1.0

First version: the MXFP4 and ModelOpt engines, model configs for GLM-5.2 / GLM-5.3 and Amazon Ergo, bit-wise
verification, the before/after report, local and S3 storage, hardware planning, the serving smoke test, the MCP
server and the image.
