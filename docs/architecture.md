# How ptqkit is built

For people who change the code. Users start at [usage.md](usage.md).

- [The idea](#the-idea)
- [The package](#the-package)
- [Layers](#layers)
- [A run](#a-run)
- [Rules the code keeps](#rules-the-code-keeps)
- [Adding an engine](#adding-an-engine)
- [Adding a scheme](#adding-a-scheme)
- [Tests that pin the bytes](#tests-that-pin-the-bytes)

## The idea

Three things vary between quantizations, and each has one place:

| What varies                          | Where it lives                                   | Adding one is                 |
| ------------------------------------ | ------------------------------------------------ | ----------------------------- |
| The model: names, layers, recipes    | A YAML file ([models.md](models.md))             | A file. No code.              |
| The way of quantizing                | An engine (`ptqkit/engines/<name>/`)             | A class with three methods.   |
| The storage format of the weights    | A scheme (`config/schemes.py`, `verification/`)  | A table entry and one check.  |

Everything else is shared: planning, storage, verification, the report, publishing.

## The package

One folder per responsibility. Each folder's `__init__.py` says what it is for and exports what other folders
may use.

```text
src/ptqkit/
├── cli/             the ptq command
│   ├── main.py          parse, run the command, turn errors into exit codes
│   ├── parser.py        the arguments of every command
│   └── commands.py      one function per command
├── mcp_server/      the same operations as MCP tools, on stdio
│   ├── tools.py         list_models, doctor, report, smoke
│   ├── runs.py          run_start, run_status: a run in the background
│   └── server.py        serve the tools
├── pipeline/        what the commands do
│   ├── options.py       RunOptions and the results
│   ├── preflight.py     the source, the plan, the config's fit: before anything starts
│   ├── run.py           plan, fetch, quantize, verify, report, publish
│   ├── inspection.py    the report of an output that exists
│   └── smoke.py         three requests to a served checkpoint
├── report/          the before/after report
│   ├── data.py          the report as data (report.json)
│   ├── markdown.py      REPORT.md
│   └── html/            REPORT.html: elements, charts, sections, page, report.css
├── verification/    the bit-wise check of an output against its source
│   ├── verify.py        unchanged tensors byte for byte; quantized tensors re-derived
│   └── rederive.py      the re-derivation of each scheme
├── config/          model configs
│   ├── model.py         Model, Recipe and what they are made of
│   ├── loader.py        load, validate, find the config for a checkpoint
│   ├── schemes.py       what each scheme leaves in a checkpoint, and its thresholds
│   ├── models/          the configs shipped with ptqkit
│   └── recipes/         the ModelOpt recipe files those configs name
├── engines/         ways of quantizing
│   ├── base.py          the Engine interface
│   ├── weight_only/     e2m1, mxfp4 and nvfp4 (the rules), formats, convert (a checkpoint through one), engine
│   └── modelopt/        engine, hf_ptq, postprocess, block_fp8, process, and three torch scripts
├── checkpoint/      safetensors as raw bytes: layout, dtypes, reader, writer
├── storage/         local paths, s3:// and hf:// behind one Store: base, local, s3, huggingface, store
├── hardware/        the machine and the plan: machine, plan
├── errors.py        every error ptqkit raises on purpose
└── logs.py          logging setup for the command line
```

## Layers

A folder may import from the folders below it, never from the ones above. Folders on the same line do not
import each other.

```text
cli   mcp_server
pipeline
report   verification
config
engines
checkpoint   storage   hardware
errors   logs
```

`make imports` checks this with import-linter, so the structure cannot erode unnoticed. The contract is in
`pyproject.toml` under `[tool.importlinter]`.

Two things follow from the layers:

- Imports are absolute (`from ptqkit.checkpoint import Checkpoint`). Relative imports are rejected by the linter.
- The `ptq` process never imports torch. The steps that need it (`engines/modelopt/dequant_fp8.py`,
  `derive_scales.py`, `cuda_div_semantics.py`) run as child processes, so `doctor`, `report`, the weight-only engine
  and most tests work without torch.

## A run

```text
ptq run
  |
  v
pipeline.preflight.check ----> Source (model config, format, size)
  |                            Plan   (engine.plan: device, workers, RAM, disk)
  |                            group fit (does the config describe the checkpoint?)
  v
pipeline.run.run
  |-- which outputs are complete already?                          storage
  |-- download the source and the calibration data                 storage
  |-- engine.prepare(ctx)        -> the BF16 directory             engines/<name>
  |-- for each recipe:
  |     engine.quantize(ctx, recipe, out_dir) -> checks            engines/<name>
  |     verification.verify(source, output)   -> verification      verification
  |     report.build / markdown / render_html -> REPORT.md, .html  report
  |     provenance.json   (only if everything passed)
  |     upload, provenance.json last                               storage
  v
RunResult
```

`ptq report` is `pipeline.inspection.inspect_output`: the verify and report steps on an output that exists.

## Rules the code keeps

| Rule                                                                 | Why                                                                             |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `provenance.json` is written and uploaded last.                      | Its presence is the only sign that an output is complete.                       |
| An output folder with files and no `provenance.json` is never touched. | It may be someone's upload in progress. A person decides.                     |
| An output that fails a check or the verification is not uploaded.    | A bad checkpoint must not look like a good one.                                 |
| Checks that take seconds run before work that takes hours.           | A config that does not fit the checkpoint fails in `preflight`, not after calibration. |
| Library code raises `PtqError` subclasses and logs. It does not print or exit. | The command line decides exit codes; a program that imports ptqkit decides for itself. |
| Thresholds and sizing factors are named constants with their source. | Each number in a plan or a check can be traced to a measurement.                |
| Quantization arithmetic is covered by a byte-for-byte test.          | See [Tests that pin the bytes](#tests-that-pin-the-bytes).                      |

## Adding an engine

1. Create `src/ptqkit/engines/<name>/engine.py` with a subclass of `Engine` (`engines/base.py`):

   | Member                              | What it does                                                                     |
   | ----------------------------------- | -------------------------------------------------------------------------------- |
   | `name`, `schemes`, `weight_suffix`  | Its name, the schemes its recipes may use, `".weight"` if groups name modules.   |
   | `plan(hardware, request)`           | Returns a `Plan`. Put what is short in `errors`. Use `hardware.with_disk_check`. |
   | `prepare(ctx)`                      | Optional. Returns the BF16 directory the quantizer reads.                        |
   | `quantize(ctx, recipe, out_dir)`    | Writes the output. Returns the provenance fields; `"checks"` holds `{"fails": [...]}`. |
   | `validate_recipe(recipe)`           | Optional. Raise `ValueError` for a recipe the engine cannot run.                 |
   | `check_output(...)`                 | Optional. Structure checks of an existing output, for `ptq report`.              |

2. Register it in `src/ptqkit/engines/__init__.py`: one line in `_ENGINES`.
3. If it writes a new storage format, add the scheme (next section).
4. Add a model config that uses it, and tests: the arithmetic against reference bytes, and a run on a toy
   checkpoint (`tests/test_engine_weight_only.py` is the pattern).

Keep heavy imports out of the engine module's top level if the engine needs torch: run those steps as child
processes, as the ModelOpt engine does.

## Adding a scheme

1. Add a `Scheme` to `config/schemes.py`: its summary, whether groups name modules or tensors, the scale tensors
   it adds, the match threshold and the error bound.
2. Add its re-derivation to `verification/rederive.py` (a function like `nvfp4_module`) and a branch in
   `measure()`.
3. Add the scheme name to the engine's `schemes`.

The report needs no change, in Markdown or in HTML: both read the table.

For the weight-only engine, a scheme is also a `WeightFormat` in `engines/weight_only/formats.py`: the rule
(a `quantize` function for one expert's matrix, in its own module next to `mxfp4.py` and `nvfp4.py`) and the
scale tensors it writes. The conversion, the structure check and the engine read that entry. `nvfp4_fused` was
added this way.

A scheme describes a layout as well as a number format. `nvfp4` (what ModelOpt exports: one module per expert,
with an activation scale) and `nvfp4_fused` (the weight-only engine: one tensor for all experts of a layer)
hold the same kind of numbers and are two schemes. Reports show both as NVFP4.

## Tests that pin the bytes

| Test                                                         | What it pins                                                              |
| ------------------------------------------------------------ | ------------------------------------------------------------------------- |
| `test_engine_weight_only.py::test_reproduces_amazons_release_bytes` | The MXFP4 rule, against a slice of `Amazon-FMR/Ergo`.              |
| `test_engine_weight_only.py::test_nvfp4_reproduces_modelopts_bytes` | The NVFP4 rule, against ModelOpt's bytes for the same slice.       |
| `test_engine_modelopt.py::test_postprocess_matches_...`      | The postprocess, against the reference script (`tests/legacy/`).          |
| `test_engine_modelopt.py::test_dequant_fp8_...`              | FP8 to BF16, against a numpy implementation.                              |
| `test_engine_modelopt.py::test_cuda_division_semantics_on_cpu` | The CPU division patch.                                                 |
| `test_engine_modelopt.py::test_block_fp8_reproduces_sglangs_load_time_conversion` | The block-FP8 rule, against the torch code of SGLang's conversion. |
| `tests/e2e/run_tiny_glm.sh` + `compare_outputs.py`           | Every GLM recipe end to end in the image; two runs are compared byte for byte. |

A change to quantization code is done when these still pass. The end-to-end comparison needs the image and is
described in [CONTRIBUTING.md](../CONTRIBUTING.md).
