# Working on ptqkit

[docs/architecture.md](docs/architecture.md) explains how the code is organized. This page is how to change it.

## Set up

```bash
python -m venv .venv && . .venv/bin/activate
make install          # ptqkit in editable mode, with pytest, ruff, mypy, import-linter, pre-commit and build
make hooks            # optional: run the fast checks on every `git commit`
pip install torch     # optional: the FP8-to-BF16 and derive tests are skipped without it
```

Python 3.10 or newer.

## The loop

```bash
make format           # fix and format
make check            # lint + types + layers + tests with coverage: what a change must pass
```

| Task             | Does                                                                                | Time             |
| ---------------- | ----------------------------------------------------------------------------------- | ---------------- |
| `make lint`      | `ruff check` (style, complexity, docstrings, likely bugs) and `ruff format --check` | seconds          |
| `make typecheck` | `mypy` in strict mode on `src/ptqkit`                                               | under a minute   |
| `make imports`   | import-linter: the layers of the package, and no torch in the `ptq` process         | seconds          |
| `make test`      | `pytest`: no GPU, no network, S3 is mocked                                          | under 3 minutes  |
| `make coverage`  | The tests, failing below the coverage threshold                                     | about twice that |
| `make build`     | The wheel and the source distribution, into `dist/` (`uv build` does the same)      | seconds          |
| `make image`     | `docker build -t ptqkit:<version> .`                                                | minutes          |

Every tool is configured in `pyproject.toml`, one section each, with the reason next to each rule that is
switched off.

## Where code goes

`src/ptqkit` has one folder per responsibility; [docs/architecture.md](docs/architecture.md) lists them.

| You are adding                         | It goes in                                                         |
| -------------------------------------- | ------------------------------------------------------------------ |
| A model, or a recipe for one           | `config/models/<name>.yaml`. No code.                              |
| A way of quantizing                    | `engines/<name>/`, registered in `engines/__init__.py`             |
| A storage format of weights            | `config/schemes.py` and `verification/rederive.py`; for the weight-only engine also `engines/weight_only/formats.py` |
| A place checkpoints are read from      | `storage/<name>.py`, a `Backend`                                   |
| A section of the report                | `report/data.py` for the numbers; `report/markdown.py` and `report/html/sections.py` to show them |
| A command or an option                 | `cli/parser.py` and `cli/commands.py`; the work itself in `pipeline/` |
| A tool for agents                      | `mcp_server/tools.py`, listed in `mcp_server/server.py`            |

Tests mirror the folders: `tests/test_<folder>.py`, and `tests/test_engine_<name>.py` per engine.

## End-to-end test in the image

The unit tests do not run ModelOpt. This does: every GLM recipe on a tiny GLM-shaped checkpoint, from a
block-FP8 source, on CPU, with every quantized module and every unchanged byte verified. About 2 minutes with
4 experts per layer, 15 with the real 256.

```bash
docker run --rm [-e EXPERTS=256] -v "$PWD":/src:ro -v <data>:/data --entrypoint bash ptqkit:<version> \
  /src/tests/e2e/run_tiny_glm.sh
```

| `<data>` holds   | Content                                                                                    |
| ---------------- | ------------------------------------------------------------------------------------------ |
| `template/`      | `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` of a GLM-5.x checkpoint |
| `calib/`         | `cnn_dailymail-512.jsonl` and `nemotron-post-training-dataset-v2/`                         |

It writes `<data>/tiny` (the checkpoint) and `<data>/out` (the outputs). To compare two environments or two
versions byte for byte, run it in each and then:

```bash
python tests/e2e/compare_outputs.py <out-a> <out-b>      # prints IDENTICAL or DIFFERENT per recipe
```

Run this comparison for any change to quantization code, the postprocess, or the pinned versions in the
Dockerfile.

## Conventions

| Topic         | Rule                                                                                                 |
| ------------- | ---------------------------------------------------------------------------------------------------- |
| Format        | `ruff format`, 100 columns. Prose in comments and docstrings may run to 115.                         |
| Types         | Every function in `src/` is annotated; `mypy --strict` passes.                                       |
| Imports       | Absolute (`from ptqkit.checkpoint import Checkpoint`). A folder imports only from the layers below it. |
| Functions     | At most five positional parameters; options after them are keyword-only. Complexity at most 12: split a function that the linter calls too complex. |
| Docstrings    | Every module, class and public function says what it is for, in a sentence.                          |
| Errors        | Raise a `ptqkit.errors.PtqError` subclass with a message a person can act on. No `sys.exit` in library code. |
| Output        | Log with `logging.getLogger(__name__)`. Only the `cli` folder and the `python -m` scripts print.     |
| Files         | Open files with `with`. Names of files ptqkit writes are constants in `checkpoint/layout.py`.        |
| Numbers       | A threshold or sizing factor is a named constant with a comment saying where it comes from.          |
| Names         | Whole words. `checkpoint_config` is a checkpoint's `config.json`; a "model config" is the YAML file. A recipe is named for what it does. |
| Comments      | Say why, or what is not obvious from the code. Describe the code as it is, not its history.          |
| Dependencies  | The `ptq` process does not import torch. Steps that need it run as child processes.                  |
| Network       | Nothing listens. The MCP server is stdio only; the image publishes no ports.                         |
| Tests         | A behaviour change comes with a test. Quantization arithmetic is tested against reference bytes.     |
| Exceptions to a rule | `# noqa: <rule>` or `# type: ignore[<code>]` on the line, with the reason next to it. Never a blanket one. |
| Docs          | A new option or message is added to `docs/usage.md`; a new config key to `docs/models.md`.           |

## Releasing a version

1. Set `__version__` in `src/ptqkit/__init__.py`. It is the only place the version is written.
2. Add a section to `CHANGELOG.md`.
3. `make check`, then the end-to-end test and comparison in a freshly built image.
