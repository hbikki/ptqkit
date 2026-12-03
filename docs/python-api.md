# Using ptqkit from Python

The `ptq` command is a thin layer over these functions. Use them when a quantization is one step of a larger
program.

| You want to                        | Call                                                  | It returns      |
| ---------------------------------- | ----------------------------------------------------- | --------------- |
| See what this machine has          | `ptqkit.hardware.detect(work_dir)`                    | `Hardware`      |
| Plan a run (`ptq doctor --src`)    | `ptqkit.pipeline.preflight.check(src, recipes, ...)`  | `Preflight`     |
| Run (`ptq run`)                    | `ptqkit.pipeline.run(RunOptions(...))`                | `RunResult`     |
| Report on an output (`ptq report`) | `ptqkit.pipeline.inspect_output(src, ckpt, recipe)`   | `Inspection`    |
| Smoke-test a server (`ptq smoke`)  | `ptqkit.pipeline.smoke.run(url, model)`               | a dict          |
| List the models                    | `ptqkit.config.load_all()`                            | `{name: Model}` |

Arguments after the ones shown are options and are passed by name: `check(src, recipes, work="/scratch")`,
`inspect_output(src, ckpt, recipe, samples=64)`.

## Plan, run, report

```python
from ptqkit.errors import PtqError, VerificationError
from ptqkit.pipeline import RunOptions, inspect_output, preflight, run

checked = preflight.check("s3://bucket/ckpt/", ["mixed"], work="/scratch")
print(checked.plan.describe())
if not checked.fits:
    raise SystemExit("\n".join([*checked.plan.errors, *checked.config_errors]))

options = RunOptions(
    src="s3://bucket/ckpt/",
    out="s3://bucket/ptq/name/",
    recipes=["mixed"],
    calib="s3://bucket/ptq/calib/",
    work="/scratch",
    stage_inputs=True,
)
try:
    result = run(options)
except VerificationError as error:
    print("not published:", error.failures)
    raise
except PtqError as error:  # everything else ptqkit raises on purpose
    raise SystemExit(f"{error} (exit code {error.exit_code})")

for outcome in result.outcomes:
    print(outcome.recipe, outcome.status, outcome.destination, outcome.report)

inspection = inspect_output(
    "s3://bucket/ptq/name/bf16", "s3://bucket/ptq/name/nvfp4-mixed", "mixed"
)
assert inspection.passed, inspection.failures
print(inspection.markdown)
with open("report.html", "w") as file:  # the same report as a page for the browser
    file.write(inspection.html)
```

`RunOptions` has one field per `ptq run` option, with the same defaults. Its docstring lists them.

## Results

| Type            | Fields and properties                                                                          |
| --------------- | ---------------------------------------------------------------------------------------------- |
| `Hardware`      | `cpus`, `ram`, `gpus`, `disk_free`, `notes`, `describe()`                                      |
| `Plan`          | `device`, `batch_size`, `workers`, `need_ram`, `need_disk`, `notes`, `errors`, `fits`, `describe()` |
| `Preflight`     | `hardware`, `source`, `recipes`, `plan`, `group_fit`, `config_errors`, `fits`, `to_dict()`      |
| `RunResult`     | `preflight`, `outcomes`, `dry_run`                                                             |
| `RecipeOutcome` | `recipe`, `destination`, `status` (`"completed"` or `"done already"`), `report`                 |
| `Inspection`    | `data` (what `report.json` holds), `markdown`, `html`, `failures`, `passed`                    |

Sizes are in bytes.

## Errors

Every error ptqkit raises on purpose is a `ptqkit.errors.PtqError`. `exit_code` is what the `ptq` command exits
with for it.

| Error                 | `exit_code` | Raised when                                                                    |
| --------------------- | :---------: | ------------------------------------------------------------------------------ |
| `UsageError`          |      2      | The request cannot be run as given: an unknown recipe, not a checkpoint.       |
| `ModelConfigError`    |      2      | A model config is invalid, or does not describe the checkpoint. Also a `ValueError`. |
| `PlanError`           |      2      | The run does not fit on this machine.                                          |
| `OutputConflictError` |      2      | The output location holds files of an unfinished run.                          |
| `EngineError`         |      1      | A quantization step failed, or the engine's tools are missing.                 |
| `StorageError`        |      1      | A copy to or from storage did not arrive whole.                                |
| `VerificationError`   |      1      | An output failed its checks or its verification. `failures` lists the reasons. |

`ModelConfigError`, `PlanError` and `OutputConflictError` are subclasses of `UsageError`. Errors of the AWS SDK
(`botocore`) are not wrapped.

## Logging

Library code logs to the `"ptqkit"` logger and prints nothing. To see the progress the command line shows:

```python
from ptqkit import logs

logs.configure()  # timestamped lines on stderr; logs.configure(-1) for warnings only
```

Or attach your own handler to `logging.getLogger("ptqkit")`.

## Stability

`ptqkit.pipeline` (with its `preflight` and `smoke` modules), `ptqkit.hardware`, `ptqkit.config`, `ptqkit.logs`
and `ptqkit.errors` are the interface. Import from the package (`from ptqkit.pipeline import run`), not from
the module inside it that holds the name. Names that start with an underscore, and the modules under
`ptqkit.engines`, can change between versions. [CHANGELOG.md](../CHANGELOG.md) records what changed.
