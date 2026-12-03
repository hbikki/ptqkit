"""The command line's contract (exit codes, what goes to stdout and stderr) and the Python API behind it."""

import os
import re
import subprocess
import sys

import pytest

import ptqkit
from conftest import read_json
from ptqkit import cli, hardware, pipeline
from ptqkit.engines.weight_only import convert
from ptqkit.errors import PlanError, PtqError, UsageError, VerificationError
from ptqkit.hardware import GIB, Hardware
from ptqkit.pipeline import RecipeOutcome, RunOptions, preflight

LOG_LINE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ")


def test_python_dash_m_is_the_command():
    done = subprocess.run(
        [sys.executable, "-m", "ptqkit", "--version"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0
    assert done.stdout.strip() == f"ptqkit {ptqkit.__version__}"
    usage = subprocess.run(
        [sys.executable, "-m", "ptqkit"], capture_output=True, text=True, check=False
    )
    assert usage.returncode == 2
    assert "usage: ptq" in usage.stderr


def test_progress_goes_to_stderr_and_results_to_stdout(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert cli.main(["run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4"]) == 0
    captured = capsys.readouterr()
    destination = os.path.join(out, "mxfp4")
    assert captured.out.splitlines() == [
        f"mxfp4: completed -> {destination}",
        f"mxfp4: report {destination}/REPORT.md",
        f"mxfp4: page   {destination}/REPORT.html",
    ]
    assert os.path.isfile(f"{destination}/REPORT.html")
    log = captured.err.splitlines()
    assert log
    assert all(LOG_LINE.match(line) for line in log)
    assert any("Amazon Ergo, source" in line for line in log)
    assert any("plan: device cpu" in line for line in log)

    quiet = str(tmp_path / "quiet")
    assert cli.main(["-q", "run", "--src", tiny_ergo, "--out", quiet, "--recipe", "mxfp4"]) == 0
    assert capsys.readouterr().err == ""


def test_what_cannot_start_exits_2_and_says_why(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    cases = [
        (
            ["run", "--src", tiny_ergo, "--out", out, "--recipe", "mixed"],
            "Amazon Ergo has no recipe ['mixed']",
        ),
        (
            ["run", "--src", str(tmp_path), "--out", out, "--recipe", "mxfp4"],
            "no config.json under",
        ),
        (
            ["run", "--src", "hf://org/model", "--out", out, "--recipe", "mxfp4"],
            "hf:// sources are read-only",
        ),
        (
            ["run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4", "--model", "glm5"],
            "is not a GLM",
        ),
        (
            ["report", "--src", tiny_ergo, "--ckpt", tiny_ergo, "--recipe", "nope"],
            "has no recipe ['nope']",
        ),
        (["list", "--model", str(tmp_path / "missing.yaml")], "no model config file"),
    ]
    for argv, message in cases:
        assert cli.main(argv) == 2, argv
        error = capsys.readouterr().err.strip().splitlines()[-1]
        assert error.startswith("ptq: error: ")
        assert message in error
    assert not os.path.exists(out)


def test_a_run_that_does_not_fit_stops_unless_forced(tiny_ergo, tmp_path, capsys, monkeypatch):
    full_disk = Hardware(cpus=2, ram=8 * GIB, gpus=[], disk_free=0)
    monkeypatch.setattr(hardware, "detect", lambda work_dir=".": full_disk)
    out = str(tmp_path / "out")
    run = ["run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4"]
    assert cli.main(run) == 2
    captured = capsys.readouterr()
    assert "does not fit on this machine (--force runs it anyway)" in captured.err
    assert "the work directory needs about" in captured.err
    assert not os.path.exists(out)
    assert cli.main(["doctor", "--src", tiny_ergo, "--recipe", "mxfp4"]) == 2
    assert "ERROR: the work directory needs about" in capsys.readouterr().out
    with pytest.raises(PlanError):
        pipeline.run(RunOptions(src=tiny_ergo, out=out, recipes=["mxfp4"]))
    assert cli.main([*run, "--force"]) == 0
    assert os.path.isfile(os.path.join(out, "mxfp4", "provenance.json"))


def test_dry_run_prints_the_plan_and_writes_nothing(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert (
        cli.main(["run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4", "--dry-run"]) == 0
    )
    plan = capsys.readouterr().out
    assert plan.startswith("device cpu, ")
    assert "needs about" in plan
    assert not os.path.exists(out)


def test_an_output_that_fails_its_checks_is_not_published(tiny_ergo, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(convert, "check_structure", lambda *args: ["a tensor is wrong"])
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    run = ["run", "--src", tiny_ergo, "--out", out, "--work", work, "--recipe", "mxfp4"]
    assert cli.main(run) == 1
    error = capsys.readouterr().err
    assert "mxfp4: a tensor is wrong" in error
    assert "FAILED its checks or its verification" in error
    assert not os.path.exists(out)  # nothing uploaded
    local = os.path.join(work, "mxfp4")
    assert not os.path.exists(os.path.join(local, "provenance.json"))  # not marked complete
    with open(os.path.join(local, "REPORT.md")) as f:
        assert "## Structure checks\n\n**Result: FAIL**\n\n- a tensor is wrong" in f.read()
    with pytest.raises(VerificationError) as raised:
        pipeline.run(RunOptions(src=tiny_ergo, out=out, work=work, recipes=["mxfp4"]))
    assert raised.value.failures == ["a tensor is wrong"]
    assert raised.value.exit_code == 1


def test_python_api(tiny_ergo, tmp_path):
    """What docs/python-api.md shows."""
    checked = preflight.check(tiny_ergo, ["mxfp4"], work=str(tmp_path))
    assert checked.fits
    assert checked.source.model.name == "ergo"
    assert checked.source.format == "bf16"
    assert checked.plan.device == "cpu"
    assert checked.recipes == ("mxfp4",)
    # the machine alone, without a source
    machine = hardware.detect(str(tmp_path))
    assert machine.cpus >= 1
    assert preflight.describe_hardware(machine).keys() == {"hardware", "notes"}

    out = str(tmp_path / "out")
    options = RunOptions(
        src=tiny_ergo, out=out, recipes=["mxfp4"], verify_samples=0, verify_full=True
    )
    result = pipeline.run(options)
    destination = os.path.join(out, "mxfp4")
    assert result.outcomes == (
        RecipeOutcome("mxfp4", destination, RecipeOutcome.COMPLETED, destination + "/REPORT.md"),
    )
    assert result.outcomes[0].page == destination + "/REPORT.html"
    assert read_json(os.path.join(destination, "provenance.json"))["verify"]["unchanged"]["in_full"]
    assert [o.status for o in pipeline.run(options).outcomes] == [RecipeOutcome.ALREADY_DONE]
    assert pipeline.run(RunOptions(src=tiny_ergo, out=out, recipes=["mxfp4"], dry_run=True)).dry_run

    inspection = pipeline.inspect_output(tiny_ergo, destination, "mxfp4", samples=0)
    assert inspection.passed
    assert inspection.html.startswith("<!doctype html>")
    assert inspection.failures == []
    assert "## By group" in inspection.markdown
    assert inspection.data["checks"] == {"fails": []}
    assert inspection.data["info"]["device"] == "cpu"
    with pytest.raises(UsageError, match="must be the BF16 checkpoint"):
        pipeline.inspect_output(destination, destination, "mxfp4")
    assert issubclass(UsageError, PtqError)
    assert UsageError.exit_code == 2
