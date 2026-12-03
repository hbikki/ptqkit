"""Hardware detection, and the plan each engine makes from it."""

import dataclasses
import os

from ptqkit import engines, hardware
from ptqkit.hardware import GIB, Gpu, Hardware, PlanRequest

TIB = 1024 * GIB


def _plan(engine, machine, request, device="auto"):
    return engines.get(engine).plan(machine, dataclasses.replace(request, device=device))


def test_plan_picks_the_device_from_what_fits():
    glm = PlanRequest(source_bytes=int(704 * GIB), source_format="fp8", source_is_remote=True)
    assert glm.bf16_bytes == 2 * glm.source_bytes  # block-FP8 is one byte per weight
    # the size of node GLM-5.3's calibration was measured on
    large_node = Hardware(96, int(2400 * GIB), [], 20 * TIB)
    p = _plan("modelopt", large_node, glm)
    assert (p.device, p.batch_size, p.errors, p.fits) == ("cpu", 32, (), True)
    assert 1500 * GIB < p.need_ram < 1600 * GIB
    assert p.need_disk > (704 + 1408 + 430) * GIB  # the FP8 copy, its BF16 form and one output

    gpus = [Gpu("B300", 192 * GIB)] * 16  # 3 TiB of GPU memory: the 1.4 TiB model fits in 70% of it
    on_gpu = _plan("modelopt", Hardware(96, 512 * GIB, gpus, 20 * TIB), glm)
    assert (on_gpu.device, on_gpu.batch_size) == ("cuda", 0)
    assert "batch auto" in on_gpu.describe()
    # 4 GPUs are not enough: CPU
    small = _plan("modelopt", Hardware(96, int(2400 * GIB), gpus[:4], 20 * TIB), glm)
    assert small.device == "cpu"
    assert any("too small" in n for n in small.notes)

    laptop = _plan("modelopt", Hardware(12, 16 * GIB, [], 100 * GIB), glm)
    assert not laptop.fits
    assert "1549 GiB of RAM" in laptop.errors[0]
    assert "free" in laptop.errors[1]
    assert "ERROR: calibration on CPU needs" in laptop.describe()
    forced = _plan("modelopt", Hardware(96, int(2400 * GIB), [], 20 * TIB), glm, device="cuda")
    assert forced.errors == ("--device cuda, but no GPU is visible",)


def test_plan_for_the_weight_only_engine_needs_little_memory():
    ergo = PlanRequest(
        source_bytes=int(2064 * GIB),
        source_format="bf16",
        source_is_remote=False,
        schemes=frozenset({"mxfp4"}),
    )
    machine = Hardware(96, 256 * GIB, [Gpu("B300", 192 * GIB)], 3 * TIB)
    p = _plan("weight_only", machine, ergo)
    assert (p.device, p.workers, p.errors, p.batch_size) == ("cpu", 96, (), None)
    assert p.need_disk < 700 * GIB
    assert "calibration" not in p.describe()
    # NVFP4 is a little larger: 4.5 bits per expert weight, not 4.25. Without the schemes, the larger is planned.
    nvfp4 = _plan(
        "weight_only", machine, dataclasses.replace(ergo, schemes=frozenset({"nvfp4_fused"}))
    )
    assert p.need_disk < nvfp4.need_disk < 700 * GIB
    unsaid = _plan("weight_only", machine, dataclasses.replace(ergo, schemes=frozenset()))
    assert unsaid.need_disk == nvfp4.need_disk
    # 2 GiB per worker in 80% of RAM
    assert _plan("weight_only", Hardware(12, 16 * GIB, [], 3 * TIB), ergo).workers == 6
    ignored = _plan("weight_only", Hardware(12, 16 * GIB, [], 3 * TIB), ergo, device="cuda")
    assert ignored.device == "cpu"
    assert any("--device cuda is ignored" in n for n in ignored.notes)


def test_detect_honours_container_limits(tmp_path):
    (tmp_path / "cpu.max").write_text("400000 100000\n")
    (tmp_path / "memory.max").write_text(str(8 * GIB) + "\n")
    hw = hardware.detect(str(tmp_path / "not" / "made" / "yet"), cgroup_root=str(tmp_path))
    # measuring does not create the work directory
    assert hw.disk_free > 0
    assert not (tmp_path / "not").exists()
    host_ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    assert hw.cpus == min(4, os.cpu_count())
    assert hw.ram == min(8 * GIB, host_ram)
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert hardware.detect(str(tmp_path), cgroup_root=str(tmp_path)).ram == host_ram
