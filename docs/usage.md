# Using ptqkit

This guide is for a person at a terminal. It covers installing ptqkit, running a quantization by hand, reading
the result, and what to do when something stops. Agents use the same operations through `ptq mcp`
([README](../README.md#for-agents)).

- [What you need](#what-you-need)
- [Install](#install)
- [The workflow, step by step](#the-workflow-step-by-step)
- [Worked examples](#worked-examples)
- [Running in the image](#running-in-the-image)
- [Command reference](#command-reference)
- [What a run writes](#what-a-run-writes)
- [Exit codes and output streams](#exit-codes-and-output-streams)
- [Hardware](#hardware)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)
- [Questions](#questions)

## What you need

| Thing                | Detail                                                                                              |
| -------------------- | --------------------------------------------------------------------------------------------------- |
| A source checkpoint  | A Hugging Face checkpoint folder: `config.json` and `.safetensors` shards. Local or `s3://`.         |
| An output location   | A local folder or an `s3://` prefix. One folder per recipe is created under it.                     |
| A work directory     | Local scratch disk. `ptq doctor` says how much.                                                     |
| A machine that fits  | `ptq doctor` says whether it does. See [Hardware](#hardware).                                       |
| Calibration data     | Only for the calibrated GLM recipes (`calibrated`, `mixed`). See [step 3](#3-get-the-calibration-data-glm-calibrated-and-mixed-only). |
| AWS credentials      | Only if a path is on S3. The standard AWS credential chain is used.                                 |

The source format depends on the model:

| Model             | Source format                                       |
| ----------------- | --------------------------------------------------- |
| GLM-5.2 / GLM-5.3 | BF16, or the block-FP8 Hugging Face export          |
| Amazon Ergo       | BF16                                                |

## Install

There are two ways. Pick by what you want to run.

| You want to run                                | `pip install` | pip + ModelOpt setup | The image |
| ---------------------------------------------- | :-----------: | :------------------: | :-------: |
| `ptq list`, `doctor`, `report`, `smoke`        |      yes      |         yes          |    yes    |
| The Ergo recipes `mxfp4`, `nvfp4`              |      yes      |         yes          |    yes    |
| The GLM recipes                                |      no       |         yes          |    yes    |
| `ptq mcp`                                      | with `[mcp]`  |     with `[mcp]`     |    yes    |

### Option A: the image

The image holds ptqkit, the pinned NVIDIA ModelOpt and everything the GLM recipes need. Use it for GLM.

```bash
docker build -t ptqkit:0.2.0 .          # from a checkout of this repository
docker run --rm ptqkit:0.2.0 --version  # ptqkit 0.2.0
docker run --rm ptqkit:0.2.0 list
```

The image's entrypoint is `ptq`, so everything after the image name is a `ptq` command.
[Running in the image](#running-in-the-image) shows how to give it data and credentials.

### Option B: pip

Python 3.10 or newer.

```bash
pip install .            # from a checkout, or: pip install ptqkit-0.2.0-py3-none-any.whl
ptq --version
ptq list
```

This is enough for Ergo's recipes and for `doctor`, `report` and `smoke`. It installs numpy, PyYAML,
ml_dtypes and boto3. It does not install torch.

| Extra                   | Adds                                                                   |
| ----------------------- | ---------------------------------------------------------------------- |
| `pip install '.[mcp]'`  | The MCP server (`ptq mcp`).                                            |
| `pip install 'boto3[crt]'` | S3 uploads carry a CRC64NVME checksum that S3 computes and stores.  |

### Option B, continued: ModelOpt for the GLM recipes

The GLM recipes run NVIDIA ModelOpt's `hf_ptq` script. They need a checkout of ModelOpt at the commit the recipes
were validated with. These are the same steps the Dockerfile runs:

```bash
git clone https://github.com/NVIDIA/Model-Optimizer /opt/Model-Optimizer
git -C /opt/Model-Optimizer checkout ad9ea97a4b03b17c1f3abae4c36c5677eb29be9c
pip install "/opt/Model-Optimizer[hf]" "transformers==5.12.1" safetensors
export MODELOPT_HOME=/opt/Model-Optimizer     # only if you cloned it somewhere else
```

ptqkit writes one file into that checkout, `examples/hf_ptq/hf_ptq_cpu.py`, the first time a recipe runs on CPU.
The checkout must be writable for that first run.

## The workflow, step by step

```text
ptq list  ->  ptq doctor  ->  (calibration data)  ->  ptq run  ->  read REPORT.md  ->  ptq report  ->  ptq smoke
```

### 1. Pick a model and a recipe

```console
$ ptq list
ergo: Amazon Ergo   engine weight_only, sources bf16
    mxfp4    -> mxfp4/       Amazon's release format (Amazon-FMR/Ergo): routed experts MXFP4, everything else unchanged
    nvfp4    -> nvfp4/       Routed experts NVFP4 (weights only), everything else unchanged. No server loads this layout yet
    serve:   mxfp4: SGLang with Ergo support (sgl-project/sglang PR 54467) serves it like Amazon-FMR/Ergo. nvfp4: nothing loads it yet
glm5: GLM-5.2 / GLM-5.3   engine modelopt, sources bf16, fp8
    uncalibrated    -> nvfp4-uncalibrated/    NVIDIA's GLM-5.2 recipe: routed experts NVFP4, activation scales fixed at 1.0 (no calibration)
    calibrated      -> nvfp4-calibrated/      Routed experts NVFP4, activation scales calibrated on cnn_dailymail
    mixed           -> nvfp4-mixed/           NVIDIA's GLM-5.3 recipe: experts NVFP4 + dense MLP FP8, calibrated on cnn_dailymail + Nemotron-v2
    derived         -> nvfp4-derived/         Routed experts NVFP4 with the activation scales of the mixed recipe (no calibration run of its own)
    mixed-attention -> nvfp4-mixed-attention/ mixed, with the attention output projections in block FP8 (made from a finished mixed; no calibration run)
    serve:   SGLang: --quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 (the mixed recipe loads as modelopt_mixed)
```

Each line under a model is a recipe: its name, the folder it writes, and what it does. You do not name the
model in later commands. ptqkit finds it from the checkpoint's `config.json`.

| GLM recipe     | Quantizes                          | Calibration                             | Needs                                       |
| -------------- | ---------------------------------- | --------------------------------------- | ------------------------------------------- |
| `uncalibrated` | Routed experts to NVFP4            | None                                    | Nothing else                                |
| `calibrated`   | Routed experts to NVFP4            | cnn_dailymail                           | Calibration data                            |
| `mixed`        | Experts to NVFP4, dense MLP to FP8 | cnn_dailymail and Nemotron-v2           | Calibration data                            |
| `derived`      | Routed experts to NVFP4            | None of its own: takes `mixed`'s scales | Finished `uncalibrated` and `mixed` outputs |
| `mixed-attention` | What `mixed` does, and the attention output projections to block FP8 | None of its own | A finished `mixed` output |

`mixed` is mixed precision: two formats in one checkpoint. `mixed-attention` adds a third for one kind of
dense layer: see [its example](#mixed-attention-fp8-gemms-for-the-attention-output-projections).

| Ergo recipe | Quantizes                | Calibration | Who loads the output                              |
| ----------- | ------------------------ | ----------- | ------------------------------------------------- |
| `mxfp4`     | Routed experts to MXFP4  | None        | SGLang with Ergo support: it is Amazon's format   |
| `nvfp4`     | Routed experts to NVFP4  | None        | Nothing yet. It needs a loader for its layout     |

Both Ergo recipes work from the weights alone, on CPU. `nvfp4` keeps the layout of `mxfp4` and stores NVFP4's
scales in it: [models.md](models.md#the-weight-only-formats) has the tensors.

### 2. Check the machine and the checkpoint

`ptq doctor` reads the checkpoint's listing and headers only. It takes seconds and works from a laptop, so run
it before you reserve a large machine. This is its output for the public Ergo checkpoint on a 16 GiB laptop:

```console
$ ptq doctor --src hf://Amazon-FMR/Ergo-bf16 --recipe mxfp4 --work /scratch
hardware: 12 CPUs, 16 GiB RAM, GPUs: none, 136 GiB free disk
Amazon Ergo (bf16, 2063.6 GiB), recipes mxfp4
group experts: 126 names, all in the checkpoint
device cpu, 6 workers
needs about 12 GiB RAM and 2817 GiB disk
ERROR: the work directory needs about 2817 GiB; 136 GiB is free
$ echo $?
2
```

| Line                     | Meaning                                                                                       |
| ------------------------ | --------------------------------------------------------------------------------------------- |
| `hardware:`              | What this machine has. Inside a container, the container's CPU and memory limits.             |
| The model line           | The model config that matched, the source format and size, the recipes planned for.            |
| `group ...`              | Each group of the model config: how many names it has, and whether the checkpoint has them all. |
| `device ...`             | The plan: device, workers, calibration batch size.                                            |
| `needs about ...`        | RAM and work-directory disk the run needs.                                                    |
| `note:`                  | Something worth knowing that does not stop the run.                                           |
| `ERROR:`                 | Why the run would not start. Exit code 2.                                                     |

Run `doctor` with the same `--src`, `--recipe`, `--work` and `--device` you will give `ptq run`. Without `--src`
it prints the hardware line only.

### 3. Get the calibration data (GLM `calibrated` and `mixed` only)

`--calib` names a directory, local or `s3://`, that holds the datasets:

| Dataset                                | What ptqkit looks for in the directory                                    |
| -------------------------------------- | ------------------------------------------------------------------------- |
| `cnn_dailymail`                        | A file `cnn_dailymail*.jsonl`, or a folder `cnn_dailymail/`               |
| `nemotron-post-training-dataset-v2`    | A folder `nemotron-post-training-dataset-v2/` (a `_REVISION` file in it records the revision) |

A dataset that is not there is downloaded from the Hugging Face Hub by ModelOpt during the run. Nemotron is a
gated dataset: export `HF_TOKEN` first. `provenance.json` records where each dataset came from, with the file's
SHA-256 or the folder's revision.

Stage the data once and reuse it. A run that finds every dataset locally sets `HF_HUB_OFFLINE=1` and needs no
network for calibration.

### 4. Run

```bash
ptq run --src <source> --out <output> --recipe <name> [--recipe <name> ...] [--calib <dir>] [--work <dir>]
```

This is a complete run on a toy Ergo-shaped checkpoint. The lines with a timestamp are the progress log (on
stderr). The last three lines are the result (on stdout).

```console
$ ptq run --src ckpt --out out --recipe mxfp4
2026-12-02T22:42:41Z Amazon Ergo, source ckpt (bf16, 0.0 GiB), recipes mxfp4
2026-12-02T22:42:41Z hardware: 12 CPUs, 16 GiB RAM, GPUs: none, 134 GiB free disk
2026-12-02T22:42:41Z plan: device cpu, 6 workers
2026-12-02T22:42:41Z plan: needs about 12 GiB RAM and 0 GiB disk
2026-12-02T22:42:41Z mxfp4: MXFP4, 4 expert tensors -> /data/out/mxfp4
2026-12-02T22:42:41Z 4 shards, 0 done already, 6 workers
2026-12-02T22:42:42Z   4/4 shards (model-00004-of-00004.safetensors: 2 tensors quantized)
2026-12-02T22:42:42Z mxfp4: verify against the source, bit-wise
2026-12-02T22:42:42Z mxfp4: checks and verification passed (0.0 min)
2026-12-02T22:42:42Z mxfp4: done -> out/mxfp4  (report: out/mxfp4/REPORT.md)
mxfp4: completed -> out/mxfp4
mxfp4: report out/mxfp4/REPORT.md
mxfp4: page   out/mxfp4/REPORT.html
```

What `ptq run` does, in order:

| Step                    | What happens                                                                                     | If it fails                               |
| ----------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------- |
| Plan                    | The same checks as `ptq doctor`.                                                                 | Exit 2. Nothing is downloaded or written. |
| Fetch                   | A remote source and remote calibration data are downloaded into the work directory.              | Rerun: a download continues.              |
| Prepare                 | GLM with an FP8 source: the weights are dequantized to BF16 in `<work>/bf16`.                    | Rerun.                                    |
| Quantize                | The model's engine writes the output into `<work>/<recipe folder>`.                              | Exit 1. See the log.                      |
| Structure checks        | The quantized modules are exactly the recipe's groups; scales are present and sane.              | Exit 1. Nothing is uploaded.              |
| Bit-wise verification   | Unchanged tensors must equal the source. Quantized tensors are re-derived from the source.       | Exit 1. Nothing is uploaded.              |
| Report                  | `REPORT.html`, `REPORT.md` and `report.json` are written into the output folder.                 |                                           |
| Publish                 | The folder is uploaded to `<out>/<recipe folder>`. `provenance.json` goes last.                  | Rerun: see "an unfinished upload" below.  |

Useful to know:

- **Try it first.** `--dry-run` prints the plan and stops.
- **Several recipes.** Repeat `--recipe`. They run in the order given and share the downloaded source.
- **Interrupted?** Run the same command again. A recipe whose output folder has `provenance.json` is skipped.
  A download and an Ergo conversion continue where they stopped. A finished FP8-to-BF16 step is not repeated.
  An unfinished one, and a ModelOpt calibration, start over.
- **An unfinished upload.** If `<out>/<recipe folder>` has files but no `provenance.json`, the run stops with
  exit code 2 and leaves the folder alone. Look at it, delete it yourself if it is debris, and rerun. ptqkit
  never deletes or overwrites an output.
- **It does not fit, but you know better.** `--force` runs it anyway.

### 5. Read the report

Every output folder has the report in three forms with the same content:

| File          | For                                                                                         |
| ------------- | ------------------------------------------------------------------------------------------- |
| `REPORT.html` | Reading. Open it in a browser. One file, no scripts, nothing loaded from the network.        |
| `REPORT.md`   | Reading in a terminal or a code review.                                                      |
| `report.json` | Programs.                                                                                   |

Open `REPORT.html` first. It starts with the verdict, PASS or FAIL with the reasons, and then draws where the
bytes went, the format change of each part of the model (`BF16 → NVFP4`), and the verification results. It
follows your system's light or dark mode. [examples/](examples/README.md) has the pages for the public GLM-5.2,
GLM-5.3 and Ergo checkpoints. These sections are from `REPORT.md` for the public Ergo release:

```text
## Summary

|                    |            Before |                       After |
| ------------------ | ----------------: | --------------------------: |
| Tensors            |             1,149 |                       1,275 |
| Parameters         | 1,105,550,933,760 |                        same |
| Size               |           2.0 TiB | 583.0 GiB (28.3% of before) |
| Bits per parameter |             16.03 |                        4.53 |
| Quantized          |                   |           126 tensors MXFP4 |
| Bias tensors       |                63 |               all unchanged |

## Bit-wise verification against the source

| What              | Total | Compared                                   | Result
| ----------------- | ----: | ------------------------------------------ | ------------------------------------------------
| Unchanged tensors | 1,023 | 24 (28.3 MiB, head and tail of large ones) | bit-identical
| MXFP4 tensors     |   126 | 8 (one expert, 256 inputs each)            | scales reproduced from the source: 100.0000% ...

**Result: PASS**
```

| Section                                 | What it tells you                                                                          |
| --------------------------------------- | ------------------------------------------------------------------------------------------ |
| Summary                                 | Tensor and parameter counts, size and bits per parameter, before and after.                |
| By group                                | The same per part of the model (experts, attention, embeddings, ...), with the treatment.   |
| Every tensor kind, before and after     | Each kind of tensor: count, dtype and shape before and after, and what happened to it.      |
| Scales                                  | The scale tensors the quantization added: dtype, shape, minimum, median, maximum.           |
| Bit-wise verification against the source | What was compared and the result. `PASS` or `FAIL` with the reasons.                        |
| Structure checks                        | `PASS` or `FAIL` with the reasons, and the facts checked.                                   |

In "Every tensor kind", look at the "What happened" column. `quantized to ...`, `added: ...` and `unchanged` are
expected. `CHANGED` and `DROPPED` are not, and the verification fails on them.

`provenance.json` is the machine-readable record: tool version, source, recipe, device, hardware, calibration
data, the verification numbers, and how long it took.

### 6. Verify an output again, from anywhere

`ptq report` rebuilds the report of an existing output and re-runs the bit-wise verification. It reads remote
checkpoints by byte range, so it checks a multi-terabyte output from a laptop in minutes.

```bash
ptq report --src <the BF16 source> --ckpt <the output folder> --recipe <name>     # prints Markdown
ptq report --src <...> --ckpt <...> --recipe <name> --html report.html            # a page for the browser
ptq report --src <...> --ckpt <...> --recipe <name> --out REPORT.md --json report.json
```

`--src` must be the BF16 checkpoint the output was quantized from. For an FP8 source, that is its BF16 form:
run with `--stage-inputs` and it is kept at `<out>/bf16`.

| Option         | Effect                                                                    |
| -------------- | ------------------------------------------------------------------------- |
| `--samples N`  | Quantized modules compared per scheme. Default 32. `0` compares all.      |
| `--full`       | Compare every byte of every unchanged tensor, not a sample.               |
| `--no-verify`  | Headers and scale statistics only. No weights are compared.               |
| `--html FILE`  | Write the report as one self-contained HTML page.                         |
| `--out FILE`   | Write the report as Markdown.                                             |
| `--json FILE`  | Write the report data.                                                    |

Without `--html`, `--out` or `--json`, the Markdown is printed.

The exit code is 0 when everything matches and 1 when anything fails, so a script can gate on it.

### 7. Serve it and run the smoke test

Offline checks cannot see a serving mistake, such as a wrong quantization flag. After you start the server, send
it three requests with known answers:

```console
$ ptq smoke --url http://localhost:8000 --served-model my-model
PASS  math     2.1s  finish=stop content='391'
PASS  tool     3.4s  finish=tool_calls tool_calls=[('read_file', '{"path": "src/main.py"}')]
PASS  echo     1.8s  finish=stop content='alpha beta gamma delta'
```

(Illustrative output.) The exit code is 0 when all three pass. `ptq list` shows the serving flags each model
needs. `--effort` sets `chat_template_kwargs.reasoning_effort` for models that take it.

## Worked examples

### Ergo: BF16 to MXFP4, local disk, pip install only

```bash
pip install .
ptq doctor --src /data/Ergo-bf16 --recipe mxfp4 --work /scratch/ergo
ptq run    --src /data/Ergo-bf16 --out /scratch/ergo --recipe mxfp4
less /scratch/ergo/mxfp4/REPORT.md
```

The output is `/scratch/ergo/mxfp4/`. No GPU, no calibration data, no ModelOpt.

### Ergo: BF16 to NVFP4

The same, with the other recipe. Both can be named in one command; each gets its own folder.

```bash
ptq doctor --src /data/Ergo-bf16 --recipe nvfp4 --work /scratch/ergo
ptq run    --src /data/Ergo-bf16 --out /scratch/ergo --recipe nvfp4
less /scratch/ergo/nvfp4/REPORT.md
```

The output is `/scratch/ergo/nvfp4/`, about 615 GiB for the public checkpoint (MXFP4: 583 GiB). The run
verifies it against the source like any other. What it cannot tell you is how the model behaves: no server
loads this layout yet, so `ptq smoke` and an evaluation have to wait for a loader.

### GLM-5.3 fine-tune: FP8 on S3 to NVFP4 (`mixed`) on S3, in the image, on CPU

```bash
docker run --rm -v /scratch:/work -e AWS_PROFILE -v ~/.aws:/root/.aws:ro ptqkit:0.2.0 \
  doctor --src s3://my-bucket/checkpoints/my-finetune/ --recipe mixed --work /work

docker run --rm -v /scratch:/work -e AWS_PROFILE -v ~/.aws:/root/.aws:ro ptqkit:0.2.0 \
  run --src s3://my-bucket/checkpoints/my-finetune/ \
      --out s3://my-bucket/ptq/my-finetune/ \
      --recipe mixed --calib s3://my-bucket/ptq/calib/ --work /work --stage-inputs
```

When it finishes, `s3://my-bucket/ptq/my-finetune/` holds:

| Folder         | Content                                                          |
| -------------- | ---------------------------------------------------------------- |
| `fp8/`         | The source, as given (`--stage-inputs`)                          |
| `bf16/`        | Its BF16 form, which the quantizer read (`--stage-inputs`)       |
| `nvfp4-mixed/` | The quantized checkpoint, with `REPORT.md` and `provenance.json` |

### Source and output in different AWS accounts

Name a profile for each side. Bucket regions are looked up, so no region flags are needed.

```bash
ptq run --src s3://training-bucket/ckpt/ --src-profile training \
        --out s3://serving-bucket/ptq/name/ --out-profile serving \
        --calib s3://serving-bucket/ptq/calib/ \
        --recipe mixed --work /scratch
```

`--calib` is read with `--out-profile` unless you give `--calib-profile`.

### `derived`: from finished `uncalibrated` and `mixed` outputs, without a calibration run

```bash
ptq run --src <source> --out s3://my-bucket/ptq/name/ --calib <dir> \
        --recipe uncalibrated --recipe mixed --recipe derived
```

`derived` is built from the `uncalibrated` and `mixed` outputs. If they are already complete under `--out`, name
only `derived`: they are downloaded and reused.

### `mixed-attention`: FP8 GEMMs for the attention output projections

A `mixed` checkpoint keeps its attention projections and shared experts in BF16. A server can run them as FP8
GEMMs if it quantizes them when it loads the checkpoint. `mixed-attention` stores one of them, `o_proj`, already
quantized: E4M3 weights with one scale per 128x128 block, listed as `FP8_PB_WO` so SGLang's mixed-precision
loader takes them as they are.

```bash
ptq run --src <source> --out s3://my-bucket/ptq/name/ --recipe mixed --recipe mixed-attention --calib <dir>
```

It is made from the weights of the finished `mixed` output, without a calibration run: minutes, not hours.
If `mixed` is already complete under `--out`, name only `mixed-attention`. Shards without an `o_proj` are not
rewritten. For GLM-5.3 the checkpoint gets 7.3 GiB smaller, 432.2 to 424.9 GiB; the point is the GEMM, not the
size. [examples/glm-5.3-mixed-attention.html](examples/glm-5.3-mixed-attention.html) is its report for NVIDIA's
public GLM-5.3 release.

Why `o_proj` and not every dense layer: an FP8 GEMM saves time in proportion to inputs x outputs, and
quantizing the layer's input activations costs time in proportion to inputs. A layer gains when its output is
wide. This estimate spreads two measured numbers over the layers by those proportions (dense GEMMs 148 to
83 ms, 13 ms of activation quantization, per 8K-token prefill step with every layer below converted):

| Dense layer (GLM-5.2)                | Output width per GPU | GEMM time saved | Cost of casting | Net       |
| ------------------------------------ | -------------------: | --------------: | --------------: | --------: |
| `o_proj`                             |                 6144 |         39.9 ms |          6.7 ms |  +33.3 ms |
| `q_b_proj`                           |                16384 |         13.3 ms |          0.8 ms |  +12.5 ms |
| `q_a_proj` + `kv_a_proj_with_mqa`    |                 2624 |          6.4 ms |          2.5 ms |   +3.9 ms |
| Shared experts, `down_proj`          |                 6144 |          1.2 ms |          0.2 ms |   +1.0 ms |
| Dense MLP of layers 0 to 2           |                 6144 |          0.9 ms |          0.1 ms |   +0.7 ms |
| Indexer `wq_b`                       |                 4096 |          0.9 ms |          0.2 ms |   +0.7 ms |
| Shared experts, `gate_proj` + `up_proj` |              1024 |          2.4 ms |          2.4 ms |    0.0 ms |

| Layer                             | In `mixed-attention` | Why                                                                |
| --------------------------------- | :------------------: | ------------------------------------------------------------------ |
| `o_proj`                          |         yes          | Two thirds of the gain, and no known cost elsewhere.               |
| `q_b_proj`                        |          no          | A quarter of the gain when prefilling. But as FP8 it loses SGLang's low-latency BF16 path when decoding one request at a time, and a checkpoint cannot be FP8 on prefill workers only. |
| `q_a_proj` + `kv_a_proj_with_mqa` |          no          | Narrow output for a wide input. It loses under plain tensor parallelism, where each GPU holds an eighth of the outputs. |
| Shared experts                    |          no          | `gate_proj` + `up_proj` break even at best; `down_proj` gains 2%.  |
| Dense MLP of layers 0 to 2        |       already        | `mixed` stores them as FP8.                                        |
| Indexer `wq_b`                    |          no          | 1% of the gain.                                                    |

The table is an estimate for a prefill worker with data-parallel attention, where a GPU holds whole attention
layers and a quarter of each MLP. It ignores kernel launch costs and memory-bound decoding, so measure before
relying on it. The layers left in BF16 can still be converted at load on the workers where that pays.

To convert other layers, add a group for them in the model config and name it under `fp8_block`
([models.md](models.md)).

### On GPUs

```bash
docker run --rm --gpus all -v /scratch:/work ptqkit:0.2.0 \
  run --src /work/ckpt --out /work/out --recipe mixed --calib /work/calib
```

`--device auto` (the default) picks the GPUs if the model fits in 70% of their memory. `--device cuda` insists.
GPU runs have not been made with this package yet; the GPU numbers of the plan are estimates.

### A quick trial with less calibration

```bash
ptq run --src <source> --out /scratch/trial --recipe mixed --calib <dir> --calib-samples 16 --calib-seq 64
```

This runs the whole pipeline with 16 samples of 64 tokens per dataset. The scales it produces are not
release quality. `provenance.json` records the calibration settings that were used.

## Running in the image

The image's entrypoint is `ptq` and its working directory is `/work`. It publishes no ports.

```bash
docker run --rm [options] ptqkit:0.2.0 <ptq command and its arguments>
```

| You need                    | Docker option                                                                        |
| --------------------------- | ------------------------------------------------------------------------------------ |
| Local data and scratch disk | `-v /host/path:/work` (then use `/work/...` paths in the command)                    |
| AWS credentials, by profile | `-v ~/.aws:/root/.aws:ro -e AWS_PROFILE` (and the `--src-profile` style flags)        |
| AWS credentials, by env     | `-e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN -e AWS_REGION`    |
| AWS credentials, by role    | Nothing. On EC2, ECS and EKS the instance or pod role is found by the credential chain. |
| Gated calibration datasets  | `-e HF_TOKEN`                                                                        |
| GPUs                        | `--gpus all`                                                                         |
| The MCP server              | `-i` (it speaks on stdin and stdout): `docker run --rm -i ptqkit:0.2.0 mcp`           |

`-e NAME` without a value passes the variable through from your shell. Do not write secrets into the command.

On a machine with less memory than the model needs, give the work directory real disk. Do not put `/work` on a
memory-backed volume: a run stores the source, its BF16 form and the outputs there.

### As a Kubernetes Job

A starting point for a large CPU run. Jobs of this shape ran GLM-5.3 at full size with the scripts ptqkit grew
out of. It has not been run with this image yet.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: ptq-my-finetune-mixed
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      serviceAccountName: ptq            # a role that reads the source and calibration data and writes the output
      containers:
        - name: ptq
          image: <your-registry>/ptqkit:0.2.0
          args:
            - run
            - --src=s3://my-bucket/checkpoints/my-finetune/
            - --out=s3://my-bucket/ptq/my-finetune/
            - --recipe=mixed
            - --calib=s3://my-bucket/ptq/calib/
            - --work=/work
            - --stage-inputs
          env:
            - name: NODE_NAME            # recorded in provenance.json
              valueFrom: { fieldRef: { fieldPath: spec.nodeName } }
          resources:
            requests: { cpu: "96", memory: 1600Gi }
            limits: { memory: 1700Gi }
          volumeMounts:
            - { name: work, mountPath: /work }
      volumes:
        - name: work
          ephemeral:
            volumeClaimTemplate:
              spec:
                accessModes: [ReadWriteOnce]
                resources: { requests: { storage: 3Ti } }
```

Size `memory` and `storage` from `ptq doctor` for your checkpoint. ptqkit reads the container's CPU and memory
limits, so the plan inside the pod matches what the pod may use. `kubectl logs` shows the progress log. The Job
succeeds only if every recipe passed its checks and was uploaded.

## Command reference

`ptq --version` prints the version. `ptq -q <command>` logs warnings and errors only. `ptq -v <command>` adds
debug detail. Both go before the command name.

### `ptq list`

| Option         | Meaning                                                       |
| -------------- | ------------------------------------------------------------- |
| `--model FILE` | Show a model config file of your own. This also validates it. |

### `ptq doctor`

| Option               | Default  | Meaning                                                    |
| -------------------- | -------- | ---------------------------------------------------------- |
| `--src URI`          |          | Source checkpoint: local, `s3://` or `hf://org/model`.     |
| `--recipe NAME`      | first    | Recipe to plan for. Repeat for several.                    |
| `--work DIR`         | `.`      | The work directory the run would use. It is not created.   |
| `--device`           | `auto`   | `auto`, `cpu` or `cuda`.                                   |
| `--model NAME\|FILE` | detected | Model name, or the path of a model config.                 |
| `--src-profile NAME` |          | AWS profile that reads `--src`.                            |

### `ptq run`

| Option                 | Default                 | Meaning                                                                    |
| ---------------------- | ----------------------- | -------------------------------------------------------------------------- |
| `--src URI`            | required                | Source checkpoint: local directory or `s3://` prefix.                      |
| `--out URI`            | required                | Where outputs go: `<out>/<recipe folder>/` per recipe.                     |
| `--recipe NAME`        | required                | Recipe to run. Repeat to run several, in order.                            |
| `--model NAME\|FILE`   | detected                | Model name, or the path of a model config.                                 |
| `--work DIR`           | `--out` if local, else `./ptq-work` | Local scratch directory.                                       |
| `--calib URI`          |                         | Calibration data directory, local or `s3://`.                              |
| `--device`             | `auto`                  | `auto`, `cpu` or `cuda`.                                                   |
| `--calib-samples N`    | the recipe's (512)      | Calibrated recipes: samples per dataset.                                   |
| `--calib-seq N`        | 512                     | Calibration sequence length.                                               |
| `--batch-size N`       | the plan's              | Calibrated recipes: calibration batch size.                                |
| `--src-profile NAME`   |                         | AWS profile that reads `--src`.                                            |
| `--out-profile NAME`   |                         | AWS profile that writes `--out`.                                           |
| `--calib-profile NAME` | `--out-profile`         | AWS profile that reads `--calib`.                                          |
| `--stage-inputs`       | off                     | Also keep the source, and its BF16 form, under `--out`.                    |
| `--ref-index FILE`     |                         | An index file whose tensor names the BF16 form of an FP8 source must have. |
| `--verify-samples N`   | 32                      | Quantized modules compared per scheme. `0` compares all.                   |
| `--verify-full`        | off                     | Compare every byte of every unchanged tensor.                              |
| `--dry-run`            | off                     | Print the plan and stop.                                                   |
| `--force`              | off                     | Run even if the plan says it does not fit.                                 |

### `ptq report`

| Option                | Default  | Meaning                                                 |
| --------------------- | -------- | ------------------------------------------------------- |
| `--src URI`           | required | The BF16 checkpoint the output was made from.           |
| `--ckpt URI`          | required | The quantized output folder.                            |
| `--recipe NAME`       | required | The recipe that made it.                                |
| `--model NAME\|FILE`  | detected | Model name, or the path of a model config.              |
| `--src-profile NAME`  |          | AWS profile that reads `--src`.                         |
| `--ckpt-profile NAME` |          | AWS profile that reads `--ckpt`.                        |
| `--samples N`         | 32       | Quantized modules compared per scheme. `0` compares all. |
| `--full`              | off      | Compare every byte of every unchanged tensor.           |
| `--no-verify`         | off      | Headers and scales only.                                |
| `--html FILE`         |          | Write the report as one self-contained HTML page.       |
| `--out FILE`          |          | Write the report as Markdown.                           |
| `--json FILE`         |          | Write the report data.                                  |

With none of `--html`, `--out` and `--json`, the Markdown is printed.

### `ptq smoke`

| Option                | Default  | Meaning                                                              |
| --------------------- | -------- | -------------------------------------------------------------------- |
| `--url URL`           | required | The server, for example `http://host:8000`.                          |
| `--served-model NAME` | required | The model name the server answers to.                                |
| `--effort VALUE`      |          | `chat_template_kwargs.reasoning_effort`, for models that take it.    |
| `--timeout SECONDS`   | 600      | Per request.                                                         |

### `ptq mcp`

No options. It serves the same operations over MCP on stdin and stdout.

## What a run writes

Under `--out`:

| Path                                  | Written                 | Content                                                             |
| ------------------------------------- | ----------------------- | ------------------------------------------------------------------- |
| `<recipe folder>/`                    | Always                  | The quantized checkpoint: shards, index, `config.json`, tokenizer files. |
| `<recipe folder>/REPORT.html`         | Always                  | The before/after report as a page for the browser.                  |
| `<recipe folder>/REPORT.md`           | Always                  | The same report as Markdown.                                        |
| `<recipe folder>/report.json`         | Always                  | The report as data.                                                 |
| `<recipe folder>/provenance.json`     | Last                    | The record of the run. Its presence means the folder is complete.   |
| `<recipe folder>/hf_quant_config.json` | ModelOpt recipes       | What ModelOpt quantized, in the form the server reads.              |
| `fp8/` or `bf16/` (the source format) | With `--stage-inputs`   | A copy of the source. Complete when it has `_STAGED.json`.          |
| `bf16/`                               | With `--stage-inputs`, FP8 source | The BF16 form the quantizer read.                         |

Recipe folders: `nvfp4-uncalibrated/`, `nvfp4-calibrated/`, `nvfp4-mixed/`, `nvfp4-derived/`, `nvfp4-mixed-attention/` (GLM); `mxfp4/`, `nvfp4/` (Ergo).

Under `--work` (local scratch; safe to delete after a successful run). When `--out` is local and `--work` is not
given, the work directory is `--out` itself, and these sit next to the outputs:

| Path                        | Content                                                        |
| --------------------------- | -------------------------------------------------------------- |
| `src/`                      | The downloaded source, if it was remote.                       |
| `calib/`                    | The downloaded calibration data, if it was remote.             |
| `bf16/`                     | The BF16 form of an FP8 source.                                |
| `<recipe folder>/`          | The output before upload.                                      |
| `<recipe>-hf_ptq.log`       | ModelOpt's full output for that recipe.                        |
| `<recipe>-postprocess.json` | What the postprocess step changed and checked.                 |

## Exit codes and output streams

| Code | Meaning                                                                                       | Typical cause                                             |
| ---- | --------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| 0    | Success.                                                                                      |                                                           |
| 1    | The run was started and failed, or a check failed.                                            | A ModelOpt error, a failed verification, a failed smoke test. |
| 2    | Nothing was started: the request, the model config or the machine does not allow it.          | Unknown recipe, the run does not fit, an unfinished upload, a bad option. |

| Stream | Carries                                                                                    |
| ------ | ------------------------------------------------------------------------------------------ |
| stdout | The result: the list, the plan, the report, one line per finished recipe.                  |
| stderr | The progress log, one timestamped line per event, and `ptq: error: ...` when a command stops. |

So `ptq report ... > REPORT.md` writes a clean report, and `ptq run ... 2> run.log` keeps the log.

## Hardware

| Engine             | Device | Needs                                                           | Basis                                                          |
| ------------------ | ------ | --------------------------------------------------------------- | -------------------------------------------------------------- |
| ModelOpt (GLM)     | CPU    | RAM = 1.10 x the BF16 size. Calibration batch 32.               | Measured: GLM-5.3 (1.37 TiB BF16) peaked at 1.36 TiB, 96 CPUs. |
| ModelOpt (GLM)     | GPU    | The BF16 model in 70% of GPU memory, else the rest goes to RAM. | hf_ptq's own rule. Not measured at this size.                  |
| Weight-only (Ergo) | CPU    | About 2 GiB per worker; one worker per CPU up to 80% of RAM.    | Measured at Ergo's expert size on one laptop core: 1.7 s per expert projection for MXFP4, 1.3 s for NVFP4. |

Work-directory disk, as `ptq doctor` computes it:

| Part                                | Size                                           |
| ----------------------------------- | ---------------------------------------------- |
| A remote source                     | Its size                                       |
| The BF16 form of an FP8 source      | 2 x the FP8 size                               |
| Each output                         | 0.31 x the BF16 size (GLM), 0.30 x (Ergo `mxfp4`), 0.32 x (Ergo `nvfp4`) |
| Margin                              | 5% on top                                      |

For scale: GLM-5.3 `mixed` took 8.6 hours on 96 CPUs.

| ptqkit on CPU against NVIDIA's releases           | Result                                                                        |
| ------------------------------------------------- | ----------------------------------------------------------------------------- |
| `uncalibrated` on GLM-5.2                         | Byte-identical to `nvidia/GLM-5.2-NVFP4`.                                     |
| The NVFP4 experts of GLM-5.3                      | The experts of `nvidia/GLM-5.3-NVFP4` reproduce from the public BF16 on every sampled module, by the rule ptqkit's exports follow. |
| The nine FP8 dense-MLP modules of GLM-5.3         | Derived the way ptqkit's CPU exports are, up to 2.4% of a module's bytes differ from the release's, by one FP8 code each. The release divided the weights by the scale rounded to BF16. ptqkit's exports divide by the scale as stored, in float32. `ptq report` accepts both. |

## Environment variables

| Variable                                | Used for                                                                    |
| --------------------------------------- | --------------------------------------------------------------------------- |
| `AWS_PROFILE`, `AWS_ACCESS_KEY_ID`, ... | The standard AWS credential chain, for `s3://` paths.                       |
| `HF_TOKEN`                              | Gated Hugging Face datasets and repos (`hf://` sources, Nemotron).          |
| `MODELOPT_HOME`                         | Where the ModelOpt checkout is. Default `/opt/Model-Optimizer`.             |
| `PTQ_MODEL_PATH`                        | Directories of your own model configs, separated like `PATH`.               |
| `NODE_NAME`                             | Recorded as `node` in `provenance.json`. Default: the host name.            |
| `CUDA_VISIBLE_DEVICES`                  | Set to an empty value, it hides the GPUs from the plan.                     |

## Troubleshooting

The message is what `ptq` prints after `ptq: error:` or in the log.

| Message                                                                 | What it means                                                         | What to do                                                                                   |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `no config.json under ...`                                              | `--src` is not a checkpoint folder.                                   | Point `--src` at the folder that holds `config.json`.                                        |
| `0 model configs match this checkpoint`                                 | No model config describes this architecture.                          | Write one: [models.md](models.md). Pass it with `--model`.                                   |
| `... sources must be bf16 or fp8; this one is ...`                      | The checkpoint is already quantized, or in a format the engine does not read. | Start from the BF16 (or, for GLM, block-FP8) checkpoint.                              |
| `... has no recipe [...]`                                               | The recipe name is not one of this model's.                           | `ptq list`.                                                                                  |
| `the model config does not describe this checkpoint`                    | A group of the config names tensors the checkpoint lacks.             | The message names the group and one missing tensor. Fix the config, or use the right model.  |
| `this run does not fit on this machine`                                 | Too little RAM, GPU memory or disk. The plan's `ERROR:` lines say which. | Use a larger machine or another `--work`. `--force` overrides.                             |
| `... has files but no provenance.json: an unfinished upload`            | An earlier run died while uploading.                                  | Inspect the folder. Delete it yourself if it is debris, then rerun.                          |
| `no ModelOpt checkout at ...`                                           | The GLM recipes need ModelOpt.                                        | Use the image, or follow [the ModelOpt setup](#option-b-continued-modelopt-for-the-glm-recipes). |
| `hf_ptq.py changed upstream`                                            | The ModelOpt checkout is not at the pinned commit.                    | Check out the commit named in the setup steps.                                               |
| `FAILED (N): ... hf_ptq ...`                                            | ModelOpt exited with an error.                                        | Read `<work>/<recipe>-hf_ptq.log`. Out of memory shows there.                                |
| `<recipe>: FAILED its checks or its verification; nothing uploaded`     | The output is not what the recipe should produce.                     | Open the `REPORT.md` it names. The failed section lists the reasons.                         |
| `<scheme>: the output does not hold what this recipe writes`            | `ptq report` was given the output of another recipe, or a checkpoint that is not quantized. | Pass the `--recipe` that made the checkpoint in `--ckpt`.                    |
| `derived needs a finished ...`                                          | `uncalibrated` or `mixed` is not complete.                            | Run them first, or in the same command: `--recipe uncalibrated --recipe mixed --recipe derived`. |
| `hf:// sources are read-only here`                                      | `ptq run` does not download from Hugging Face.                        | `huggingface-cli download` the checkpoint and pass the local path.                           |
| An authorization error from huggingface.co in `<recipe>-hf_ptq.log`     | A gated dataset.                                                      | Export `HF_TOKEN`, or stage the dataset under `--calib`.                                     |
| `AccessDenied`, `ExpiredToken` (a botocore traceback)                   | The credentials cannot read or write that path, or have expired.      | Check the profile flags. Refresh the credentials. Rerun: the run continues.                  |
| `size mismatch after upload` or `download`                              | A copy did not arrive whole.                                          | Rerun.                                                                                       |
| A report says `not quantized from this source`                          | `--src` is not the checkpoint the output was made from.               | Pass the true source. A fine-tune of the same model also fails this.                         |

## Questions

**Does a run change the source?** No. It reads the source and writes elsewhere.

**Can I run it on a laptop?** `list`, `doctor`, `report` and `smoke`, yes. The Ergo recipes, yes, given the disk.
The GLM recipes need about 1.1 times the model's BF16 size in RAM.

**How do I know the output is good?** Three checks, in this order. The structure checks and the bit-wise
verification run inside `ptq run`, and an output that fails either is not uploaded. `ptq smoke` then tests the
served model. For quality, run your own evaluation against the unquantized model.

**Which GLM recipe should I use?** `mixed` is NVIDIA's recipe for GLM-5.3. `uncalibrated` is NVIDIA's recipe for
GLM-5.2 and needs no calibration data. `mixed-attention` is `mixed` with faster attention output projections on
servers that run FP8 GEMMs; it has not been loaded in a server yet.

**Which Ergo recipe should I use?** `mxfp4` to serve today: it is the format Amazon publishes and SGLang's
Ergo support loads. `nvfp4` is closer to the original weights (relative error 0.074 against 0.121 on one expert
of the public checkpoint), but nothing loads its layout yet.

**Can I quantize another model?** If one of the engines handles its layers, write a model config:
[models.md](models.md).

**How do I use it from Python?** See [python-api.md](python-api.md).
