# Example reports

What `ptq report` writes for public checkpoints on Hugging Face. Each page is one self-contained HTML file.

GitHub's file view shows an HTML file as source. To see a page as a page, open it from a clone or a download,
or serve this `docs/` folder with GitHub Pages: the pages are then under `examples/`.

| Page                                                         | Recipe            | Before                 | After                                              | Result |
| ------------------------------------------------------------ | ----------------- | ---------------------- | -------------------------------------------------- | :----: |
| [glm-5.2-uncalibrated.html](glm-5.2-uncalibrated.html)       | `uncalibrated`    | `zai-org/GLM-5.2`      | `nvidia/GLM-5.2-NVFP4`, NVIDIA's release           |  PASS  |
| [glm-5.3-mixed.html](glm-5.3-mixed.html)                     | `mixed`           | `zai-org/GLM-5.3-BF16` | `nvidia/GLM-5.3-NVFP4`, NVIDIA's release           |  PASS  |
| [glm-5.3-mixed-attention.html](glm-5.3-mixed-attention.html) | `mixed-attention` | `zai-org/GLM-5.3-BF16` | What the recipe writes for `nvidia/GLM-5.3-NVFP4`. Not stored. | PASS |
| [ergo-mxfp4.html](ergo-mxfp4.html)                           | `mxfp4`           | `Amazon-FMR/Ergo-bf16` | `Amazon-FMR/Ergo`, Amazon's release                |  PASS  |
| [ergo-nvfp4.html](ergo-nvfp4.html)                           | `nvfp4`           | `Amazon-FMR/Ergo-bf16` | What the recipe writes for `Amazon-FMR/Ergo-bf16`. Not stored. | PASS |

Every checkpoint is public and was read without a token, at the revision its page names.

`calibrated` and `derived` have no page. No public checkpoint was made with them, and making one takes a
calibration run of the whole model: about 1.5 TiB of RAM for GLM-5.3.

## Numbers from the pages

| Page                      | Size after | Of the BF16 size | Median relative error of the quantized weights |
| ------------------------- | ---------: | ---------------: | ---------------------------------------------- |
| `glm-5.2-uncalibrated`    |  432.9 GiB |            30.8% | NVFP4 0.095                                    |
| `glm-5.3-mixed`           |  432.2 GiB |            30.8% | NVFP4 0.095, FP8 0.027                         |
| `glm-5.3-mixed-attention` |  424.9 GiB |            30.3% | NVFP4 0.095, FP8 0.027, block FP8 0.026        |
| `ergo-mxfp4`              |  583.0 GiB |            28.3% | MXFP4 0.118                                    |
| `ergo-nvfp4`              |  614.5 GiB |            29.8% | NVFP4 0.095                                    |

The errors are over the sampled weights: up to 32 modules or tensors of each format, 256 rows or inputs of each.

## Pages of a public release

Three recipes have a public checkpoint that NVIDIA or Amazon released. Its page compares the release with its
public BF16 source. Both are read from Hugging Face by byte range: headers and samples, not the whole checkpoint.
A page took 5 to 17 minutes on a laptop.

```bash
ptq report --recipe mixed --html glm-5.3-mixed.html \
  --src  hf://zai-org/GLM-5.3-BF16@abf42e6c0e53bc29a875511301e7b7fcd220315b \
  --ckpt hf://nvidia/GLM-5.3-NVFP4@e3b8f9f2fad29727dfa95e766c5cac18ea1414bf
```

| Page                   | `--src`                                                             | `--ckpt`                                                             |
| ---------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `glm-5.2-uncalibrated` | `hf://zai-org/GLM-5.2@cf457fa734ab149ffef225f80893eb38c6ff5cdc`      | `hf://nvidia/GLM-5.2-NVFP4@53e0691e21895a3863a606dfd12910c69eba94ab` |
| `glm-5.3-mixed`        | `hf://zai-org/GLM-5.3-BF16@abf42e6c0e53bc29a875511301e7b7fcd220315b` | `hf://nvidia/GLM-5.3-NVFP4@e3b8f9f2fad29727dfa95e766c5cac18ea1414bf` |
| `ergo-mxfp4`           | `hf://Amazon-FMR/Ergo-bf16@173c7520f36aca27fd694aeb5835c42b1a182827` | `hf://Amazon-FMR/Ergo@6c3135eb42c8ef2ae46eb693e1a503f57432ff26`      |

The two GLM pages have no structure checks: ptqkit records those during a run, and it did not make these
releases.

## Pages of an output that was not stored

No public checkpoint exists for `mixed-attention` or for Ergo's `nvfp4`, and their outputs, 425 GiB and 615 GiB,
were not written to disk. Both recipes work from the weights alone, so every byte of their output is either a
byte of the public checkpoint or the result of ptqkit's quantize function on one of its tensors. The report
read the output through a view that produces those bytes when asked for them. The shard headers, the index and
the config files of the view come from ptqkit's own writers. Each page says this in its header, under "after is".

The view was compared with the files the real conversion writes, by the sha256 of every file:

| Compared on                                                        | Result |
| ------------------------------------------------------------------ | ------ |
| Toy checkpoints, both recipes                                      | Equal  |
| One whole shard of `nvidia/GLM-5.3-NVFP4` (8.6 GiB, 4,956 tensors) | Equal  |
| Three experts each of two tensors of `Amazon-FMR/Ergo-bf16`        | Equal  |

What these two pages do not show:

| Not shown                                  | Why                                                                         |
| ------------------------------------------ | --------------------------------------------------------------------------- |
| That a full conversion ran and wrote files | The output was computed on demand. The verification on these pages re-derives what the view computed, so it cannot catch a fault in writing files. A real run's verification reads the files it wrote. |
| How the quantized model behaves            | No server has loaded either output.                                         |

The view is a script outside this package. For a page from a real run, run the recipe: `ptq run` writes
`REPORT.html` into the output folder.

## What the pages found

| Finding                                          | Detail                                                                    |
| ------------------------------------------------ | ------------------------------------------------------------------------- |
| NVIDIA's releases reproduce from the public BF16 | Every sampled NVFP4 module and unchanged tensor of both GLM releases, and the nine FP8 modules of GLM-5.3. |
| The FP8 modules of `nvidia/GLM-5.3-NVFP4` divide by a rounded scale | The release divided the weights by the scale rounded to BF16, and stores the scale in float32. ptqkit's exports divide by the scale as stored. The two differ by one FP8 code in up to 2.4% of a module's bytes. `ptq report` accepts both. |
| NVFP4 is closer to Ergo's weights than MXFP4     | Median relative error 0.095 against 0.118, for 31.5 GiB more (5%).         |
| Block FP8 halves the attention output projections | 14.6 GiB to 7.3 GiB for GLM-5.3, at relative error 0.026.                 |
