# ptqkit documentation

| Read                                 | For                                                                                 |
| ------------------------------------ | ----------------------------------------------------------------------------------- |
| [usage.md](usage.md)                 | Installing, running by hand step by step, the image, every option, troubleshooting. |
| [models.md](models.md)               | Quantizing another model: the model config file, key by key.                        |
| [python-api.md](python-api.md)       | Calling ptqkit from Python.                                                         |
| [architecture.md](architecture.md)   | How the code is organized; adding an engine.                                        |
| [examples/](examples/README.md)      | Report pages for the public GLM-5.2, GLM-5.3 and Ergo checkpoints.                  |

## Report pages

| Page                                                                  | Recipe            | Checkpoint                                          |
| --------------------------------------------------------------------- | ----------------- | --------------------------------------------------- |
| [glm-5.2-uncalibrated.html](examples/glm-5.2-uncalibrated.html)       | `uncalibrated`    | `nvidia/GLM-5.2-NVFP4`                              |
| [glm-5.3-mixed.html](examples/glm-5.3-mixed.html)                     | `mixed`           | `nvidia/GLM-5.3-NVFP4`                              |
| [glm-5.3-mixed-attention.html](examples/glm-5.3-mixed-attention.html) | `mixed-attention` | What the recipe writes for `nvidia/GLM-5.3-NVFP4`   |
| [ergo-mxfp4.html](examples/ergo-mxfp4.html)                           | `mxfp4`           | `Amazon-FMR/Ergo`                                   |
| [ergo-nvfp4.html](examples/ergo-nvfp4.html)                           | `nvfp4`           | What the recipe writes for `Amazon-FMR/Ergo-bf16`   |

[examples/](examples/README.md) says how each page was made.
