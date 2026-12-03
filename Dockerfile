# ptqkit image: ptqkit, NVIDIA ModelOpt (pinned) and its hf_ptq example, for CPU-only and GPU hosts.
#
#   docker build -t ptqkit .
#   docker run --rm ptqkit list
#   docker run --rm -v /data:/work ptqkit run --src /work/ckpt --out /work/out --recipe mixed            # CPU
#   docker run --rm --gpus all -v /data:/work ptqkit run --src /work/ckpt --out /work/out --recipe mixed # GPU
#
# docs/usage.md ("Running in the image") covers data, credentials and Kubernetes.
# The image publishes no ports. `ptq mcp` speaks MCP on stdin/stdout (docker run -i).
#
# On top of an image that already has ModelOpt at /opt/Model-Optimizer, the ModelOpt step is skipped:
#   docker build --build-arg BASE=<image> .
ARG BASE=python:3.12-slim
FROM ${BASE}

# The ModelOpt commit and transformers version the GLM recipes were validated with (`uncalibrated`
# reproduces nvidia/GLM-5.2-NVFP4 byte for byte; the GLM-5.3 recipes were run at full size with transformers 5.12.1).
# Changing either calls for the end-to-end comparison in CONTRIBUTING.md.
ARG MODELOPT_REF=ad9ea97a4b03b17c1f3abae4c36c5677eb29be9c
ARG TRANSFORMERS_VERSION=5.12.1
ENV MODELOPT_HOME=/opt/Model-Optimizer \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN if [ ! -d "$MODELOPT_HOME" ]; then \
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
      && rm -rf /var/lib/apt/lists/* \
      && git clone https://github.com/NVIDIA/Model-Optimizer "$MODELOPT_HOME" \
      && git -C "$MODELOPT_HOME" checkout "$MODELOPT_REF" \
      && pip install "$MODELOPT_HOME[hf]" "transformers==$TRANSFORMERS_VERSION"; \
    fi

LABEL org.opencontainers.image.title="ptqkit" \
      org.opencontainers.image.description="Post-training quantization of large MoE language models"

COPY pyproject.toml README.md /opt/ptqkit/
COPY src /opt/ptqkit/src
RUN pip install "/opt/ptqkit[mcp,modelopt]" "boto3[crt]"

# Write the CPU copy of hf_ptq.py now: the build fails here if this ModelOpt commit moved the two lines the CPU
# patch removes, instead of a run failing hours in. A run then finds the copy up to date and does not write
# into the checkout.
RUN python3 -c "from ptqkit.engines.modelopt import hf_ptq; print(hf_ptq.script('cpu'))" \
    && ptq --version && ptq list

WORKDIR /work
ENTRYPOINT ["ptq"]
CMD ["--help"]
