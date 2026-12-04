#!/usr/bin/env bash
# End-to-end run of every GLM recipe on a tiny GLM-shaped checkpoint, on CPU, inside the ptqkit image:
# block-FP8 source -> BF16 -> ModelOpt (three recipes) -> postprocess -> bit-wise verify -> report, then the two
# recipes made from finished outputs.
# About 2 minutes on 2 CPUs.
#
#   docker run --rm -v <repo>:/src:ro -v <data>:/data --entrypoint bash ptqkit /src/tests/e2e/run_tiny_glm.sh
#
# <data>/template  config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja of a GLM-5.x checkpoint
# <data>/calib     cnn_dailymail-512.jsonl and nemotron-post-training-dataset-v2/ (docs/usage.md: calibration data)
set -euo pipefail
DATA=${DATA:-/data}
# EXPERTS=256 gives the real models' 57,600 expert projections (about 15 minutes); the default 4 is quick.
python3 /src/tests/e2e/make_tiny_glm.py --template "$DATA/template" --out "$DATA/tiny" --experts "${EXPERTS:-4}"
rm -rf "$DATA/out"
# Calibration is cut to 16 samples of 64 tokens: the model is random, so only the mechanics are under test.
# Every quantized module and every byte of every unchanged tensor is compared with the source.
ptq run --src "$DATA/tiny/fp8" --out "$DATA/out" \
  --recipe uncalibrated --recipe calibrated --recipe mixed \
  --recipe derived --recipe mixed-attention \
  --calib "$DATA/calib" --calib-samples 16 --calib-seq 64 --batch-size 4 --stage-inputs \
  --verify-samples 0 --verify-full
echo "---- results"
for recipe in uncalibrated calibrated mixed derived mixed-attention; do
  python3 - "$DATA/out/nvfp4-$recipe" <<'PY'
import json, sys
p = json.load(open(sys.argv[1] + "/provenance.json"))
v = p["verify"]
print(sys.argv[1].split("/")[-1], "checks", p["checks"]["fails"] or "pass", "| verify", v["fails"] or "pass", "|",
      {k: {x: round(y, 6) if isinstance(y, float) else y for x, y in v[k].items()} for k in ("nvfp4", "fp8", "fp8_block") if k in v},
      "| input_scale", p["checks"]["input_scale"])
PY
done
