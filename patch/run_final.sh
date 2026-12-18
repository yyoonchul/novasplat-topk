#!/bin/bash
# Run the final setting H2-k3-p5 inside the official NovaSplat Docker image (novasplat:cuda128).
# usage: bash run_final.sh <novasplat repo (commit 8b36ea2)> <BOP data dir with hopev2/> <output dir>
# Needs: the official onboarding outputs (3DGS, templates) and CNOS25 detections, as for the official run_inference.sh.
set -euo pipefail
REPO=$(cd "$1" && pwd); DATA=$(cd "$2" && pwd); OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
python3 "$HERE/make_final.py" "$REPO/run_inference.py" "$HERE/run_inference_final.py"
docker run --rm --gpus all --ipc=host --shm-size=16g \
  -v "$REPO:/workspace/novasplat" -v "$DATA:$DATA" -v "$OUT:$OUT" \
  -v "$HERE/run_inference_final.py:/workspace/novasplat/run_inference_final.py:ro" \
  -v "$HERE/ransac_topk.py:/workspace/novasplat/ransac_topk.py:ro" \
  -w /workspace/novasplat novasplat:cuda128 bash -c "
    export PYTHONPATH=/workspace/novasplat:/workspace/novasplat/thirdparty/bop_toolkit:/workspace/novasplat/thirdparty/gedi:/workspace/novasplat/thirdparty/cnos25
    python3 run_inference_final.py -i $DATA/hopev2 -o $OUT -d hopev2 -s val \
      --dino-chunk-size 1000 --max-dense-points 800000 --use-cnos-detection \
      --ransac-topk 3 --ransac-min-deg 30 --refinement-patience 5 --seed 0"
