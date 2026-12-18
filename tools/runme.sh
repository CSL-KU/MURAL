#!/bin/bash
# mural_plus end-to-end driver: data linking, calibration, validation, sweeps.
#
# Run from MURAL/tools (the script cd's there itself). By default it assumes it
# runs inside the environment that has the python deps (container or bare metal).
# Set USE_DOCKER=1 to wrap each python call in `docker run`.
#
#   ./runme.sh all          # link + calibrate MURAL + calibrate mural_plus + validate + sweep
#   ./runme.sh link         # link the trainval tables for the 250 ms period
#   ./runme.sh calib        # MURAL's per-resolution timing calibration (calib_files/*.json)
#   ./runme.sh plus         # mural_plus calibration (eligibility, dense table, merge term)
#   ./runme.sh validate     # check mural_plus' per-sample latency prediction
#   ./runme.sh sweep        # deadline sweep, MURAL vs mural_plus
#
# Configurable: PMODE, DEADLINES, PER_SCENE_CALIB, IMAGE, USE_DOCKER,
#               OMP_NUM_THREADS, CUDA_CACHE_PATH.
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-all}
export NUSC_SPLIT=${NUSC_SPLIT:-trainval}
export PMODE=${PMODE:-pmode_0002}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export SINGLE_STREAM=1
export SERIAL_GENBOX=1
export SERIAL_FORECAST=1
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$HOME/.cuda-cache}
USE_DOCKER=${USE_DOCKER:-0}
IMAGE=${IMAGE:-mural:jp72-orin}
DEADLINES=${DEADLINES:-275,225,175,125,100,75}
PER_SCENE_CALIB=${PER_SCENE_CALIB:-5}

MODEL=mural_p0100_0128_0200
METHOD=$(awk '/^    METHOD:/{print $2; exit}' cfgs/nuscenes_models/mural_pillarnet_0100_0128_0200.yaml)
PLUS="calib_files/mural_plus_${MODEL}_m${METHOD}_${PMODE}.json"
SWEEP_OUT=${SWEEP_OUT:-study/sweep_m${METHOD}}

runpy() {
  if [ "$USE_DOCKER" = "1" ]; then
    local root; root=$(cd ../.. && pwd)
    sg docker -c "$(printf '%q ' docker run --rm --network host --runtime nvidia \
      -e "NUSC_SPLIT=$NUSC_SPLIT" -e "PMODE=$PMODE" -e "CALIBRATION=${CALIBRATION:-1}" \
      -e "SINGLE_STREAM=1" -e "SERIAL_GENBOX=1" -e "SERIAL_FORECAST=1" \
      -e "OMP_NUM_THREADS=$OMP_NUM_THREADS" -e "CUDA_CACHE_PATH=$CUDA_CACHE_PATH" -e "PYTHONUNBUFFERED=1" \
      -e "DENSE_TRT_DIR=/root/anytime/MURAL/trt_engines" -e "TAIL_TRT_DIR=/root/anytime/MURAL/trt_engines" \
      -v "$root":/root/anytime -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status \
      --ipc=host -w /root/anytime/MURAL/tools "$IMAGE" python3 -u "$@")"
  else
    python3 "$@"
  fi
}

preflight() { ./study/preflight.sh; }

link_data_250() {
  . ./env.sh
  . ./nusc_sh_utils.sh
  link_data 250
}

calib_mural() {
  echo "== MURAL timing calibration (train split, $PMODE)"
  preflight
  export CALIBRATION=1
  runpy study/calibrate_mural_timing.py
  ls calib_files/*_"${PMODE}"_res*.json | wc -l
}

calib_plus() {
  echo "== mural_plus calibration: eligibility + shape tables + bounds"
  preflight
  export CALIBRATION=1
  runpy study/calibrate_plus.py --per-scene "$PER_SCENE_CALIB" --out "$PLUS"
  echo "wrote $PLUS"
}

validate() {
  echo "== mural_plus prediction check"
  preflight
  export CALIBRATION=0
  runpy study/validate_ds.py --calib "$PLUS"
}

sweep() {
  echo "== deadline sweep ($DEADLINES ms), dynamic scheduler, abort-on-miss"
  preflight
  export CALIBRATION=0
  local runner=direct
  [ "$USE_DOCKER" = "1" ] && runner=docker
  python3 study/sweep_deadlines.py --runner "$runner" --image "$IMAGE" \
    --deadlines "$DEADLINES" --calib "$PWD/$PLUS" --out "$SWEEP_OUT"
}

case "$MODE" in
  link) link_data_250 ;;
  calib) calib_mural ;;
  plus) calib_plus ;;
  validate) validate ;;
  sweep) sweep ;;
  all)
    link_data_250
    calib_mural
    calib_plus
    validate
    sweep
    ;;
  *)
    echo "usage: $0 [link|calib|plus|validate|sweep|all]"
    exit 1
    ;;
esac
