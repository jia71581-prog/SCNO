#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${MLENO_PYTHON:-python3}
source="$root"
if [[ ${1:-} == --help ]]; then
    exec "$python" -B "$source/train_multiband_w96_sobol.py" --help
fi
out=${1:?Supply an output directory}
checkpoint=${2:?Supply the W96 Stage 1 E100 checkpoint}
shift 2
data=${MLENO_TRAIN_DATA:?Set MLENO_TRAIN_DATA to the approved original dataset tree}
test -r "$data/manifests/two_model_validation_20261123_v1.json"
export MLENO_TRAIN_DATA
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_MODULE_LOADING=LAZY
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$python" -B -u "$source/train_multiband_w96_sobol.py" \
    --out "$out" --warm-start-pt "$checkpoint" \
    --spatial-modes 32 --band-width 32 --band-modes 32 --loss-mode clean4 --reg-weight 0.25 \
    --horizon-steps 8 --epoch-shots 400 --sobol-epoch-offset 100 --effective-batch 20 --micro-batch 10 \
    --pde-shots 4 --recompute false --max-vram-gib 75.5 --compile --bf16 --bf16-carry \
    --io-v2 --io-workers 8 --prefetch-depth 3 --pde-every 2 --pde-max-weight 0.0025 --pde-ramp-epochs 1 \
    --target-epochs 500 --lr-horizon-epochs 500 --peak-lr 1.1e-4 --final-lr 5.0e-6 \
    --warmup-lr 2.0e-5 --warmup-updates 30 --grad-clip 2.0 --ema-decay 0.985 \
    --eval-every 10 --extra-eval-epochs 1,2 --save-every 5 --final-gpu-eval --no-async-cpu-eval "$@"
