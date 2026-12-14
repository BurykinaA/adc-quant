# Shared configuration for the vision reproduction scripts
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# ImageNet is read from IMAGENET_ROOT, laid out as {train,val}/<class>/*.JPEG
if [ -z "${IMAGENET_ROOT:-}" ]; then
    echo "IMAGENET_ROOT is not set: export it, or pass --data_dir." >&2
    exit 1
fi
export IMAGENET_ROOT

MODEL="${MODEL:-vit_small_patch16_224}"
TAG="$MODEL"
OUT="${OUT:-outputs}"
RESULTS="${RESULTS:-$OUT/results.json}"
mkdir -p "$OUT"

# Calibration settings; changing them may affect the reported results
FQ_NSAMPLES="${FQ_NSAMPLES:-1024}"
VAL_BSZ="${VAL_BSZ:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"

# Signed W4A4, 8-bit ADC, k=16, M=256, as in the decoder runs
HW_ARGS=(--k 16)

COMMON_ARGS=(
    --model "$MODEL"
    --output_dir "$OUT"
    --results_json_path "$RESULTS"
    --run_name "$TAG"
    --val_batch_size "$VAL_BSZ"
    --num_workers "$NUM_WORKERS"
    --seed 42
)

# Per-stage hyperparameters: src/vit_configs.py
