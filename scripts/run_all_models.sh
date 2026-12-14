#!/usr/bin/env bash
# Main table for the three backbones, one pass per seed in SEEDS
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEEDS="${SEEDS:-42}"

for MODEL in \
    meta-llama/Llama-3.2-1B \
    HuggingFaceTB/SmolLM2-1.7B \
    TinyLlama/TinyLlama_v1.1
do
    echo "=========== $MODEL ==========="
    MODEL="$MODEL" bash "$HERE/run_fp_reference.sh"
    for SEED in $SEEDS; do
        echo "=========== $MODEL seed $SEED ==========="
        MODEL="$MODEL" SEED="$SEED" bash "$HERE/run_int4_no_adc.sh"
        MODEL="$MODEL" SEED="$SEED" bash "$HERE/run_adc_no_calib.sh"
        MODEL="$MODEL" SEED="$SEED" bash "$HERE/run_adc_quant.sh"
    done
done
