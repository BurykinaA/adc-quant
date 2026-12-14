#!/usr/bin/env bash
# Tile-width sweep; the converter step Delta grows linearly with M
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for M in 256 512 1024 2048; do
    python -m src.run_pipeline \
        --model_name "$MODEL" --output_dir "$OUT/msweep_M${M}" \
        --results_json_path "$RESULTS" --run_name "msweep_M${M}" \
        --torch_dtype "$TORCH_DTYPE" "${SEED_ARGS[@]}" \
        --bx 4 --bw 4 --ba 8 --k 16 --mvm_limit "$M" --activation_quant symmetric \
        "${STAGE12_ARGS[@]}" "${STAGE3_ARGS[@]}" "${EVAL_ARGS[@]}" \
        --lora_microbatch_size "$LORA_MB" --lora_gradient_accumulation_steps "$LORA_ACC" \
        --eval_pre_lora
done
