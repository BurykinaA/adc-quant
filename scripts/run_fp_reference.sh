#!/usr/bin/env bash
# Full-precision reference row; independent of the seed
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python -m src.run_pipeline \
    --model_name "$MODEL" --output_dir "$OUT/${TAG}_fp" \
    --results_json_path "$RESULTS" --run_name "${TAG}_fp" \
    --torch_dtype "$TORCH_DTYPE" --fp_only_eval \
    "${EVAL_ARGS[@]}" --run_lm_eval --lm_eval_batch_size "$LM_EVAL_BATCH_SIZE"
