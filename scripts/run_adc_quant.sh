#!/usr/bin/env bash
# The method: Stages 1-2 and Stage 3 in one run; --eval_pre_lora also records the Stages 1-2 row
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python -m src.run_pipeline \
    --model_name "$MODEL" --output_dir "$OUT/${TAG}_adc_quant${SUFFIX}" \
    --results_json_path "$RESULTS" --run_name "${TAG}_adc_quant${SUFFIX}" \
    --torch_dtype "$TORCH_DTYPE" "${SEED_ARGS[@]}" \
    "${HW_ARGS[@]}" "${STAGE12_ARGS[@]}" "${STAGE3_ARGS[@]}" "${STAGE3_SEED_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    --lora_microbatch_size "$LORA_MB" --lora_gradient_accumulation_steps "$LORA_ACC" \
    --fq_save_transforms --eval_pre_lora --run_no_adc_eval \
    --run_lm_eval --lm_eval_batch_size "$LM_EVAL_BATCH_SIZE"
