#!/usr/bin/env bash
# "FlatQuant, no ADC" row: converter-free Stage 1 transforms, converter bypassed at
# evaluation. Saves the transforms for run_adc_no_calib.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python -m src.run_pipeline \
    --model_name "$MODEL" --output_dir "$OUT/${TAG}_int4_no_adc${SUFFIX}" \
    --results_json_path "$RESULTS" --run_name "${TAG}_int4_no_adc${SUFFIX}" \
    --torch_dtype "$TORCH_DTYPE" "${SEED_ARGS[@]}" \
    "${HW_ARGS[@]}" "${STAGE1_ARGS[@]}" --fq_stage_b_epochs 0 --fq_bypass_adc_floor \
    "${CALIB_ARGS[@]}" "${EVAL_ARGS[@]}" \
    --fq_save_transforms --lora_rank 0 --adc_off_eval_only --run_lm_eval --lm_eval_batch_size "$LM_EVAL_BATCH_SIZE"
