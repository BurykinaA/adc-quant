#!/usr/bin/env bash
# End-to-end check on tiny settings; the perplexities it prints are meaningless
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

python -m src.run_pipeline \
    --model_name "$MODEL" --output_dir "$OUT/smoke" \
    --results_json_path "$OUT/smoke_results.json" --run_name smoke \
    --torch_dtype "$TORCH_DTYPE" "${SEED_ARGS[@]}" "${HW_ARGS[@]}" \
    --fq_nsamples 8 --fq_cali_bsz 2 --fq_epochs 1 \
    --fq_diag_mlp --fq_stage_b_epochs 1 --fq_stage_b_prop_alpha 0.5 --fq_stage_b_diag_attn \
    --calibration_max_length 128 --calibration_batch_size 2 --num_calibration_batches 2 \
    --lora_rank 4 --lora_alpha 8.0 --lora_target_modules down_proj o_proj \
    --lora_loss ce_kl --lora_kl_weight 0.5 --lora_kl_temperature 2.0 \
    --lora_teacher_device "$TEACHER_DEVICE" --lora_epochs 1 --lora_nsamples 8 \
    "${STAGE3_SEED_ARGS[@]}" \
    --eval_datasets wikitext2 --max_length 512 --stride 256 --max_eval_windows 2 \
    --eval_pre_lora --run_no_adc_eval
echo "smoke test finished"
