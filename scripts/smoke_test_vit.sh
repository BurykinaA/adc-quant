#!/usr/bin/env bash
# End-to-end check of the vision path on tiny settings; the accuracies are meaningless
source "$(dirname "${BASH_SOURCE[0]}")/common_vit.sh"

python -m src.vit_pipeline \
    --model "$MODEL" --output_dir "$OUT/smoke_vit" \
    --results_json_path "$OUT/smoke_vit_results.json" --run_name smoke_vit \
    "${HW_ARGS[@]}" \
    --configs fp int4_no_adc adc_no_calib ptq ptq_lora \
    --smoke --val_portion 0.05 --val_batch_size 32 --no_fq_cache
echo "vision smoke test finished"
