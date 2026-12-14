#!/usr/bin/env bash
# "ADC, no calib." row: the transforms of run_int4_no_adc.sh, same MODEL and SEED,
# run through the converter with only the ADC scales calibrated. Perplexity only.
# NO_CALIB_TRANSFORMS=0 uses the raw backbone without transforms instead.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NO_CALIB_TRANSFORMS="${NO_CALIB_TRANSFORMS:-1}"
if [[ "$NO_CALIB_TRANSFORMS" == "1" ]]; then
    TRANSFORMS="$OUT/${TAG}_int4_no_adc${SUFFIX}/flat_quant_transforms.pt"
    if [[ ! -f "$TRANSFORMS" ]]; then
        echo "missing $TRANSFORMS: run scripts/run_int4_no_adc.sh with MODEL=$MODEL SEED=$SEED first" >&2
        exit 1
    fi
    TRANSFORM_ARGS=("${STAGE1_ARGS[@]}" --fq_stage_b_epochs 0 --fq_bypass_adc_floor
                    --fq_reload_path "$TRANSFORMS")
else
    TRANSFORM_ARGS=(--no_flat_quant)
fi

python -m src.run_pipeline \
    --model_name "$MODEL" --output_dir "$OUT/${TAG}_adc_no_calib${SUFFIX}" \
    --results_json_path "$RESULTS" --run_name "${TAG}_adc_no_calib${SUFFIX}" \
    --torch_dtype "$TORCH_DTYPE" "${SEED_ARGS[@]}" \
    "${HW_ARGS[@]}" "${TRANSFORM_ARGS[@]}" "${CALIB_ARGS[@]}" "${EVAL_ARGS[@]}" \
    --lora_rank 0
