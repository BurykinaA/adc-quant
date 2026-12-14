#!/usr/bin/env bash
# All five rows of the vision table for one backbone
source "$(dirname "${BASH_SOURCE[0]}")/common_vit.sh"

python -m src.vit_pipeline \
    "${COMMON_ARGS[@]}" "${HW_ARGS[@]}" \
    --configs fp int4_no_adc adc_no_calib ptq ptq_lora
