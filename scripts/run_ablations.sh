#!/usr/bin/env bash
# Adapter ablations with one factor varied at a time
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

EVAL_ONE=(--eval_datasets wikitext2 --eval_split test --max_length 2048 --stride 1024)
BASE=(--model_name "$MODEL" --results_json_path "$RESULTS" --torch_dtype "$TORCH_DTYPE"
      "${HW_ARGS[@]}" "${STAGE12_ARGS[@]}" "${EVAL_ONE[@]}"
      --lora_epochs 5 --lora_lr 1e-4 --lora_nsamples 256 --lora_teacher_device "$TEACHER_DEVICE"
      --lora_microbatch_size "$LORA_MB" --lora_gradient_accumulation_steps "$LORA_ACC")
R4=(--lora_rank 4 --lora_alpha 8.0)
DOWN_O=(--lora_target_modules down_proj o_proj)
ALL7=(--lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj)
KL=(--lora_loss ce_kl --lora_kl_weight 0.5 --lora_kl_temperature 2.0)

run () {  # run <name> <extra args...>
    local name="$1"; shift
    python -m src.run_pipeline "${BASE[@]}" \
        --output_dir "$OUT/abl_${name}" --run_name "abl_${name}" "$@"
}

# Placement: after the converter as in the method, or inside the quantised weight
run placement_post  "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce --lora_mode residual
run placement_pre   "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce --lora_mode pre_adc

# Block coverage
run coverage_first8 "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce --lora_layer_indices 0 1 2 3 4 5 6 7
run coverage_all    "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce
run coverage_last8  "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce --lora_layer_indices 8 9 10 11 12 13 14 15

# Objective
run loss_ce         "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce
run loss_ce_kl      "${R4[@]}" "${DOWN_O[@]}" "${KL[@]}"

# Objective on all seven projections; all7_ce_kl is the headline configuration
run all7_ce         "${R4[@]}" "${ALL7[@]}"   --lora_loss ce
run all7_ce_kl      "${R4[@]}" "${ALL7[@]}"   "${KL[@]}"

# Rank at alpha / r = 2
for R in 1 2 4 8; do
    run "rank${R}" --lora_rank "$R" --lora_alpha "$((2 * R))" "${DOWN_O[@]}" --lora_loss ce
done

# Seed repeatability
for S in 1 2 3; do
    run "seed${S}" "${R4[@]}" "${DOWN_O[@]}" --lora_loss ce --seed "$S"
done
