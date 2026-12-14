# Shared configuration for reproduction scripts
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-1B}"
TAG="$(basename "$MODEL")"
OUT="${OUT:-outputs}"
RESULTS="${RESULTS:-$OUT/results.json}"
EVAL_DATASETS="${EVAL_DATASETS:-wikitext2 c4}"
mkdir -p "$OUT"

# Backbone dtype, shared across all configurations
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

# Seeds for transform initialization, adapter initialization, and data sampling
SEED="${SEED:-42}"
SEED_ARGS=(--seed "$SEED")
STAGE3_SEED_ARGS=(--lora_data_seed "$SEED" --lora_init_seed "$SEED")
SUFFIX="_seed${SEED}"

# Keep LORA_MB * LORA_ACC = 4 for reproducibility
# Set TEACHER_DEVICE=cpu to reduce GPU memory usage
LORA_MB="${LORA_MB:-2}"
LORA_ACC="${LORA_ACC:-2}"
TEACHER_DEVICE="${TEACHER_DEVICE:-cuda}"

LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-16}"

# Calibration settings; changing them may affect the reported results
FQ_NSAMPLES="${FQ_NSAMPLES:-1024}"
FQ_CALI_BSZ="${FQ_CALI_BSZ:-16}"
CALIB_MAXLEN="${CALIB_MAXLEN:-512}"
NUM_CALIB_BATCHES="${NUM_CALIB_BATCHES:-100}"

# Signed W4A4, 8-bit ADC, k=16, M=256
HW_ARGS=(--bx 4 --bw 4 --ba 8 --k 16 --mvm_limit 256 --activation_quant symmetric)

# Stage 1: clean-input calibration with MLP diagonals
STAGE1_ARGS=(
    --fq_w_bits 4 --fq_a_bits 4
    --fq_nsamples "$FQ_NSAMPLES" --fq_cali_bsz "$FQ_CALI_BSZ"
    --fq_epochs 30 --fq_lr 0.005 --fq_diag_mlp
)

# Stage 2: propagated objective with attention diagonals
STAGE2_ARGS=(--fq_stage_b_epochs 10 --fq_stage_b_prop_alpha 0.5 --fq_stage_b_diag_attn)

# ADC scale calibration
CALIB_ARGS=(
    --calibration_dataset wikitext2 --calibration_method percentile
    --calibration_max_length "$CALIB_MAXLEN" --calibration_batch_size 4
    --num_calibration_batches "$NUM_CALIB_BATCHES"
)

STAGE12_ARGS=("${STAGE1_ARGS[@]}" "${STAGE2_ARGS[@]}" "${CALIB_ARGS[@]}")

# Stage 3: post-ADC residual adaptation with CE + KL
STAGE3_ARGS=(
    --lora_rank 4 --lora_alpha 8.0
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
    --lora_mode residual --lora_loss ce_kl
    --lora_kl_weight 0.5 --lora_kl_temperature 2.0
    --lora_epochs 5 --lora_lr 1e-4 --lora_nsamples 256
    --lora_teacher_device "$TEACHER_DEVICE"
)

# Evaluation
EVAL_ARGS=(
    --eval_datasets $EVAL_DATASETS --eval_split test
    --max_length 2048 --stride 1024 --max_eval_samples 1000
)
