"""
Configuration presets for ADC-aware quantization configurations.

Each config represents one step in the quantization pipeline:
  fp             → full precision, no quantization
  int4_no_adc    → INT4 FlatQuant transforms, evaluated WITHOUT ADC floor
  best_ptq       → INT4 FlatQuant transforms + ADC hardware model  (global k)
  best_lora      → best_ptq + post-ADC LoRA correction
  best_ptq_k     → best_ptq + automatic per-layer k search (no FlatQuant recal)
  best_ptq_k_recal → best_ptq_k + FlatQuant recalibrated with per-layer k

int4_no_adc, best_ptq and best_lora share one FlatQuant training run and differ
only in the evaluation mode and the LoRA correction.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class BaseConfig:
    model_name: str = "meta-llama/Llama-3.2-1B"
    torch_dtype: str = "float16"
    seed: int = 42
    output_dir: str = "./outputs"

    # ADC constants: δ = 2·tile_in·q_x·q_w / (2^{b_a}·k)
    bx: int = 4           # Activation bits
    bw: int = 4           # Weight bits
    ba: int = 8           # ADC output bits
    k: int = 16           # ADC scaling factor, columns per converter
    mvm_limit: int = 256  # Tile size, columns per matrix-vector multiply unit

    calibration_dataset: str = "wikitext2"
    calibration_method: str = "percentile"  # 99.9th percentile; far better than absmax for INT4
    calibration_max_length: int = 512
    calibration_batch_size: int = 4
    num_calibration_batches: int = 100

    eval_datasets: Tuple[str, ...] = ("wikitext2", "c4")
    eval_split: str = "test"
    max_length: int = 2048
    stride: int = 1024       # 50% window overlap for the sliding-window PPL
    max_eval_samples: int = 1000  # C4 only; WikiText2 uses the full test set


@dataclass
class FPConfig(BaseConfig):
    """Full-precision baseline, no quantization."""
    name: str = "fp"


@dataclass
class _SharedFlatQuantConfig(BaseConfig):
    """
    Shared FlatQuant training settings used by INT4NoADCConfig, BestPTQConfig,
    and BestLoRAConfig. Do not instantiate directly.

    Stage A trains the MLP diagonals without propagation; Stage B adds the
    attention diagonals and propagated inputs at lr × 0.1.
    """
    fq_epochs: int = 30
    fq_lr: float = 0.005
    fq_nsamples: int = 1024
    fq_cali_bsz: int = 16
    fq_w_bits: int = 4
    fq_a_bits: int = 4

    fq_lwc: bool = True   # Learnable weight clipping
    fq_lac: bool = True   # Learnable activation clipping

    fq_add_diag: bool = True
    fq_diag_mlp: bool = True   # Stage A trains the diagonals of the MLP blocks only

    fq_stage_b_epochs: int = 10
    fq_stage_b_prop_alpha: float = 0.5   # Weight of the quantised-input loss term in Stage B
    fq_stage_b_diag_attn: bool = True    # Add the attention diagonals in Stage B

    # The physical device reads out unsigned codes in [0, 2^ba − 1], shift-and-subtract
    unsigned_readout: bool = True

    # Maps a TiledLinearADC module path, or a substring of it, to k; empty means the global k.
    # Filled by search_k_per_layer().
    k_per_layer: Dict[str, int] = field(default_factory=dict)
    k_search_candidates: Tuple[int, ...] = (4, 8, 16, 32, 64)
    # Unsigned k search: this percentile of |y_int| is the observed output range R, and the
    # smallest k whose bins cover 2R is chosen
    k_search_range_percentile: float = 0.999


@dataclass
class INT4NoADCConfig(_SharedFlatQuantConfig):
    """
    INT4 FlatQuant transforms evaluated with the ADC bypassed.

    Same FlatQuant training as BestPTQConfig; the ADC is bypassed at evaluation,
    which isolates the INT4 quantization error from the ADC overhead.
    """
    name: str = "int4_no_adc"
    use_adc: bool = False   # Bypass the ADC at evaluation


@dataclass
class BestPTQConfig(_SharedFlatQuantConfig):
    """
    INT4 FlatQuant + full ADC hardware model, TiledLinearADC with floor quantization.

    Pure PTQ, no learned correction.
    """
    name: str = "best_ptq"
    use_adc: bool = True


@dataclass
class BestLoRAConfig(BestPTQConfig):
    """
    BestPTQConfig + post-ADC LoRA residual correction.

    Each target layer becomes
        y = TiledLinearADC(x) + (α/r) · B(A(x.float()))

    The LoRA parameters are FP32 and added after the ADC floor.
    Training loss: L = L_CE + λ·KL(student ‖ teacher_fp)
    """
    name: str = "best_lora"

    lora_rank: int = 4
    lora_alpha: float = 8.0     # Effective scaling alpha / rank
    lora_target_modules: Tuple[str, ...] = (
        "down_proj", "up_proj", "gate_proj",   # MLP
        "q_proj", "k_proj", "v_proj", "o_proj" # Attention
    )
    lora_mode: str = "residual"  # Post-ADC; the pre-ADC variant diverges

    lora_loss: str = "ce_kl"          # CE + KL divergence from the FP teacher
    lora_kl_weight: float = 0.5       # λ in L = CE + λ·KL
    lora_kl_temperature: float = 2.0  # Temperature T of the KL softmax
    lora_epochs: int = 5
    lora_lr: float = 1e-4


@dataclass
class BestPTQKConfig(BestPTQConfig):
    """
    BestPTQConfig + automatic per-layer k search, no FlatQuant recalibration.

    One bypass forward pass captures y_int statistics per layer; one scaling
    factor per projection is selected and applied in place to the TiledLinearADC
    layers. The transforms were trained with the global k, a slight δ mismatch.
    """
    name: str = "best_ptq_k"


@dataclass
class BestPTQKRecalConfig(BestPTQKConfig):
    """
    BestPTQKConfig + FlatQuant recalibrated with the found per-layer k.

    The FP model is reloaded and FlatQuant re-run with the per-layer k active in
    each FlatQuantLinear's ADC simulation, so the transforms are trained on the
    correct δ. About twice the FlatQuant time of best_ptq_k.
    """
    name: str = "best_ptq_k_recal"
    fq_recal_with_k: bool = True


@dataclass
class BestLoRAKConfig(BestLoRAConfig):
    """BestLoRAConfig + per-layer k search applied before LoRA training."""
    name: str = "best_lora_k"


ALL_CONFIGS = [
    FPConfig(),
    INT4NoADCConfig(),
    BestPTQConfig(),
    BestLoRAConfig(),
    BestPTQKConfig(),
    BestPTQKRecalConfig(),
    BestLoRAKConfig(),
]
