"""Configuration presets for the vision path.

The decoder recipe applied to timm vision transformers and ImageNet top-1,
with the signed converter model of ``adc_layers.py`` unchanged:
``floor(z / delta).clamp(n_a, p_a) * delta``. Five configurations, one per row
of the vision table:

  fp             full-precision backbone, no quantization
  int4_no_adc    W4A4 with learned transforms, converter floor bypassed
  adc_no_calib   converter enabled without learned transforms
  ptq            Stages 1-2: W4A4 with learned transforms and the converter
  ptq_lora       Stages 1-3: ptq plus the rank-4 post-converter residual

The scaling factor ``k`` is a CLI flag; its default matches every other run in
this package.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class ViTBaseConfig:
    model_name: str = "vit_tiny_patch16_224"
    seed: int = 42
    output_dir: str = "./outputs"
    data_dir: str | None = None       # Falls back to $IMAGENET_ROOT

    # Converter constants, signed readout: delta = 2 * M * rho_x * rho_w / (2^b_a * k)
    bx: int = 4           # Activation code width b_x
    bw: int = 4           # Weight code width b_w
    ba: int = 8           # Converter width b_a
    k: int = 16           # Converter scaling factor k
    mvm_limit: int = 256  # Tile width M

    val_batch_size: int = 128
    val_portion: float = 1.0   # Below 1.0 uses a strided val subset for fast checks
    num_workers: int = 8

    use_adc: bool = True   # Converter floor active at evaluation
    use_proj_trans: bool = True  # Transform on the attention output projection


@dataclass
class _SharedFlatQuantConfig(ViTBaseConfig):
    """Stage 1-2 settings shared by every quantized vision config.

    Reported values; ``--smoke`` shrinks them for a fast correctness run.
    """
    fq_epochs: int = 30           # Stage 1 epochs
    fq_stage_b_epochs: int = 5    # Stage 2 epochs, at lr * 0.1
    fq_lr: float = 5e-3
    fq_nsamples: int = 1024
    fq_cali_bsz: int = 256
    fq_w_bits: int = 4
    fq_a_bits: int = 4

    fq_lwc: bool = True    # Learnable weight clipping
    fq_lac: bool = True    # Learnable activation clipping

    fq_add_diag: bool = True
    fq_stage_b_prop_alpha: float = 0.5   # Mixing weight mu of the Stage 2 objective
    fq_stage_b_diag_attn: bool = True    # Attention diagonal enters in Stage 2

    # Converter scale calibration, from the train split
    num_calibration_batches: int = 64
    calibration_method: str = "percentile"   # 99.9th percentile, or "absmax"

    # Per-layer k search; unused by these configs
    k_per_layer: Dict[str, int] = field(default_factory=dict)
    k_search_candidates: Tuple[int, ...] = (4, 8, 16, 32, 64)
    k_search_range_percentile: float = 0.999

    def apply_smoke(self) -> None:
        """Shrink calibration for a fast correctness run."""
        self.fq_epochs = 2
        self.fq_stage_b_epochs = 1
        self.fq_nsamples = 128
        self.fq_cali_bsz = 8
        self.num_calibration_batches = 8


@dataclass
class ViTFPConfig(ViTBaseConfig):
    """Full-precision backbone, no quantization."""
    name: str = "fp"


@dataclass
class ViTInt4NoADCConfig(_SharedFlatQuantConfig):
    """W4A4 with learned transforms, converter floor bypassed at evaluation.

    Isolates the input-side quantization error from the converter error.
    """
    name: str = "int4_no_adc"
    use_adc: bool = False


@dataclass
class ViTADCNoCalibConfig(_SharedFlatQuantConfig):
    """Converter enabled without learned transforms.

    Skips Stages 1-2; only the converter scales are calibrated. Counterpart of
    ``--no_flat_quant`` on the decoder side.
    """
    name: str = "adc_no_calib"
    use_adc: bool = True


@dataclass
class ViTPTQConfig(_SharedFlatQuantConfig):
    """Stages 1-2: W4A4, learned transforms, converter enabled."""
    name: str = "ptq"
    use_adc: bool = True


@dataclass
class ViTPTQLoRAConfig(ViTPTQConfig):
    """Stages 1-3: ptq plus the post-converter residual branch.

        y = TiledLinearADC(x) + (alpha / r) * B(A(x.float()))

    The FP32 branch is added after the converter and trained with cross-entropy
    on the labels plus lambda * KL against the full-precision teacher, as on the
    decoder path. The fused ``qkv`` projection carries one branch, not three.
    """
    name: str = "ptq_lora"

    lora_rank: int = 4
    lora_alpha: float = 8.0     # Effective scaling alpha / r
    lora_target_modules: Tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")   # qkv is fused
    lora_mode: str = "residual"

    lora_loss: str = "ce_kl"          # CE + KL against the teacher
    lora_kl_weight: float = 0.5       # KL weight lambda
    lora_kl_temperature: float = 2.0  # KL temperature tau
    lora_epochs: int = 5
    lora_lr: float = 1e-4
    lora_nsamples: int = 1024
    lora_cali_bsz: int = 64

    def apply_smoke(self) -> None:
        super().apply_smoke()
        self.lora_epochs = 2
        self.lora_nsamples = 16
        self.lora_cali_bsz = 8


CONFIG_MAP = {
    "fp": ViTFPConfig,
    "int4_no_adc": ViTInt4NoADCConfig,
    "adc_no_calib": ViTADCNoCalibConfig,
    "ptq": ViTPTQConfig,
    "ptq_lora": ViTPTQLoRAConfig,
}


def build_config(name: str, **overrides):
    """Instantiate a config by name, applying field overrides (model_name, k, …)."""
    if name not in CONFIG_MAP:
        raise ValueError(f"Unknown config '{name}'. Choose from {list(CONFIG_MAP)}.")
    cfg = CONFIG_MAP[name]()
    for key, val in overrides.items():
        if val is not None and hasattr(cfg, key):
            setattr(cfg, key, val)
    return cfg
