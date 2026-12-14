"""Replacement of decoder projections by tiled ADC layers."""

import logging

import torch.nn as nn

from .adc_layers import TiledLinearADC

logger = logging.getLogger(__name__)


class DecoderADCConverter:
    """Convert a compatible causal LM to use tiled ADC layers."""

    @staticmethod
    def is_after_silu(name: str) -> bool:
        """Detect if this linear layer follows a SiLU activation.

        In a gated MLP, down_proj(silu(gate_proj(x)) * up_proj(x)), only down_proj does.
        """
        return "down_proj" in name

    @staticmethod
    def replace_linear_with_adc(
        model: nn.Module,
        bx: int = 8,
        bw: int = 8,
        ba: int = 8,
        k: int = 4,
        ashift: bool = False,
        signed_activations: bool = None,
        exclude_patterns: list[str] | None = None,
        mvm_limit: int = 256,
        use_kurtosis_loss: bool = False,
        kurtosis_weight: float = 0.0,
        target_kurtosis: float = 1.8,
        mult_noise_std: float = 0.0,
    ) -> nn.Module:
        """Replace eligible ``nn.Linear`` layers with ``TiledLinearADC``."""
        if exclude_patterns is None:
            exclude_patterns = ["embed_tokens", "lm_head"]

        def should_exclude(name: str) -> bool:
            return any(pat in name for pat in exclude_patterns)

        def replace_recursive(module: nn.Module, name: str = ""):
            for child_name, child_module in module.named_children():
                full_name = f"{name}.{child_name}" if name else child_name

                if isinstance(child_module, nn.Linear) and not should_exclude(full_name):
                    layer_ashift = ashift and DecoderADCConverter.is_after_silu(full_name)

                    if signed_activations is not None:
                        layer_signed_activations = signed_activations
                    else:
                        layer_signed_activations = not layer_ashift

                    adc_layer = TiledLinearADC(
                        in_features=child_module.in_features,
                        out_features=child_module.out_features,
                        bias=(child_module.bias is not None),
                        bx=bx,
                        bw=bw,
                        ba=ba,
                        k=k,
                        ashift=layer_ashift,
                        signed_activations=layer_signed_activations,
                        mvm_limit=mvm_limit,
                        use_kurtosis_loss=use_kurtosis_loss,
                        kurtosis_weight=kurtosis_weight,
                        target_kurtosis=target_kurtosis,
                        mult_noise_std=mult_noise_std,
                    )
                    adc_layer.load_weights(child_module)

                    quant_type = "A-shift (asymmetric)" if layer_ashift else "symmetric"
                    logger.info(f"Replaced {full_name} with TiledLinearADC ({quant_type}, bx={bx}, bw={bw}, ba={ba}, k={k})")

                    setattr(module, child_name, adc_layer)
                else:
                    replace_recursive(child_module, full_name)

        replace_recursive(model)
        return model

    @staticmethod
    def count_adc_layers(model: nn.Module) -> dict:
        """Count ADC and regular linear layers in the model."""
        counts = {"adc_linear": 0, "regular_linear": 0, "total_params": 0}
        for _, module in model.named_modules():
            if isinstance(module, TiledLinearADC):
                counts["adc_linear"] += 1
            elif isinstance(module, nn.Linear):
                counts["regular_linear"] += 1
            if hasattr(module, "parameters"):
                counts["total_params"] += sum(p.numel() for p in module.parameters())
        return counts


# Backward-compatible alias
LlamaADCConverter = DecoderADCConverter
