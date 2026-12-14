"""The post-ADC residual branch."""

import pytest
import torch

from src.adc_layers import TiledLinearADC
from src.adc_lora import (
    PreADCLoRATiledLinearADC,
    ResidualLoRATiledLinearADC,
)

M = 256


def make_base(d_in=2 * M, d_out=16):
    return TiledLinearADC(d_in, d_out, bias=False, bx=4, bw=4, ba=8, k=16,
                          signed_activations=True, mvm_limit=M,
                          use_kurtosis_loss=False).float().eval()


def test_residual_branch_is_inert_at_initialisation():
    """B is initialised to zero, so the wrapper reproduces the frozen layer."""
    torch.manual_seed(0)
    base = make_base()
    x = torch.randn(3, base.in_features_total)
    base(x)                                       # initialise the weight scales
    reference = base(x).detach().clone()

    wrapped = ResidualLoRATiledLinearADC(base, r=4, alpha=8.0).eval()
    torch.testing.assert_close(wrapped(x), reference, rtol=0, atol=0)


def test_only_the_adapter_factors_are_trainable():
    base = make_base()
    wrapped = ResidualLoRATiledLinearADC(base, r=4, alpha=8.0)
    trainable = {n for n, p in wrapped.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A.weight", "lora_B.weight"}


def test_backward_reaches_both_factors_and_not_the_backbone():
    torch.manual_seed(0)
    base = make_base()
    x = torch.randn(2, base.in_features_total)
    base(x)
    wrapped = ResidualLoRATiledLinearADC(base, r=4, alpha=8.0)

    # B starts at zero, so give it a value or its own gradient path stays flat
    with torch.no_grad():
        wrapped.lora_B.weight.normal_(0.0, 0.02)

    wrapped(x).square().mean().backward()
    assert wrapped.lora_A.weight.grad is not None
    assert wrapped.lora_B.weight.grad is not None
    assert torch.isfinite(wrapped.lora_A.weight.grad).all()
    for tile in wrapped.tiled_layer.tiles:
        assert tile.weight.grad is None


def test_adapter_factors_are_full_precision_and_the_output_is_cast_back():
    """Converted layers hold full-precision weights even inside a bfloat16 model."""
    base = make_base()
    assert all(t.weight.dtype is torch.float32 for t in base.tiles)

    wrapped = ResidualLoRATiledLinearADC(base, r=4, alpha=8.0).eval()
    assert wrapped.lora_A.weight.dtype is torch.float32
    assert wrapped.lora_B.weight.dtype is torch.float32

    x = torch.randn(2, base.in_features_total, dtype=torch.bfloat16)
    assert wrapped(x).dtype is torch.bfloat16


def test_scaling_is_alpha_over_rank():
    base = make_base()
    assert ResidualLoRATiledLinearADC(base, r=4, alpha=8.0).scaling == pytest.approx(2.0)
    assert ResidualLoRATiledLinearADC(base, r=8, alpha=16.0).scaling == pytest.approx(2.0)


def test_pre_adc_placement_puts_the_factors_inside_the_quantised_weight():
    """The variant the placement ablation compares against.

    It reads the calibrated per-tensor activation scale, not the per-token
    maximum, so it does not coincide with the post-ADC branch even at
    initialisation.
    """
    torch.manual_seed(0)
    base = make_base()
    x = torch.randn(2, base.in_features_total)
    base(x)

    pre = PreADCLoRATiledLinearADC(base, r=4, alpha=8.0).eval()
    assert len(pre.lora_A) == base.n_tiles and len(pre.lora_B) == base.n_tiles
    assert all(torch.all(b == 0) for b in pre.lora_B)

    trainable = {n for n, p in pre.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("lora_A", "lora_B")) for n in trainable)
    for tile in pre.tiled_layer.tiles:
        assert tile.weight.requires_grad is False

    out = pre(x)
    assert out.shape == base(x).shape and torch.isfinite(out).all()


def test_parameter_count_is_linear_in_rank():
    base = make_base()
    counts = {
        r: ResidualLoRATiledLinearADC(base, r=r, alpha=2.0 * r).get_num_trainable_params()
        for r in (1, 2, 4, 8)
    }
    d_in, d_out = base.in_features_total, base.out_features
    for r, n in counts.items():
        assert n == r * (d_in + d_out)
