"""Converter geometry and the two failure modes it produces."""

import math

import pytest
import torch
import torch.nn.functional as F

from src.adc_layers import QATLinearADC, TiledLinearADC

M = 256
BA = 8
K = 16


def make_tile(bx=4, bw=4, ba=BA, k=K, in_features=M, out_features=8):
    layer = QATLinearADC(in_features, out_features, bias=False,
                         bx=bx, bw=bw, ba=ba, k=k,
                         signed_activations=True, use_kurtosis_loss=False)
    return layer.float().eval()


def make_tiled(d_in=4 * M, d_out=8, k=K, mvm_limit=M):
    layer = TiledLinearADC(d_in, d_out, bias=False, bx=4, bw=4, ba=BA, k=k,
                           signed_activations=True, mvm_limit=mvm_limit,
                           use_kurtosis_loss=False)
    return layer.float().eval()


# Step size and code limits

def test_step_matches_paper_formula_w4a4():
    """Delta = M (2^{b_x-1}-1)(2^{b_w-1}-1) / (2^{b_a-1} k) = 6.125 for W4A4."""
    expected = M * (2 ** 3 - 1) * (2 ** 3 - 1) / (2 ** (BA - 1) * K)
    assert expected == pytest.approx(6.125)
    assert make_tile(bx=4, bw=4).delta == pytest.approx(expected)


def test_step_matches_paper_formula_w8a8():
    expected = M * 127 * 127 / (2 ** (BA - 1) * K)
    assert expected == pytest.approx(2016.125, abs=0.5)
    assert make_tile(bx=8, bw=8).delta == pytest.approx(expected)


def test_step_scales_inversely_with_k():
    assert make_tile(k=64).delta == pytest.approx(make_tile(k=16).delta / 4)


def test_code_limits_are_asymmetric():
    """The signed grid is [-2^{b_a-1}, 2^{b_a-1}-1], i.e. [-128, 127] at 8 bits."""
    tile = make_tile()
    assert (tile.na, tile.pa) == (-128, 127)


def test_weight_codes_stay_in_the_four_bit_range():
    tile = make_tile()
    tile(torch.randn(4, M))                       # initialises the weight scale
    w_q = tile.weight_quantizer
    codes = torch.round(tile.weight / w_q.scale.view(-1, 1)).clamp(w_q.qmin, w_q.qmax)
    assert (w_q.qmin, w_q.qmax) == (-8, 7)
    assert codes.min() >= -8 and codes.max() <= 7


# The two failure modes

def _emitted_code(tile, partial_sum: float) -> int:
    """Code the converter emits for one integer partial sum."""
    z = torch.tensor([[partial_sum]], dtype=torch.float32)
    return int(torch.clamp(torch.floor(z / tile.delta), tile.na, tile.pa).item())


def test_dead_zone_is_one_sided():
    """0 <= Z < Delta emits code 0, but -Delta < Z < 0 emits code -1."""
    tile = make_tile()
    d = tile.delta
    assert _emitted_code(tile, 0.0) == 0
    assert _emitted_code(tile, 0.99 * d) == 0
    assert _emitted_code(tile, -0.01 * d) == -1
    assert _emitted_code(tile, -0.99 * d) == -1
    assert _emitted_code(tile, 1.01 * d) == 1


def test_saturation_at_both_limits():
    tile = make_tile()
    assert _emitted_code(tile, 10_000 * tile.delta) == tile.pa
    assert _emitted_code(tile, -10_000 * tile.delta) == tile.na


def test_flooring_never_rounds_up():
    """Truncation toward minus infinity, so the converter error is signed."""
    tile = make_tile()
    for frac in (0.1, 0.5, 0.9):
        z = (3 + frac) * tile.delta
        assert _emitted_code(tile, z) * tile.delta <= z


# Bypass paths

def test_bypass_all_reproduces_dense_linear():
    layer = make_tiled()
    layer.set_bypass_all(True)
    x = torch.randn(3, layer.in_features_total)
    torch.testing.assert_close(layer(x), F.linear(x, _dense_weight(layer)),
                               rtol=1e-4, atol=1e-4)


def _dense_weight(layer):
    return torch.cat([t.weight for t in layer.tiles], dim=1)


def test_converter_output_lies_on_the_step_lattice():
    """Every converted value is an integer multiple of Delta, before dequantisation."""
    tile = make_tile()
    x = torch.randn(4, M)
    tile(x)                                       # initialise the weight scale

    act_q, w_q = tile.activation_quantizer, tile.weight_quantizer
    s_x = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / float(act_q.qmax)
    s_w = w_q.scale.detach()

    codes = tile(x).detach() / (s_x * s_w) / tile.delta
    torch.testing.assert_close(codes, codes.round(), rtol=0, atol=1e-3)

    tile.bypass_adc = True
    bypass_codes = tile(x).detach() / (s_x * s_w) / tile.delta
    tile.bypass_adc = False
    assert not torch.allclose(bypass_codes, bypass_codes.round(), rtol=0, atol=1e-3)


# Tiling

def test_tiling_splits_the_contraction_and_sums_digitally():
    layer = make_tiled(d_in=4 * M)
    assert layer.n_tiles == math.ceil(4 * M / M) == 4
    assert all(t.in_features == M for t in layer.tiles)
    assert all(t.delta == pytest.approx(layer.tiles[0].delta) for t in layer.tiles)

    x = torch.randn(2, layer.in_features_total)
    layer(x)                                      # initialise the weight scales
    out = layer(x)
    per_tile = sum(t(x[:, i * M:(i + 1) * M]) for i, t in enumerate(layer.tiles))
    torch.testing.assert_close(out, per_tile, rtol=1e-4, atol=1e-4)


def test_every_tile_inherits_the_hardware_configuration():
    layer = make_tiled(k=64)
    assert all(t.k == 64 and t.ba == BA and t.bx == 4 and t.bw == 4 for t in layer.tiles)
    assert layer.tiles[0].delta == pytest.approx(make_tile(k=64).delta)
