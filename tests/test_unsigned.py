"""Unsigned shift-subtract readout."""

import sys
from pathlib import Path

import pytest
import torch

UNSIGNED = Path(__file__).resolve().parents[1] / "unsigned"
sys.path.insert(0, str(UNSIGNED))

from core.adc_layers import QATLinearADC, TiledLinearADC  # noqa: E402
from configs import BestLoRAKConfig, BestPTQConfig, BestPTQKConfig  # noqa: E402

M = 256
BX = BW = 4
BA = 8
K = 16
ZETA = 1 << (BX - 1)          # zero point, 8 for four-bit codes


def unsigned_step(m=M, bx=BX, bw=BW, ba=BA, k=K):
    return m * ((1 << bx) - 1) * ((1 << bw) - 1) / ((1 << ba) * k)


# Step size

def test_unsigned_step_matches_the_reported_value():
    """Delta_u = M (2^bx - 1)(2^bw - 1) / (2^ba k) = 14.0625 at M=256, k=16."""
    assert unsigned_step() == pytest.approx(14.0625)


def test_unsigned_step_is_wider_than_the_signed_one():
    signed = 2 * M * ((1 << (BX - 1)) - 1) * ((1 << (BW - 1)) - 1) / ((1 << BA) * K)
    assert signed == pytest.approx(6.125)
    assert unsigned_step() / signed > 2.0


def test_step_scales_inversely_with_the_scaling_factor():
    assert unsigned_step(k=64) == pytest.approx(unsigned_step(k=16) / 4)


# The digital zero-point correction

def test_shift_subtract_recovers_the_signed_sum_exactly():
    """p^u - zeta*sum(w^u) - zeta*sum(x^u) + zeta^2 M == Z, before conversion."""
    torch.manual_seed(0)
    codes_x = torch.randint(-8, 8, (3, M)).float()
    codes_w = torch.randint(-8, 8, (5, M)).float()

    signed = codes_x @ codes_w.T

    x_u = codes_x + ZETA
    w_u = codes_w + ZETA
    p_u = x_u @ w_u.T
    assert (p_u >= 0).all(), "the shifted product must be non-negative"

    correction = (ZETA * w_u.sum(dim=1)          # per output channel
                  + ZETA * x_u.sum(dim=-1, keepdim=True)
                  - float(M) * ZETA * ZETA)
    torch.testing.assert_close(p_u - correction, signed, rtol=0, atol=1e-3)


def test_unsigned_layer_runs_and_stays_finite():
    layer = TiledLinearADC(2 * M, 8, bias=False, bx=BX, bw=BW, ba=BA, k=K,
                           signed_activations=True, mvm_limit=M,
                           use_kurtosis_loss=False, unsigned_readout=True).float().eval()
    assert all(getattr(t, "unsigned_readout", False) for t in layer.tiles)
    x = torch.randn(2, layer.in_features_total)
    layer(x)
    out = layer(x)
    assert torch.isfinite(out).all()


def _reference_unsigned_output(tile, x, clamp_codes: bool):
    """Recompute the unsigned readout from the formulas of the appendix."""
    act_q, w_q = tile.activation_quantizer, tile.weight_quantizer
    act_levels = float(act_q.qmax)
    s_x = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / act_levels
    code_x = torch.round(x / s_x).clamp(act_q.qmin, act_q.qmax)

    s_w = w_q.scale.detach().view(-1, 1)
    code_w = torch.round(tile.weight.detach() / s_w).clamp(w_q.qmin, w_q.qmax)

    x_u, w_u = code_x + ZETA, code_w + ZETA
    p_u = torch.nn.functional.linear(x_u, w_u)
    step = tile.in_features * ((1 << tile.bx) - 1) * ((1 << tile.bw) - 1) \
        / ((1 << tile.ba) * tile.k)

    codes = torch.floor(p_u / step)
    if clamp_codes:
        codes = codes.clamp(0, (1 << tile.ba) - 1)
    adc = codes * step

    correction = (ZETA * w_u.sum(dim=1)
                  + ZETA * x_u.sum(dim=-1, keepdim=True)
                  - float(tile.in_features) * ZETA * ZETA)
    return (adc - correction) * s_x * w_q.scale.detach()


def test_unsigned_forward_clamps_the_emitted_code():
    """The converter saturates at 2^ba - 1, as Appendix E states."""
    torch.manual_seed(0)
    tile = QATLinearADC(M, 8, bias=False, bx=BX, bw=BW, ba=BA, k=K,
                        signed_activations=True, use_kurtosis_loss=False).float().eval()
    tile.unsigned_readout = True
    x = torch.randn(4, M)
    tile(x)                                       # initialise the weight scale

    actual = tile(x)
    clamped = _reference_unsigned_output(tile, x, clamp_codes=True)
    unclamped = _reference_unsigned_output(tile, x, clamp_codes=False)

    # The two references must differ, otherwise the test proves nothing
    assert not torch.allclose(clamped, unclamped, rtol=1e-3, atol=1e-3), (
        "no partial sum exceeded full scale; the test input is too small"
    )
    torch.testing.assert_close(actual, clamped, rtol=1e-4, atol=1e-3)


def test_unsigned_and_signed_readouts_differ():
    """Different step and code convention, so the two readouts cannot agree."""
    torch.manual_seed(0)
    kwargs = dict(bias=False, bx=BX, bw=BW, ba=BA, k=K, signed_activations=True,
                  mvm_limit=M, use_kurtosis_loss=False)
    signed = TiledLinearADC(M, 8, unsigned_readout=False, **kwargs).float().eval()
    unsigned = TiledLinearADC(M, 8, unsigned_readout=True, **kwargs).float().eval()
    with torch.no_grad():
        unsigned.tiles[0].weight.copy_(signed.tiles[0].weight)

    x = torch.randn(4, M)
    signed(x), unsigned(x)                       # initialise the weight scales
    assert not torch.allclose(signed(x), unsigned(x), rtol=1e-3, atol=1e-3)


# Per-projection selection of the scaling factor

CANDIDATES = (4, 8, 16, 32, 64)


def select_factor(observed_range: float, m=M, bx=BX, bw=BW, candidates=CANDIDATES):
    """The rule implemented by search_k_per_layer for the unsigned readout."""
    span_at_one = m * ((1 << bx) - 1) * ((1 << bw) - 1)
    lower_bound = span_at_one / (2.0 * max(observed_range, 1e-9))
    chosen = candidates[-1]
    for k in sorted(candidates):
        if k >= lower_bound:
            chosen = k
            break
    return chosen


def full_scale_span(k, m=M, bx=BX, bw=BW):
    return m * ((1 << bx) - 1) * ((1 << bw) - 1) / k


def test_selected_span_brackets_the_measured_range():
    """For an interior grid point, R < span <= 2R."""
    span_at_one = full_scale_span(1)
    for k_true in (8, 16, 32):
        r = span_at_one / (2.0 * k_true)          # makes k_true exactly admissible
        k = select_factor(r)
        span = full_scale_span(k)
        assert span <= 2 * r + 1e-6
        assert span > r
        assert k == k_true


def test_lower_boundary_takes_the_coarsest_candidate():
    """A very wide range needs a span wider than the grid provides."""
    huge = full_scale_span(1)                     # wider than any candidate span
    assert select_factor(huge) == 4


def test_upper_boundary_keeps_the_finest_candidate():
    """A very narrow range cannot be matched, so the finest step is kept."""
    assert select_factor(1.0) == 64


def test_finer_candidates_would_clip_the_measured_range():
    span_at_one = full_scale_span(1)
    r = span_at_one / (2.0 * 16)
    k = select_factor(r)
    assert full_scale_span(2 * k) <= r            # the next finer span no longer exceeds R


# Configuration presets

def test_presets_use_the_unsigned_readout_and_the_reported_hardware():
    for cfg in (BestPTQConfig(), BestPTQKConfig(), BestLoRAKConfig()):
        assert cfg.unsigned_readout is True
        assert (cfg.bx, cfg.bw, cfg.ba, cfg.k, cfg.mvm_limit) == (4, 4, 8, 16, 256)


def test_candidate_grid_is_the_reported_one():
    assert tuple(BestPTQKConfig().k_search_candidates) == CANDIDATES
    assert BestPTQKConfig().k_search_range_percentile == pytest.approx(0.999)
