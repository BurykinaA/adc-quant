"""Straight-through surrogates used by the converter and the code quantisers."""

import torch

from src.grad_functions import floor_ste, round_ste, safe_divide


def test_floor_ste_forward_is_exact_floor():
    x = torch.tensor([-2.5, -0.1, 0.0, 0.7, 3.9])
    torch.testing.assert_close(floor_ste(x), torch.floor(x))


def test_round_ste_forward_is_exact_round():
    x = torch.tensor([-2.5, -0.4, 0.0, 0.5, 3.9])
    torch.testing.assert_close(round_ste(x), torch.round(x))


def test_floor_ste_passes_gradient_through_unchanged():
    """The surrogate derivative of the converter floor is the identity."""
    x = torch.tensor([0.3, 1.8, -2.2], requires_grad=True)
    floor_ste(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_round_ste_passes_gradient_through_unchanged():
    x = torch.tensor([0.3, 1.8, -2.2], requires_grad=True)
    round_ste(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_safe_divide_matches_plain_division():
    x = torch.randn(4, 5)
    scale = torch.rand(4, 1) + 0.5
    torch.testing.assert_close(safe_divide(x, scale), x / scale)


def test_safe_divide_stays_finite_at_a_vanishing_scale():
    x = torch.randn(3, 4, requires_grad=True)
    scale = torch.full((3, 1), 1e-12, requires_grad=True)
    out = safe_divide(x, scale)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(scale.grad).all()
