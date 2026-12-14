"""Kronecker transforms and the channel diagonal."""

import pytest
import torch
import torch.nn as nn

from src.flat_quant import KroneckerTransform, _get_decompose_dim, _reparameterize_ln


def test_factorisation_of_the_reported_widths():
    """2048 -> 32 x 64 and 8192 -> 64 x 128, as used for the MAC counts."""
    assert _get_decompose_dim(2048) == (32, 64)
    assert _get_decompose_dim(8192) == (64, 128)
    for n in (384, 512, 1536, 2048, 5632, 8192):
        a, b = _get_decompose_dim(n)
        assert a * b == n


@pytest.mark.parametrize("add_diag", [False, True])
def test_transform_pair_leaves_the_projection_unchanged(add_diag):
    """T on the input and its inverse-transpose on the weight cancel exactly."""
    torch.manual_seed(0)
    dim, out = 64, 12
    t = KroneckerTransform(dim, add_diag=add_diag)
    if add_diag:
        with torch.no_grad():
            t.diag_scale.copy_(torch.linspace(0.5, 1.5, dim))

    x = torch.randn(5, dim)
    w = torch.randn(out, dim)
    reference = torch.nn.functional.linear(x, w)
    transformed = torch.nn.functional.linear(t(x), t(w, inv_t=True))
    torch.testing.assert_close(transformed, reference, rtol=1e-3, atol=1e-3)


def test_evaluation_mode_matches_training_mode():
    """to_eval_mode() caches the factor matrices; the function must not change."""
    torch.manual_seed(0)
    t = KroneckerTransform(64, add_diag=True)
    x = torch.randn(3, 64)
    before = t(x).detach().clone()
    t.to_eval_mode()
    torch.testing.assert_close(t(x), before, rtol=1e-5, atol=1e-5)


def test_internal_factor_diagonals_are_baked_into_the_matrices():
    """After to_eval_mode() the factor diagonals no longer exist separately."""
    t = KroneckerTransform(64, add_diag=False)
    t.to_eval_mode()
    assert not hasattr(t, "diag_left") and not hasattr(t, "diag_right")
    assert hasattr(t, "matrix_left") and hasattr(t, "matrix_right")


def test_channel_diagonal_folds_into_an_affine_norm():
    """Folding leaves the composed function unchanged and stops applying Gamma."""
    torch.manual_seed(0)
    dim = 8
    norm = nn.LayerNorm(dim)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.8, 1.2, dim))
        norm.bias.zero_()          # the real norms are bias-free (RMSNorm)
    t = KroneckerTransform(dim, add_diag=True)
    with torch.no_grad():
        t.diag_scale.copy_(torch.linspace(0.5, 1.5, dim))

    x = torch.randn(4, dim)
    before = t(norm(x)).detach().clone()

    _reparameterize_ln(norm, t)
    assert t.use_diag is False

    after = t(norm(x))
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)


def test_channel_diagonal_stays_active_without_an_affine_norm():
    """Nothing to absorb into, so the diagonal must keep being applied."""
    norm = nn.LayerNorm(8, elementwise_affine=False)
    t = KroneckerTransform(8, add_diag=True)
    _reparameterize_ln(norm, t)
    assert t.use_diag is True
