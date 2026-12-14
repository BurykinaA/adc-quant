"""Vision path: mapped projections, transforms, and the Stage 3 residual.

Runs on CPU on a randomly initialised model; nothing is downloaded.
"""

import pytest
import torch
import torch.nn as nn

timm = pytest.importorskip("timm", reason="the vision path needs timm")
pytest.importorskip("torchvision", reason="the vision path needs torchvision")

from src.adc_layers import TiledLinearADC                      # noqa: E402
from src.adc_lora import ResidualLoRATiledLinearADC, apply_adc_lora  # noqa: E402
from src.vit_configs import CONFIG_MAP, build_config           # noqa: E402
from src.vit_flat_quant import (                               # noqa: E402
    FlatQuantViTAttention, FlatQuantViTMlp, apply_flatquant_to_vit,
    reparameterize_vit,
)
from src.vit_pipeline import _replace_linear_with_adc          # noqa: E402

IMG = 32
PATCH = 16
DIM = 64
DEPTH = 2
HEADS = 4
MLP_RATIO = 2
CLASSES = 10

# timm fuses query, key and value into one Linear, so four modules cover six projections
MAPPED_PER_BLOCK = 4


def tiny_vit(**kwargs):
    """A real timm vision transformer, small enough for a CPU test."""
    return timm.models.VisionTransformer(
        img_size=IMG, patch_size=PATCH, embed_dim=DIM, depth=DEPTH,
        num_heads=HEADS, mlp_ratio=MLP_RATIO, num_classes=CLASSES, **kwargs
    ).eval()


def cfg_for(name="ptq", **overrides):
    return build_config(name, mvm_limit=32, **overrides)


def images(n=2):
    return torch.randn(n, 3, IMG, IMG)


def converted_model(cfg=None):
    """Wrappers, folding, then conversion: the order the pipeline uses.

    Folding must come first; after conversion there is no plain weight left.
    """
    cfg = cfg or cfg_for()
    model = apply_flatquant_to_vit(tiny_vit(), adc_config=None)
    reparameterize_vit(model)
    _replace_linear_with_adc(model, cfg)
    return model


# Quantisation boundary

def test_the_five_configurations_of_the_table_exist():
    assert set(CONFIG_MAP) == {
        "fp", "int4_no_adc", "adc_no_calib", "ptq", "ptq_lora"}


def test_reported_converter_geometry_is_the_default():
    cfg = build_config("ptq")
    assert (cfg.bx, cfg.bw, cfg.ba, cfg.k, cfg.mvm_limit) == (4, 4, 8, 16, 256)


@pytest.mark.parametrize("wrapped", [False, True])
def test_exactly_four_projections_per_block_are_converted(wrapped):
    """qkv, proj, fc1 and fc2, with or without the transform wrappers."""
    if wrapped:
        model = converted_model()
    else:
        model = tiny_vit()
        _replace_linear_with_adc(model, cfg_for())

    converted = [n for n, m in model.named_modules() if isinstance(m, TiledLinearADC)]
    assert len(converted) == MAPPED_PER_BLOCK * DEPTH
    for i in range(DEPTH):
        for proj in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
            expected = f"blocks.{i}.{proj}"
            if wrapped:
                expected += ".linear"
            assert expected in converted


def test_patch_embedding_and_classifier_stay_in_floating_point():
    model = tiny_vit()
    _replace_linear_with_adc(model, cfg_for())

    assert isinstance(model.patch_embed.proj, nn.Conv2d)   # never a Linear
    assert isinstance(model.head, nn.Linear)
    assert not isinstance(model.head, TiledLinearADC)


def test_a_distilled_head_is_excluded_too():
    """DeiT keeps a second classifier; the head pattern must cover it."""
    model = tiny_vit()
    model.head_dist = nn.Linear(DIM, CLASSES)
    _replace_linear_with_adc(model, cfg_for())
    assert not isinstance(model.head_dist, TiledLinearADC)


def test_the_retained_attention_module_is_not_converted():
    """The wrapper keeps the original attention for the softmax math."""
    model = converted_model()
    for blk in model.blocks:
        assert isinstance(blk.attn._orig_attn.qkv, nn.Linear)
        assert not isinstance(blk.attn._orig_attn.qkv, TiledLinearADC)


# Transforms

def test_four_transforms_per_block_by_default():
    """Attention input, attention output, MLP input, and the fc2 input."""
    model = apply_flatquant_to_vit(tiny_vit(), adc_config=None)
    for blk in model.blocks:
        assert isinstance(blk.attn, FlatQuantViTAttention)
        assert isinstance(blk.mlp, FlatQuantViTMlp)
        assert blk.attn.ln_trans is not None
        assert blk.attn.proj_trans is not None
        assert blk.mlp.in_trans is not None and blk.mlp.mid_trans is not None


def test_three_transforms_without_the_output_projection_transform():
    """--no_proj_trans reproduces the decoder arrangement."""
    model = apply_flatquant_to_vit(tiny_vit(), adc_config=None, use_proj_trans=False)
    for blk in model.blocks:
        assert blk.attn.proj_trans is None
        assert blk.attn.ln_trans is not None


def test_the_attention_wrapper_accepts_the_block_keyword_arguments():
    """Newer timm blocks call attention with attn_mask and is_causal."""
    model = tiny_vit()
    attn = FlatQuantViTAttention(model.blocks[0].attn, w_bits=4, a_bits=4,
                                 add_diag=True, lwc=False, lac=False,
                                 adc_config=None)
    x = torch.randn(1, 5, DIM)
    with torch.no_grad():
        plain = attn(x)
        with_kwargs = attn(x, attn_mask=None, is_causal=False)
    torch.testing.assert_close(with_kwargs, plain, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_proj_trans", [True, False])
def test_folding_the_attention_transforms_preserves_the_projection(use_proj_trans):
    """The transform on the input and its inverse in the weight cancel."""
    torch.manual_seed(0)
    model = tiny_vit()
    attn = FlatQuantViTAttention(
        model.blocks[0].attn, w_bits=16, a_bits=16, add_diag=True,
        lwc=False, lac=False, adc_config=None, use_proj_trans=use_proj_trans)
    x = torch.randn(2, 5, DIM)

    with torch.no_grad():
        attn._ori_mode = True
        reference = attn(x).clone()          # full precision, no transform
        attn._ori_mode = False
        attn.init_diag_scale()               # non-trivial diagonals
        attn.reparameterize()

        x_t = attn.ln_trans(x)
        out = attn._attn_output(
            x_t, lambda h: nn.functional.linear(
                h, attn.qkv.linear.weight, attn.qkv.linear.bias))
        if use_proj_trans:
            out = attn.proj_trans(out)
        folded = nn.functional.linear(
            out, attn.proj.linear.weight, attn.proj.linear.bias)

    torch.testing.assert_close(folded, reference, rtol=1e-3, atol=1e-3)


def test_folding_the_mlp_transforms_preserves_the_projections():
    """Same check for the MLP: the fc1 input and the fc2 input transforms."""
    torch.manual_seed(0)
    model = tiny_vit()
    mlp = FlatQuantViTMlp(model.blocks[0].mlp, w_bits=16, a_bits=16,
                          add_diag=True, lwc=False, lac=False, adc_config=None)
    x = torch.randn(2, 5, DIM)

    with torch.no_grad():
        mlp._ori_mode = True
        reference = mlp(x).clone()
        mlp._ori_mode = False
        mlp.init_diag_scale()
        mlp.reparameterize()

        h = mlp.act(nn.functional.linear(
            mlp.in_trans(x), mlp.fc1.linear.weight, mlp.fc1.linear.bias))
        folded = nn.functional.linear(
            mlp.mid_trans(h), mlp.fc2.linear.weight, mlp.fc2.linear.bias)

    torch.testing.assert_close(folded, reference, rtol=1e-3, atol=1e-3)


def test_reparameterize_puts_every_transform_in_evaluation_mode():
    model = apply_flatquant_to_vit(tiny_vit(), adc_config=None)
    reparameterize_vit(model)
    for blk in model.blocks:
        for trans in (blk.attn.ln_trans, blk.attn.proj_trans,
                      blk.mlp.in_trans, blk.mlp.mid_trans):
            assert hasattr(trans, "matrix_left") and hasattr(trans, "matrix_right")


# Stage 3 residual

def _install_adapters(model, rank=4, alpha=8.0):
    return apply_adc_lora(
        model, target_modules=["qkv", "proj", "fc1", "fc2"],
        rank=rank, lora_alpha=alpha, mode="residual", layer_indices=None)


def test_one_residual_branch_per_mapped_projection():
    model = converted_model()
    _install_adapters(model)

    branches = [n for n, m in model.named_modules()
                if isinstance(m, ResidualLoRATiledLinearADC)]
    assert len(branches) == MAPPED_PER_BLOCK * DEPTH


def test_the_residual_is_inert_at_initialisation():
    """lora_B starts at zero, so installing the branch changes nothing."""
    torch.manual_seed(0)
    model = converted_model()
    x = images()

    with torch.no_grad():
        model(x)                       # the tile quantizers derive their scales here
        before = model(x).clone()
        _install_adapters(model)
        after = model(x)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "dim,mlp_dim,per_block",
    [(384, 1536, 24_576),    # ViT-S/16 and DeiT-S
     (768, 3072, 49_152)],   # ViT-B/16 and DeiT-B
)
def test_adapter_parameter_count_for_the_reported_widths(dim, mlp_dim, per_block):
    """The count the cost table has to agree with, for a fused qkv."""
    r = 4
    counted = (r * (dim + 3 * dim)          # fused qkv
               + r * (dim + dim)            # attention output
               + r * (dim + mlp_dim)        # fc1
               + r * (mlp_dim + dim))       # fc2
    assert counted == per_block
    assert per_block * 12 == {24_576: 294_912, 49_152: 589_824}[per_block]


def test_installed_adapter_size_matches_the_formula():
    """The formula above, checked against real modules rather than arithmetic."""
    model = converted_model()
    _install_adapters(model, rank=4)

    r, mlp_dim = 4, DIM * MLP_RATIO
    expected = (r * (DIM + 3 * DIM) + r * (DIM + DIM)
                + r * (DIM + mlp_dim) + r * (mlp_dim + DIM))
    trainable = sum(p.numel() for n, p in model.named_parameters()
                    if "lora_" in n)
    assert trainable == expected * DEPTH


# Converter geometry on an encoder tile

def test_converter_step_matches_the_reported_formula():
    """delta = 2 M rho_x rho_w / (2^b_a k), the same identity as the decoder."""
    cfg = cfg_for()
    model = _replace_linear_with_adc(tiny_vit(), cfg)
    rho_x = 2 ** (cfg.bx - 1) - 1
    rho_w = 2 ** (cfg.bw - 1) - 1

    for _, module in model.named_modules():
        if not isinstance(module, TiledLinearADC):
            continue
        for tile in module.tiles:
            expected = (2 * tile.in_features * rho_x * rho_w
                        / ((1 << cfg.ba) * cfg.k))
            assert tile.delta == pytest.approx(expected)


def test_a_projection_is_split_into_tiles_of_the_configured_width():
    cfg = cfg_for()
    model = _replace_linear_with_adc(tiny_vit(), cfg)
    qkv = model.blocks[0].attn.qkv
    assert isinstance(qkv, TiledLinearADC)
    assert qkv.n_tiles == DIM // cfg.mvm_limit
