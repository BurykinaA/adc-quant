"""Quantisation boundary and post-conversion scale calibration."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from src.adc_calibrator import ADCCalibrator
from src.adc_layers import QATLinearADC, TiledLinearADC
from src.convert import DecoderADCConverter

HIDDEN = 32
INTERMEDIATE = 64
N_BLOCKS = 3
PROJECTIONS_PER_BLOCK = 7


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = nn.LayerNorm(HIDDEN)
        self.post_attention_layernorm = nn.LayerNorm(HIDDEN)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, HIDDEN)
        self.layers = nn.ModuleList([Block() for _ in range(N_BLOCKS)])

    def forward(self, input_ids, attention_mask=None):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class TinyCausalLM(nn.Module):
    """Smallest module tree that satisfies the layout the pipeline expects."""

    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.lm_head = nn.Linear(HIDDEN, 64, bias=False)
        self.config = SimpleNamespace(model_type="tiny", hidden_size=HIDDEN,
                                      max_position_embeddings=128)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids, attention_mask)))


def convert(model):
    return DecoderADCConverter.replace_linear_with_adc(
        model, bx=4, bw=4, ba=8, k=16,
        signed_activations=True,
        exclude_patterns=["embed_tokens", "lm_head", "_orig_attn"],
        mvm_limit=HIDDEN, use_kurtosis_loss=False, kurtosis_weight=0.0,
    )


# Quantisation boundary

def test_exactly_the_seven_projections_per_block_are_converted():
    model = convert(TinyCausalLM())
    counts = DecoderADCConverter.count_adc_layers(model)
    assert counts["adc_linear"] == PROJECTIONS_PER_BLOCK * N_BLOCKS


def test_embeddings_and_language_model_head_stay_dense():
    model = convert(TinyCausalLM())
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, TiledLinearADC)
    assert isinstance(model.model.embed_tokens, nn.Embedding)


def test_norms_are_untouched():
    model = convert(TinyCausalLM())
    for block in model.model.layers:
        assert isinstance(block.input_layernorm, nn.LayerNorm)
        assert isinstance(block.post_attention_layernorm, nn.LayerNorm)


def test_converted_model_still_runs():
    model = convert(TinyCausalLM()).eval()
    out = model(torch.randint(0, 64, (2, 6)))
    assert out.logits.shape == (2, 6, 64)
    assert torch.isfinite(out.logits).all()


# ADC scale calibration

def _loader(n_batches=2, batch=2, seq=6):
    return [
        {"input_ids": torch.randint(0, 64, (batch, seq)),
         "attention_mask": torch.ones(batch, seq, dtype=torch.long)}
        for _ in range(n_batches)
    ]


def test_percentile_calibration_produces_finite_scales():
    torch.manual_seed(0)
    model = convert(TinyCausalLM()).eval()
    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_all(True)

    calibrator = ADCCalibrator(model, method="percentile", bx=4, bw=4)
    calibrator.calibrate(_loader(), num_batches=2)

    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_all(False)

    params = calibrator.compute_optimal_params()
    assert params, "calibration collected no statistics"
    for entry in params.values():
        assert torch.isfinite(torch.tensor(entry["act_scale"])).all()
        assert float(entry["act_scale"]) > 0.0

    calibrator.apply_calibration(params)
    for module in model.modules():
        if isinstance(module, (QATLinearADC, TiledLinearADC)):
            if hasattr(module, "set_quantizer_mode"):
                module.set_quantizer_mode("fixed")
    for module in model.modules():
        if isinstance(module, QATLinearADC):
            assert module.activation_quantizer._mode == "fixed"
            assert module.weight_quantizer._mode == "fixed"


def test_calibration_changes_the_activation_scale():
    torch.manual_seed(0)
    model = convert(TinyCausalLM()).eval()
    tiles = [m for m in model.modules() if isinstance(m, QATLinearADC)]
    before = [float(t.activation_quantizer.scale.reshape(-1)[0]) for t in tiles]

    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_all(True)
    calibrator = ADCCalibrator(model, method="percentile", bx=4, bw=4)
    calibrator.calibrate(_loader(), num_batches=2)
    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_all(False)
    calibrator.apply_calibration(calibrator.compute_optimal_params())

    after = [float(t.activation_quantizer.scale.reshape(-1)[0]) for t in tiles]
    assert any(a != b for a, b in zip(after, before))
