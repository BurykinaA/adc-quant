"""Stage 3 seeds and the converter-free calibration path."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.adc_layers import TiledLinearADC
from src.data import build_lora_dataloader, collate_batch
from src.flat_quant import FlatQuantLinear


class _Pool(Dataset):
    """Ten two-token sequences whose first token is their index."""

    def __len__(self):
        return 10

    def __getitem__(self, index):
        return {"input_ids": [index, index + 1], "attention_mask": [1, 1]}


def _order(loader):
    """The first token of every sequence the loader yields, in order."""
    return [int(ids[0]) for batch in loader for ids in batch["input_ids"]]


def test_without_a_data_seed_the_pool_keeps_corpus_order():
    assert _order(build_lora_dataloader(_Pool(), 4, collate_batch, None)) == list(range(10))


def test_a_data_seed_permutes_the_pool_deterministically():
    first = _order(build_lora_dataloader(_Pool(), 4, collate_batch, 42))
    again = _order(build_lora_dataloader(_Pool(), 4, collate_batch, 42))
    other = _order(build_lora_dataloader(_Pool(), 4, collate_batch, 43))
    assert first == again
    assert sorted(first) == list(range(10))
    assert first != list(range(10))
    assert first != other


def test_a_data_seed_leaves_the_global_generator_alone():
    torch.manual_seed(0)
    before = torch.rand(3)
    torch.manual_seed(0)
    build_lora_dataloader(_Pool(), 4, collate_batch, 42)
    torch.testing.assert_close(torch.rand(3), before)


def _pair(bypass_floor: bool):
    """A FlatQuant training-path layer and the tiled inference layer it mirrors."""
    torch.manual_seed(7)
    linear = nn.Linear(12, 8, bias=True)
    adc_config = {"bx": 4, "bw": 4, "ba": 8, "k": 16, "mvm_limit": 3,
                  "signed_activations": True, "bypass_floor_ste": bypass_floor}
    flat_linear = FlatQuantLinear(linear, w_bits=4, a_bits=4, lwc=False, lac=False,
                                  adc_config=adc_config)
    tiled = TiledLinearADC(in_features=12, out_features=8, bias=True, bx=4, bw=4, ba=8,
                           k=16, signed_activations=True, mvm_limit=3)
    tiled.load_weights(linear)
    for tile in tiled.tiles:
        scales = tile.weight.detach().abs().amax(dim=1).clamp(min=1e-8) / 7.0
        tile.weight_quantizer.scale.data = scales.clone()
        tile.weight_quantizer._scale_initialized = True
    tiled.set_bypass_adc(bypass_floor)
    return flat_linear, tiled


def test_converter_free_training_path_matches_the_bypassed_layer():
    flat_linear, tiled = _pair(bypass_floor=True)
    inputs = torch.randn(2, 5, 12)
    torch.testing.assert_close(tiled(inputs), flat_linear.train_forward(inputs),
                               rtol=1e-5, atol=1e-5)


def test_the_converter_changes_the_training_path():
    """The switch is not a no-op."""
    with_floor, _ = _pair(bypass_floor=False)
    without_floor, _ = _pair(bypass_floor=True)
    inputs = torch.randn(2, 5, 12)
    assert not torch.allclose(with_floor.train_forward(inputs),
                              without_floor.train_forward(inputs))


def test_the_seed_and_reload_flags_are_validated(tmp_path):
    pytest.importorskip("transformers")
    from src.run_pipeline import build_arg_parser, validate_args

    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(["--lora_rank", "0", "--lora_init_seed", "1"]))
    transforms = tmp_path / "flat_quant_transforms.pt"
    transforms.write_bytes(b"stand-in")
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(
            ["--no_flat_quant", "--fq_reload_path", str(transforms)]))
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(["--fq_reload_path", str(tmp_path / "none.pt")]))
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(
            ["--fq_reload_path", str(transforms), "--fq_save_transforms"]))
    args = validate_args(parser, parser.parse_args(
        ["--fq_reload_path", str(transforms), "--lora_data_seed", "43", "--lora_init_seed", "43"]))
    assert args.lora_nsamples == 256
    assert args.lora_teacher_device == "cuda"
