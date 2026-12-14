# ADC-Quant

Official implementation of **ADC-Quant: ADC-Aware Post-Training Adaptation for Low-Bit Analog LLM Inference**.

ADC-Quant adapts quantized models to finite-resolution ADC readout through transform calibration and a lightweight post-ADC residual. The repository includes language model and vision transformer experiments, as well as the unsigned ADC variant.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10.13, PyTorch 2.8.0, CUDA 12.8, and cuDNN 9.10.2 on an NVIDIA A100 80 GB GPU.

## Quick start

```bash
bash scripts/smoke_test.sh  # ~10 min on GPU
```

A full experiment takes several hours on one A100. The Llama checkpoint requires Hugging Face access approval.

## Reproducing the results

### Language models

Reproduce the main language model results across three seeds:

```bash
SEEDS="42 43 44" bash scripts/run_all_models.sh
```

Or run individual configurations:

```bash
bash scripts/run_fp_reference.sh   # Full precision
bash scripts/run_int4_no_adc.sh    # FlatQuant, no ADC
bash scripts/run_adc_no_calib.sh   # ADC, no calibration
bash scripts/run_adc_quant.sh      # ADC-Quant
```

Set `MODEL` and `SEED` to select the backbone and random seed (default: 42).
Run `run_int4_no_adc.sh` before `run_adc_no_calib.sh` with the same model and seed.

### Ablations

```bash
bash scripts/run_ablations.sh  # Adapter ablations
bash scripts/run_m_sweep.sh    # Tile-width sweep
```

These scripts reproduce the adapter ablations and the tile-width sweep (`M = 256, 512, 1024, 2048`) using the paper's single-seed protocol.

### Unsigned ADC

```bash
bash unsigned/run.sh
```

Evaluates global and per-layer ADC scaling, with and without the post-ADC residual.

### Vision transformers

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/smoke_test_vit.sh                       # Smoke test
MODEL=vit_small_patch16_224 bash scripts/run_vit.sh   # One backbone
bash scripts/run_vit_all.sh                          # All backbones
```

ImageNet must be available locally in the `{train,val}/<class>/*.JPEG` layout.

Results are appended to `outputs/results.json`. Main-table runs use seed-specific output directories.

## Models and datasets

- Language models: `meta-llama/Llama-3.2-1B` (default), `HuggingFaceTB/SmolLM2-1.7B`, `TinyLlama/TinyLlama_v1.1`.
- Text datasets: WikiText-2 (`wikitext-2-raw-v1`) and C4 (`en`, validation).
- Vision models: `vit_small_patch16_224`, `vit_base_patch16_224`, `deit_small_patch16_224`, `deit_base_patch16_224`.
- Vision dataset: ImageNet.

Models and text datasets are downloaded on first use.

## Implementation notes

The default setting is W4A4 with an 8-bit ADC (`M = 256`, `k = 16`). Experiment scripts contain the hyperparameters used in the paper.

```bash
python -m src.run_pipeline --help
```

Set `TEACHER_DEVICE=cpu` to reduce GPU memory usage during Stage 3.

ADC readout is simulated using fake quantization with floor and saturation; no packed INT4 weights or hardware kernels are implemented. Converted layers operate in FP32 and should not be cast to BF16. Conversion is limited to attention and MLP projections.

## Evaluation protocol

- Perplexity: context length 2048, stride 1024, scoring each token once.
- Language model backbones: BF16, including the full-precision reference.
- Model selection: WikiText-2 validation; test, C4, and downstream tasks are reporting only.
- Downstream evaluation: MMLU 5-shot; all other tasks 0-shot.
- Seeds: `--seed` controls transform initialization, `--lora_data_seed` controls Stage 3 data ordering, and `--lora_init_seed` controls adapter initialization. Without `--lora_data_seed`, Stage 3 uses the first 256 calibration sequences.

## Repository structure

```text
src/
  adc_layers.py       ADC simulation and tiled linear layers
  flat_quant.py       Transform calibration (Stages 1–2)
  adc_lora.py         Residual adapters (Stage 3)
  convert.py          Model conversion
  adc_calibrator.py   ADC scale calibration
  run_pipeline.py     Language model pipeline
  vit_*.py            Vision transformer pipeline
  data.py             Data loading
  evaluate.py         Evaluation
unsigned/             Unsigned ADC implementation
scripts/              Experiment scripts
tests/                Unit tests
examples/             Minimal examples
```

## Tests

```bash
bash scripts/run_tests.sh
python examples/minimal_forward.py
```

CPU tests require no model or dataset downloads.

## License

This project is released under the [MIT License](LICENSE).

The calibration code in `src/flat_quant.py` and
`unsigned/core/flat_quant.py` is adapted from
[FlatQuant](https://github.com/ruikangliu/FlatQuant)
and retains its [original MIT license](LICENSES/FlatQuant-MIT.txt).

Pretrained model weights are subject to their respective licenses.
