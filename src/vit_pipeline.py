"""ADC-aware W4A4 quantization of vision transformers on ImageNet.

The decoder recipe applied to timm encoders, reusing ``adc_layers.py``,
``adc_lora.py`` and ``flat_quant.py`` unchanged plus the encoder wrappers in
``vit_flat_quant.py``: Stages 1-2 transform calibration, conversion to
``TiledLinearADC``, percentile converter calibration, optional Stage 3
post-converter residual with CE + KL against the full-precision teacher, and
ImageNet top-1/top-5.

Five configurations, one per row of the vision table: ``fp``, ``int4_no_adc``,
``adc_no_calib``, ``ptq``, ``ptq_lora``.

ImageNet is not downloaded by this package. Set ``IMAGENET_ROOT`` or pass
``--data_dir``.

    python -m src.vit_pipeline --model vit_small_patch16_224 \
        --configs fp int4_no_adc adc_no_calib ptq ptq_lora --k 16
"""

import argparse
import logging
import os
import time

import numpy as np
import timm
import torch
import torch.nn as nn

from .adc_layers import TiledLinearADC
from .adc_lora import apply_adc_lora
from .evaluate import upsert_results_record
from .vit_configs import (
    build_config, ViTADCNoCalibConfig, ViTFPConfig, ViTInt4NoADCConfig,
    ViTPTQLoRAConfig,
)
from .vit_data import ViTImageNetLoaderGenerator, resolve_imagenet_root
from .vit_eval import validate
from .vit_flat_quant import (
    apply_flatquant_to_vit, reparameterize_vit, calibrate_flat_quant_vit,
)
from .vit_lora import calibrate_adc_lora_vit

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def load_vit_model(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading {cfg.model_name} (pretrained) ...")
    model = timm.create_model(cfg.model_name, pretrained=True).to(device).eval()
    n = sum(p.numel() for p in model.parameters())
    logger.info(f"  {n:,} parameters, device={device}")
    return model, device


# The head stays in floating point; _orig_attn holds a second, unused copy of the
# projections that must not be converted
EXCLUDE = ("head", "_orig_attn")


def _replace_linear_with_adc(model, cfg):
    """Replace every mapped ``nn.Linear`` with ``TiledLinearADC``.

    The patch embedding is a Conv2d and is therefore never matched.
    """
    def _replace(module, prefix=""):
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and not any(e in full for e in EXCLUDE):
                adc = TiledLinearADC(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    bias=(child.bias is not None),
                    bx=cfg.bx, bw=cfg.bw, ba=cfg.ba, k=cfg.k,
                    ashift=False, signed_activations=True,
                    mvm_limit=cfg.mvm_limit,
                    use_kurtosis_loss=False,
                )
                adc.load_weights(child)
                setattr(module, name, adc)
            else:
                _replace(child, full)

    _replace(model)
    n_adc = sum(1 for _, m in model.named_modules() if isinstance(m, TiledLinearADC))
    delta0 = next(m.tiles[0].delta for _, m in model.named_modules()
                  if isinstance(m, TiledLinearADC))
    logger.info(f"  Converted {n_adc} projections to TiledLinearADC "
                f"(k={cfg.k}, step delta={delta0:.4f})")
    return model


def _set_bypass_all(model, bypass):
    """Toggle full bypass, a plain linear with no quantization at all.

    Used only for converter calibration, so clean floating-point activations
    reach each tile and the percentile scales reflect the true range.
    """
    for _, m in model.named_modules():
        if isinstance(m, TiledLinearADC):
            m.set_bypass_adc(bypass)
            m.set_bypass_all(bypass)


def _set_bypass_adc_floor(model, bypass):
    """Toggle only the converter floor on every converted layer.

    W4A4 quantization stays active, which is what ``int4_no_adc`` measures;
    ``bypass_all`` is forced False so the quantization path is not short-circuited.
    """
    for _, m in model.named_modules():
        if isinstance(m, TiledLinearADC):
            m.set_bypass_all(False)
            m.set_bypass_adc(bypass)


class _ADCCalibrator:
    """Sets the quantizer scales from percentile statistics collected under a
    clean bypassed forward."""

    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.stats = {}

    def _hook(self, name):
        def hook(module, inp, _out):
            s = self.stats.setdefault(name, {"act": [], "module": module})
            s["act"].append(inp[0].detach().float().abs().max().item())
        return hook

    @torch.no_grad()
    def run(self, loader, device):
        hooks = []
        for name, m in self.model.named_modules():
            if isinstance(m, TiledLinearADC):
                for i, tile in enumerate(m.tiles):
                    hooks.append(tile.register_forward_hook(self._hook(f"{name}.tiles.{i}")))
        self.model.eval()
        for bi, (imgs, _) in enumerate(loader):
            if bi >= self.cfg.num_calibration_batches:
                break
            self.model(imgs.to(device))
        for h in hooks:
            h.remove()
        logger.info(f"  Collected converter statistics for {len(self.stats)} tiles")

    def apply(self):
        q_x = 2 ** (self.cfg.bx - 1) - 1
        q_w = 2 ** (self.cfg.bw - 1) - 1
        updated = 0
        for name, m in self.model.named_modules():
            if not isinstance(m, TiledLinearADC):
                continue
            for i, tile in enumerate(m.tiles):
                key = f"{name}.tiles.{i}"
                if key not in self.stats:
                    continue
                act = np.array(self.stats[key]["act"])
                if self.cfg.calibration_method == "percentile":
                    act_scale = np.percentile(act, 99.9) / q_x
                else:
                    act_scale = act.max() / q_x
                act_scale = max(float(act_scale), 1e-8)
                if hasattr(tile, "activation_quantizer"):
                    tile.activation_quantizer.scale.data.fill_(act_scale)
                aq = tile.weight_quantizer
                w = tile.weight.detach().float()
                per_ch = w.abs().max(dim=1)[0].clamp(min=1e-6) / q_w
                aq.scale.data = per_ch.to(aq.scale.device)
                updated += 1
        logger.info(f"  Applied calibration scales to {updated} tiles")


def _fq_cache_key(cfg):
    import hashlib
    # use_adc is deliberately not in the key: int4_no_adc and ptq share one trained
    # model and differ only by the evaluation-time floor bypass
    s = (f"{cfg.model_name}_{cfg.fq_epochs}_{cfg.fq_stage_b_epochs}_{cfg.fq_nsamples}"
         f"_{cfg.fq_lr}_{cfg.bx}_{cfg.bw}_{cfg.ba}_{cfg.k}_{cfg.mvm_limit}"
         f"_{int(cfg.use_proj_trans)}")
    return hashlib.md5(s.encode()).hexdigest()[:10]


def convert_and_calibrate(model, loader, cfg, device):
    """Convert the mapped projections and calibrate the converter scales."""
    logger.info("--- convert the mapped projections ---")
    model = _replace_linear_with_adc(model, cfg).to(device)

    logger.info("--- converter calibration (percentile scales) ---")
    _set_bypass_all(model, True)   # Clean forward to collect activation statistics
    calibrator = _ADCCalibrator(model, cfg)
    calibrator.run(loader, device)
    _set_bypass_all(model, False)
    calibrator.apply()

    for _, m in model.named_modules():
        if hasattr(m, "set_quantizer_mode"):
            m.set_quantizer_mode("fixed")
    return model


def apply_flatquant(model, loader, cfg, device, cache_dir=None):
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"stage12_{_fq_cache_key(cfg)}.pt")
        if os.path.exists(cache_path):
            logger.info(f"Loading cached Stages 1-2 checkpoint: {cache_path}")
            return torch.load(cache_path, weights_only=False, map_location=device).to(device)
        logger.info(f"Stages 1-2 cache miss, will save to {cache_path}")

    # Transforms are always trained through the converter path; int4_no_adc bypasses
    # only the floor at evaluation, so the floor is the sole train-eval difference
    fq_adc_config = dict(bx=cfg.bx, bw=cfg.bw, ba=cfg.ba, k=cfg.k,
                         mvm_limit=cfg.mvm_limit, signed_activations=True)

    logger.info("--- apply the transform wrappers ---")
    model = apply_flatquant_to_vit(
        model, w_bits=cfg.fq_w_bits, a_bits=cfg.fq_a_bits,
        add_diag=cfg.fq_add_diag, lwc=cfg.fq_lwc, lac=cfg.fq_lac,
        adc_config=fq_adc_config, use_proj_trans=cfg.use_proj_trans)

    logger.info(f"--- Stage 1 ({cfg.fq_epochs} epochs, lr={cfg.fq_lr}, "
                f"nsamples={cfg.fq_nsamples}) ---")
    model = calibrate_flat_quant_vit(
        model, loader, device, nsamples=cfg.fq_nsamples, cali_bsz=cfg.fq_cali_bsz,
        epochs=cfg.fq_epochs, flat_lr=cfg.fq_lr,
        add_diag=cfg.fq_add_diag, lwc=cfg.fq_lwc, lac=cfg.fq_lac,
        propagate_quant_inputs=False, diag_attn=False, diag_mlp=True)

    if cfg.fq_stage_b_epochs > 0:
        logger.info(f"--- Stage 2 ({cfg.fq_stage_b_epochs} epochs, "
                    f"lr={cfg.fq_lr * 0.1}, mu={cfg.fq_stage_b_prop_alpha}) ---")
        model = calibrate_flat_quant_vit(
            model, loader, device, nsamples=cfg.fq_nsamples, cali_bsz=cfg.fq_cali_bsz,
            epochs=cfg.fq_stage_b_epochs, flat_lr=cfg.fq_lr * 0.1,
            add_diag=cfg.fq_add_diag, lwc=cfg.fq_lwc, lac=cfg.fq_lac,
            propagate_quant_inputs=True, propagate_quant_alpha=cfg.fq_stage_b_prop_alpha,
            diag_attn=cfg.fq_stage_b_diag_attn, diag_mlp=True)

    logger.info("--- fold the transforms into the weights ---")
    model = model.to(device)
    model = reparameterize_vit(model)

    model = convert_and_calibrate(model, loader, cfg, device)

    if cache_path:
        logger.info(f"Saving the Stages 1-2 checkpoint to cache: {cache_path}")
        torch.save(model, cache_path)
    return model


def apply_lora(model, loader_gen, cfg, device):
    logger.info(f"--- Stage 3 (rank={cfg.lora_rank}, alpha={cfg.lora_alpha}, "
                f"targets={list(cfg.lora_target_modules)}) ---")
    model = apply_adc_lora(
        model, target_modules=list(cfg.lora_target_modules),
        rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
        mode=cfg.lora_mode, layer_indices=None)
    # Stage 3 backpropagates through the converter graph, so the transform-calibration
    # batch size exhausts device memory
    lora_loader = loader_gen.calib_loader(
        num=cfg.lora_nsamples, batch_size=cfg.lora_cali_bsz)
    model = calibrate_adc_lora_vit(
        model, lora_loader, device,
        nsamples=cfg.lora_nsamples,
        epochs=cfg.lora_epochs, lora_lr=cfg.lora_lr,
        lora_loss=cfg.lora_loss,
        teacher_model_name=cfg.model_name if cfg.lora_loss == "ce_kl" else None,
        kl_weight=cfg.lora_kl_weight, kl_temperature=cfg.lora_kl_temperature)
    return model


def run_evaluation(model, val_loader, cfg, device):
    _, top1, top5 = validate(val_loader, model, device=device, desc=cfg.name)
    return {"top1": top1, "top5": top5}


def run_config(cfg, cache_dir=None):
    logger.info("\n" + "=" * 70 + f"\nCONFIG: {cfg.name}  (model={cfg.model_name})\n" + "=" * 70)
    t0 = time.time()
    torch.manual_seed(cfg.seed)

    model, device = load_vit_model(cfg)
    loader_gen = ViTImageNetLoaderGenerator(
        cfg.data_dir, model, val_batch_size=cfg.val_batch_size,
        calib_batch_size=getattr(cfg, "fq_cali_bsz", 32), num_workers=cfg.num_workers)
    val_loader = loader_gen.val_loader(portion=cfg.val_portion)

    if isinstance(cfg, ViTFPConfig):
        results = run_evaluation(model, val_loader, cfg, device)
    elif isinstance(cfg, ViTADCNoCalibConfig):
        calib_loader = loader_gen.calib_loader(num=cfg.fq_nsamples)
        model = convert_and_calibrate(model, calib_loader, cfg, device)
        results = run_evaluation(model, val_loader, cfg, device)
    else:
        calib_loader = loader_gen.calib_loader(num=cfg.fq_nsamples)
        model = apply_flatquant(model, calib_loader, cfg, device, cache_dir=cache_dir)

        if isinstance(cfg, ViTInt4NoADCConfig):
            logger.info("Evaluating W4A4 with the converter floor bypassed")
            # bypass_all would short-circuit to a plain linear, which is not a W4A4 measurement
            _set_bypass_adc_floor(model, True)
            results = run_evaluation(model, val_loader, cfg, device)
            _set_bypass_adc_floor(model, False)
        elif isinstance(cfg, ViTPTQLoRAConfig):
            model = apply_lora(model, loader_gen, cfg, device)
            results = run_evaluation(model, val_loader, cfg, device)
        else:  # ViTPTQConfig
            results = run_evaluation(model, val_loader, cfg, device)

    results["config"] = cfg.name
    results["model"] = cfg.model_name
    results["k"] = cfg.k
    results["mvm_limit"] = cfg.mvm_limit
    results["bx"] = cfg.bx
    results["bw"] = cfg.bw
    results["ba"] = cfg.ba
    results["use_proj_trans"] = cfg.use_proj_trans
    results["val_portion"] = cfg.val_portion
    results["seed"] = cfg.seed
    logger.info(f"Config '{cfg.name}' finished in {(time.time() - t0) / 60:.1f} min: "
                f"top1={results['top1']:.2f} top5={results['top5']:.2f}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def print_table(all_results):
    hdr = f"{'Config':<20} {'Model':<24} {'k':>3} {'Top-1':>7} {'Top-5':>7}"
    print("\n" + "=" * len(hdr)); print(hdr); print("-" * len(hdr))
    for r in all_results.values():
        if "error" in r:
            print(f"{r.get('config', '?'):<20} ERROR: {r['error']}")
            continue
        print(f"{r['config']:<20} {r['model']:<24} {r['k']:>3} "
              f"{r['top1']:>7.2f} {r['top5']:>7.2f}")
    print("=" * len(hdr) + "\n")


CONFIG_CHOICES = ["fp", "int4_no_adc", "adc_no_calib", "ptq", "ptq_lora"]


def main():
    p = argparse.ArgumentParser(
        description="ADC-aware W4A4 quantization of vision transformers")
    p.add_argument("--configs", nargs="+", default=CONFIG_CHOICES,
                   choices=CONFIG_CHOICES,
                   help="one per row of the vision table")
    p.add_argument("--model", default="vit_small_patch16_224",
                   help="timm model name, e.g. vit_small_patch16_224 or "
                        "deit_base_patch16_224")
    p.add_argument("--k", type=int, default=16, help="converter scaling factor k")
    p.add_argument("--no_proj_trans", action="store_true",
                   help="quantize the attention output projection without a "
                        "transform, as the decoder path does")
    p.add_argument("--data_dir", default=None,
                   help="ImageNet root; defaults to $IMAGENET_ROOT")
    p.add_argument("--val_portion", type=float, default=1.0,
                   help="fraction of the validation split, as a strided subset, "
                        "for a fast check")
    p.add_argument("--val_batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true",
                   help="shrink calibration to a few epochs and samples")
    p.add_argument("--fq_epochs", type=int, default=None,
                   help="override the Stage 1 epoch count")
    p.add_argument("--fq_stage_b_epochs", type=int, default=None,
                   help="override the Stage 2 epoch count; 0 skips Stage 2")
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--results_json_path", default=None,
                   help="shared results file; defaults to <output_dir>/results.json")
    p.add_argument("--run_name", default=None,
                   help="prefix for the record keys in the results file")
    p.add_argument("--fq_cache_dir", default=None,
                   help="Stages 1-2 checkpoint cache; "
                        "defaults to <output_dir>/vit_fq_cache")
    p.add_argument("--no_fq_cache", action="store_true")
    args = p.parse_args()

    resolve_imagenet_root(args.data_dir)  # Fail fast if ImageNet is missing
    cache_dir = (None if args.no_fq_cache
                 else args.fq_cache_dir or os.path.join(args.output_dir, "vit_fq_cache"))
    results_path = args.results_json_path or os.path.join(args.output_dir, "results.json")
    run_prefix = args.run_name or args.model

    all_results = {}
    for name in args.configs:
        cfg = build_config(
            name, model_name=args.model, k=args.k, data_dir=args.data_dir,
            val_portion=args.val_portion, val_batch_size=args.val_batch_size,
            num_workers=args.num_workers, output_dir=args.output_dir,
            seed=args.seed, use_proj_trans=not args.no_proj_trans)
        if args.smoke and hasattr(cfg, "apply_smoke"):
            cfg.apply_smoke()
        # Explicit epoch overrides win over --smoke
        if args.fq_epochs is not None and hasattr(cfg, "fq_epochs"):
            cfg.fq_epochs = args.fq_epochs
        if args.fq_stage_b_epochs is not None and hasattr(cfg, "fq_stage_b_epochs"):
            cfg.fq_stage_b_epochs = args.fq_stage_b_epochs
        try:
            record = run_config(cfg, cache_dir=cache_dir)
        except Exception as exc:                      # noqa: BLE001
            logger.error(f"Config '{name}' failed: {exc}", exc_info=True)
            all_results[name] = {"config": name, "error": str(exc)}
            continue
        all_results[name] = record
        upsert_results_record(results_path, dict(record, run_name=f"{run_prefix}_{name}"))

    print_table(all_results)


if __name__ == "__main__":
    main()
