"""ADC-Quant reference pipeline.

One invocation performs, in order:

  Stage 1   clean-objective calibration of the Kronecker transforms and the MLP
            channel diagonals
  Stage 2   ADC-state propagated calibration with the attention diagonals
  ---       reparameterisation, conversion of the mapped projections to tiled
            ADC layers, calibration of the ADC activation/weight scales
  Stage 3   post-ADC residual (LoRA) adaptation against a frozen full-precision
            teacher
  ---       sliding-window perplexity and the downstream harness

`--eval_pre_lora` additionally evaluates the Stages 1-2 checkpoint before Stage 3,
so a single run yields both converter-enabled rows of the main table.

Run as a module so that the relative imports resolve:

    python -m src.run_pipeline --help
"""

import argparse
import json
import logging
import os
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .adc_calibrator import ADCCalibrator
from .adc_layers import QATLinearADC, TiledLinearADC
from .adc_lora import apply_adc_lora, calibrate_adc_lora
from .convert import DecoderADCConverter
from .data import (
    build_lora_dataloader,
    collate_batch,
    limit_sliding_window_encodings,
    load_and_tokenize_for_sliding_window,
    load_dataset_by_name,
    prepare_dataset_for_lm,
)
from .evaluate import (
    PAPER_LM_EVAL_TASKS,
    compute_perplexity_sliding_window,
    run_lm_evaluation,
    upsert_results_record,
)
from .flat_quant import (
    apply_flatquant_to_model,
    calibrate_flat_quant,
    load_flat_transforms,
    reparameterize_model as fq_reparameterize_model,
    save_flat_transforms,
    validate_model_layout,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

ALL_PROJECTIONS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# =========================================================================
# Command line
# =========================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ADC-aware post-training adaptation for low-bit analog inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("model and bookkeeping")
    g.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B",
                   help="Hugging Face identifier of a gated decoder checkpoint")
    g.add_argument("--output_dir", type=str, default="./outputs")
    g.add_argument("--results_json_path", type=str, default=None,
                   help="Append/update one record per run in this JSON file")
    g.add_argument("--run_name", type=str, default=None)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--torch_dtype", type=str, default="bfloat16", choices=sorted(DTYPES))

    g = p.add_argument_group("converter hardware configuration")
    g.add_argument("--bx", type=int, default=4, help="activation code width b_x")
    g.add_argument("--bw", type=int, default=4, help="weight code width b_w")
    g.add_argument("--ba", type=int, default=8, help="ADC width b_a")
    g.add_argument("--k", type=int, default=16, help="ADC scaling factor k")
    g.add_argument("--mvm_limit", type=int, default=256, help="tile width M")
    g.add_argument("--activation_quant", type=str, default="symmetric",
                   choices=["symmetric", "asymmetric"],
                   help="symmetric = signed readout (the configuration of the paper)")

    g = p.add_argument_group("Stages 1-2: transform calibration")
    g.add_argument("--no_flat_quant", action="store_true",
                   help="Skip Stages 1-2 entirely; converts and evaluates an "
                        "uncalibrated converter model")
    g.add_argument("--fq_w_bits", type=int, default=4)
    g.add_argument("--fq_a_bits", type=int, default=4)
    g.add_argument("--fq_nsamples", type=int, default=1024)
    g.add_argument("--fq_cali_bsz", type=int, default=16)
    g.add_argument("--fq_epochs", type=int, default=30, help="Stage 1 epochs")
    g.add_argument("--fq_lr", type=float, default=5e-3,
                   help="Stage 1 learning rate; Stage 2 uses a tenth of it")
    g.add_argument("--fq_no_lwc", action="store_true", help="disable learnable weight clipping")
    g.add_argument("--fq_no_lac", action="store_true", help="disable learnable activation clipping")
    g.add_argument("--fq_no_diag", action="store_true", help="disable the channel diagonals")
    g.add_argument("--fq_diag_attn", action="store_true", help="Stage 1: train attention diagonals")
    g.add_argument("--fq_diag_mlp", action="store_true", help="Stage 1: train MLP diagonals")
    g.add_argument("--fq_stage_b_epochs", type=int, default=10, help="Stage 2 epochs; 0 disables Stage 2")
    g.add_argument("--fq_stage_b_prop_alpha", type=float, default=0.5,
                   help="mixing coefficient mu of the Stage 2 objective")
    g.add_argument("--fq_stage_b_diag_attn", action="store_true", help="Stage 2: train attention diagonals")
    g.add_argument("--fq_stage_b_diag_mlp", action="store_true", help="Stage 2: train MLP diagonals")
    g.add_argument("--fq_save_transforms", action="store_true")
    g.add_argument("--fq_bypass_adc_floor", action="store_true",
                   help="Calibrate the transforms without a converter: the tiled "
                        "integer MVM skips the floor/clamp (the digital reference)")
    g.add_argument("--fq_reload_path", type=str, default=None,
                   help="Load transforms saved by --fq_save_transforms and skip Stages 1-2")

    g = p.add_argument_group("ADC scale calibration")
    g.add_argument("--calibration_dataset", type=str, default="wikitext2", choices=["wikitext2", "c4"])
    g.add_argument("--calibration_method", type=str, default="percentile",
                   choices=["minmax", "percentile", "mse"])
    g.add_argument("--calibration_max_length", type=int, default=512)
    g.add_argument("--calibration_batch_size", type=int, default=4)
    g.add_argument("--num_calibration_batches", type=int, default=100)

    g = p.add_argument_group("Stage 3: post-ADC residual")
    g.add_argument("--lora_rank", type=int, default=4, help="0 disables Stage 3")
    g.add_argument("--lora_alpha", type=float, default=8.0)
    g.add_argument("--lora_target_modules", nargs="+", default=ALL_PROJECTIONS)
    g.add_argument("--lora_layer_indices", nargs="+", type=int, default=None,
                   help="Restrict the residual to these decoder blocks")
    g.add_argument("--lora_mode", type=str, default="residual", choices=["residual", "pre_adc"])
    g.add_argument("--lora_loss", type=str, default="ce_kl", choices=["ce", "ce_kl"])
    g.add_argument("--lora_kl_weight", type=float, default=0.5)
    g.add_argument("--lora_kl_temperature", type=float, default=2.0)
    g.add_argument("--lora_epochs", type=int, default=5)
    g.add_argument("--lora_lr", type=float, default=1e-4)
    g.add_argument("--lora_nsamples", type=int, default=256,
                   help="Sequences of the calibration pool the residual trains on")
    g.add_argument("--lora_microbatch_size", type=int, default=None)
    g.add_argument("--lora_gradient_accumulation_steps", type=int, default=1)
    g.add_argument("--lora_data_seed", type=int, default=None,
                   help="Permute the residual's calibration pool with this seed; "
                        "None keeps corpus order")
    g.add_argument("--lora_init_seed", type=int, default=None,
                   help="Reseed the generators right before the adapters are created")
    g.add_argument("--lora_teacher_device", type=str, default="cuda", choices=["cuda", "cpu"],
                   help="Where the frozen teacher of the KL term runs; cuda means the "
                        "student's device")

    g = p.add_argument_group("evaluation")
    g.add_argument("--eval_datasets", nargs="+", default=["wikitext2"], choices=["wikitext2", "c4"])
    g.add_argument("--eval_split", type=str, default="test")
    g.add_argument("--max_length", type=int, default=2048, help="context window")
    g.add_argument("--stride", type=int, default=1024)
    g.add_argument("--max_eval_samples", type=int, default=1000,
                   help="Documents taken from C4 in streaming order")
    g.add_argument("--max_eval_windows", type=int, default=None,
                   help="Sliding-window cap; smoke runs only")
    g.add_argument("--fp_only_eval", action="store_true",
                   help="Evaluate the unquantised model and exit")
    g.add_argument("--eval_pre_lora", action="store_true",
                   help="Evaluate the Stages 1-2 checkpoint before Stage 3")
    g.add_argument("--run_no_adc_eval", action="store_true",
                   help="Additionally evaluate with the converter bypassed")
    g.add_argument("--adc_off_eval_only", action="store_true",
                   help="Keep integer quantisation but bypass the converter for the final eval")
    g.add_argument("--run_lm_eval", action="store_true")
    g.add_argument("--lm_eval_tasks", nargs="+", default=PAPER_LM_EVAL_TASKS,
                   choices=PAPER_LM_EVAL_TASKS)
    g.add_argument("--lm_eval_batch_size", type=str, default="auto")
    g.add_argument("--lm_eval_limit", type=float, default=None,
                   help="Per-task example cap; smoke runs only")
    return p


# =========================================================================
# Helpers
# =========================================================================

def validate_args(parser, args):
    """Reject flag combinations the pipeline cannot honour."""
    if args.lora_init_seed is not None and args.lora_rank <= 0:
        parser.error("--lora_init_seed requires --lora_rank > 0")
    if args.fq_reload_path and args.no_flat_quant:
        parser.error("--fq_reload_path loads FlatQuant transforms; drop --no_flat_quant")
    if args.fq_reload_path and not os.path.isfile(args.fq_reload_path):
        parser.error(f"--fq_reload_path not found: {args.fq_reload_path}")
    if args.fq_reload_path and args.fq_save_transforms:
        parser.error("--fq_reload_path does not retrain the transforms, so there is "
                     "nothing new to save; drop --fq_save_transforms")
    if args.adc_off_eval_only and args.run_no_adc_eval:
        parser.error("--adc_off_eval_only already evaluates with the converter bypassed")
    return args


def seed_adapter_initialization(seed: int) -> None:
    """Reseed right before the adapters are created.

    The lm-eval pass before Stage 3 reseeds torch to 1234, so without this every
    run would start from the same adapters.
    """
    set_seed(int(seed))


def build_calibration_dataset(tokenizer, args):
    """The calibration pool shared by Stages 1-2, ADC calibration and Stage 3."""
    logger.info("Loading %s for calibration", args.calibration_dataset.upper())
    raw = load_dataset_by_name(args.calibration_dataset, split="train")
    dataset = prepare_dataset_for_lm(
        raw,
        tokenizer,
        max_length=args.calibration_max_length,
        max_samples=2000,
        min_text_length=50,
        streaming=(args.calibration_dataset == "c4"),
    )
    logger.info("Calibration dataset: %d sequences", len(dataset))
    return dataset


def calibrate_transforms(model, calibration_loader, device, args, torch_dtype):
    """Stages 1-2: the Kronecker transforms and the channel diagonals."""
    add_diag = not args.fq_no_diag
    lwc = not args.fq_no_lwc
    lac = not args.fq_no_lac
    logger.info("=" * 72)
    logger.info("STAGE 1: transform calibration on clean inputs%s",
                " (converter-free: floor/clamp bypassed)" if args.fq_bypass_adc_floor else "")
    logger.info("=" * 72)
    # Neither diagonal flag: train both groups
    stage_a_diag_attn = (not args.fq_diag_attn and not args.fq_diag_mlp) or args.fq_diag_attn
    stage_a_diag_mlp = (not args.fq_diag_attn and not args.fq_diag_mlp) or args.fq_diag_mlp
    model = calibrate_flat_quant(
        model,
        dataloader=calibration_loader,
        device=device,
        nsamples=args.fq_nsamples,
        cali_bsz=args.fq_cali_bsz,
        epochs=args.fq_epochs,
        flat_lr=args.fq_lr,
        add_diag=add_diag,
        lwc=lwc,
        lac=lac,
        penalty_projections=["o_proj", "down_proj"],
        propagate_quant_inputs=False,
        diag_attn=stage_a_diag_attn,
        diag_mlp=stage_a_diag_mlp,
        diag_mlp_up=True,
        diag_mlp_down=True,
        amp_dtype=torch_dtype,
    )

    if args.fq_stage_b_epochs > 0:
        # Stage 2 defaults to the Stage 1 diagonal selection
        sb_neither = not args.fq_stage_b_diag_attn and not args.fq_stage_b_diag_mlp
        sb_diag_attn = stage_a_diag_attn if sb_neither else args.fq_stage_b_diag_attn
        sb_diag_mlp = stage_a_diag_mlp if sb_neither else args.fq_stage_b_diag_mlp
        logger.info("=" * 72)
        logger.info("STAGE 2: propagated calibration, mu=%.2f, diag_attn=%s, diag_mlp=%s",
                    args.fq_stage_b_prop_alpha, sb_diag_attn, sb_diag_mlp)
        logger.info("=" * 72)
        model = calibrate_flat_quant(
            model,
            dataloader=calibration_loader,
            device=device,
            nsamples=args.fq_nsamples,
            cali_bsz=args.fq_cali_bsz,
            epochs=args.fq_stage_b_epochs,
            flat_lr=args.fq_lr * 0.1,          # a tenth of the Stage 1 rate
            add_diag=add_diag,
            lwc=lwc,
            lac=lac,
            penalty_projections=["o_proj", "down_proj"],
            propagate_quant_inputs=True,
            propagate_quant_alpha=args.fq_stage_b_prop_alpha,
            diag_attn=sb_diag_attn,
            diag_mlp=sb_diag_mlp,
            diag_mlp_up=True,
            diag_mlp_down=True,
            amp_dtype=torch_dtype,
        )
    return model


def evaluate_perplexity(model, tokenizer, device, args, desc):
    """Sliding-window perplexity over every requested evaluation corpus."""
    model.eval()
    metrics = {}
    for dataset_name in args.eval_datasets:
        encodings = load_and_tokenize_for_sliding_window(
            dataset_name,
            args.eval_split,
            tokenizer,
            max_samples=args.max_eval_samples if dataset_name == "c4" else None,
        )
        if encodings is None:
            logger.warning("Skipping %s for %s (dataset unavailable)", desc, dataset_name)
            continue
        encodings = limit_sliding_window_encodings(
            encodings, args.max_length, args.stride, args.max_eval_windows
        )
        metrics[dataset_name] = compute_perplexity_sliding_window(
            model, encodings, device,
            max_length=args.max_length, stride=args.stride,
            desc=f"{desc} {dataset_name}",
        )
        logger.info("%s -> %s perplexity: %.4f", desc, dataset_name.upper(),
                    metrics[dataset_name]["perplexity"])
    return metrics


def set_bypass_adc(model, bypass: bool):
    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_adc(bypass)


def set_bypass_all(model, bypass: bool):
    for module in model.modules():
        if isinstance(module, TiledLinearADC):
            module.set_bypass_all(bypass)


def record(args, layout_info, stage, results):
    if not args.results_json_path:
        return
    short = args.model_name.split("/")[-1]
    payload = {
        "run_name": args.run_name or f"{short}_{stage}",
        "timestamp": datetime.now().isoformat(),
        "status": "success",
        "model_name": args.model_name,
        "model_type": layout_info["model_type"],
        "stage": stage,
        "config": {
            "torch_dtype": args.torch_dtype,
            "bx": args.bx, "bw": args.bw, "ba": args.ba, "k": args.k,
            "mvm_limit": args.mvm_limit,
            "activation_quant": args.activation_quant,
            "flat_quant": not args.no_flat_quant,
            "fq_w_bits": args.fq_w_bits, "fq_a_bits": args.fq_a_bits,
            "fq_nsamples": args.fq_nsamples, "fq_epochs": args.fq_epochs,
            "fq_lr": args.fq_lr,
            "fq_stage_b_epochs": args.fq_stage_b_epochs,
            "fq_stage_b_prop_alpha": args.fq_stage_b_prop_alpha,
            "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
            "lora_target_modules": list(args.lora_target_modules),
            "lora_layer_indices": args.lora_layer_indices,
            "lora_mode": args.lora_mode, "lora_loss": args.lora_loss,
            "lora_epochs": args.lora_epochs, "lora_lr": args.lora_lr,
            "eval_datasets": list(args.eval_datasets),
            "eval_split": args.eval_split,
            "max_length": args.max_length, "stride": args.stride,
            "max_eval_samples": args.max_eval_samples,
            "max_eval_windows": args.max_eval_windows,
            "seed": args.seed,
            "fq_bypass_adc_floor": args.fq_bypass_adc_floor,
            "fq_reload_path": args.fq_reload_path,
            "lora_nsamples": args.lora_nsamples,
            "lora_microbatch_size": args.lora_microbatch_size,
            "lora_gradient_accumulation_steps": args.lora_gradient_accumulation_steps,
            "lora_data_seed": args.lora_data_seed,
            "lora_init_seed": args.lora_init_seed,
            "lora_teacher_device": args.lora_teacher_device,
            "calibration_batch_size": args.calibration_batch_size,
            "lm_eval_batch_size": args.lm_eval_batch_size,
        },
        "results": results,
    }
    upsert_results_record(args.results_json_path, payload)


# =========================================================================
# Pipeline
# =========================================================================

def main():
    parser = build_arg_parser()
    args = validate_args(parser, parser.parse_args())
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    torch_dtype = DTYPES[args.torch_dtype]

    # ---- model -----------------------------------------------------------
    logger.info("Loading causal LM: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if hasattr(model, "device"):
        device = model.device
    logger.info("Model loaded with dtype=%s on %s", torch_dtype, device)

    layout_info = validate_model_layout(model)
    logger.info("Validated decoder layout: type=%s, layers=%d, attention=%s, mlp=%s",
                layout_info["model_type"], layout_info["num_layers"],
                layout_info["attention_class"], layout_info["mlp_class"])

    # ---- full-precision reference and exit -------------------------------
    if args.fp_only_eval:
        logger.info("=" * 72)
        logger.info("FULL-PRECISION REFERENCE EVALUATION")
        logger.info("=" * 72)
        ppl = evaluate_perplexity(model, tokenizer, device, args, "FP")
        downstream = {}
        if args.run_lm_eval:
            downstream = run_lm_evaluation(
                model, tokenizer, device,
                tasks=args.lm_eval_tasks,
                batch_size=args.lm_eval_batch_size,
                limit=args.lm_eval_limit,
                stage="fp",
            )
        record(args, layout_info, "fp", {
            **{f"ppl_fp_{d}": float(m["perplexity"]) for d, m in ppl.items()},
            "downstream_fp": downstream,
        })
        return

    signed_activations = (args.activation_quant == "symmetric")
    calibration_dataset = build_calibration_dataset(tokenizer, args)
    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=args.calibration_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    # Stage 3 uses the same pool; --lora_data_seed permutes it so seeds differ in data
    lora_loader = build_lora_dataloader(
        calibration_dataset, args.calibration_batch_size, collate_batch, args.lora_data_seed
    )
    if args.lora_data_seed is not None:
        logger.info("Residual calibration pool permuted with --lora_data_seed %d",
                    args.lora_data_seed)

    # ---- Stages 1-2 ------------------------------------------------------
    if not args.no_flat_quant:
        adc_config = {
            "bx": args.bx, "bw": args.bw, "ba": args.ba, "k": args.k,
            "mvm_limit": args.mvm_limit,
            "signed_activations": signed_activations,
            "bypass_floor_ste": args.fq_bypass_adc_floor,
        }
        model = apply_flatquant_to_model(
            model,
            w_bits=args.fq_w_bits,
            a_bits=args.fq_a_bits,
            add_diag=not args.fq_no_diag,
            lwc=not args.fq_no_lwc,
            lac=not args.fq_no_lac,
            adc_config=adc_config,
        )
        if args.fq_reload_path:
            logger.info("Loading FlatQuant transforms from %s; Stages 1-2 are skipped",
                        args.fq_reload_path)
            model = load_flat_transforms(model, args.fq_reload_path)
        else:
            model = calibrate_transforms(model, calibration_loader, device, args, torch_dtype)
            if args.fq_save_transforms:
                path = os.path.join(args.output_dir, "flat_quant_transforms.pt")
                save_flat_transforms(model, path)
                logger.info("Saved transforms to %s", path)

        model = model.to(device)
        # Fold the weight-side inverse and the diagonals into the weights; the
        # activation-side transforms stay live, so the wrappers are kept.
        model = fq_reparameterize_model(model)
    else:
        logger.info("Skipping Stages 1-2 (--no_flat_quant): uncalibrated converter model")

    # ---- convert the mapped projections ----------------------------------
    logger.info("=" * 72)
    logger.info("Converting mapped projections to tiled ADC layers")
    logger.info("=" * 72)
    model = DecoderADCConverter.replace_linear_with_adc(
        model,
        bx=args.bx,
        bw=args.bw,
        ba=args.ba,
        k=args.k,
        ashift=False,
        signed_activations=signed_activations,
        exclude_patterns=["embed_tokens", "lm_head", "_orig_attn"],
        mvm_limit=args.mvm_limit,
        use_kurtosis_loss=False,
        kurtosis_weight=0.0,
        target_kurtosis=1.8,
    )
    counts = DecoderADCConverter.count_adc_layers(model)
    logger.info("Mapped projections: %d converted, %d left in floating point",
                counts["adc_linear"], counts["regular_linear"])
    # Conversion creates modules on the default device; move the model again
    model = model.to(device)
    logger.info("Model moved to %s", device)

    # ---- ADC scale calibration -------------------------------------------
    logger.info("=" * 72)
    logger.info("Calibrating ADC activation and weight scales (%s)", args.calibration_method)
    logger.info("=" * 72)
    set_bypass_all(model, True)
    calibrator = ADCCalibrator(model, method=args.calibration_method, bx=args.bx, bw=args.bw)
    calibrator.calibrate(calibration_loader, num_batches=args.num_calibration_batches)
    set_bypass_all(model, False)
    calibrator.apply_calibration(calibrator.compute_optimal_params())
    for module in model.modules():
        if isinstance(module, (QATLinearADC, TiledLinearADC)):
            if hasattr(module, "set_quantizer_mode"):
                module.set_quantizer_mode("fixed")

    results = {}

    # ---- Stages 1-2 checkpoint, before the residual ----------------------
    if args.eval_pre_lora and args.lora_rank > 0:
        logger.info("=" * 72)
        logger.info("EVALUATION OF THE STAGES 1-2 CHECKPOINT")
        logger.info("=" * 72)
        pre = evaluate_perplexity(model, tokenizer, device, args, "Stages 1-2")
        results.update({f"ppl_adc_ptq_{d}": float(m["perplexity"]) for d, m in pre.items()})
        if args.run_lm_eval:
            results["downstream_adc_ptq"] = run_lm_evaluation(
                model, tokenizer, device,
                tasks=args.lm_eval_tasks,
                batch_size=args.lm_eval_batch_size,
                limit=args.lm_eval_limit,
                stage="adc_ptq",
            )
        record(args, layout_info, "adc_ptq", dict(results))

    # ---- Stage 3 ---------------------------------------------------------
    if args.lora_rank > 0:
        logger.info("=" * 72)
        logger.info("STAGE 3: post-ADC residual, rank=%d, alpha=%.1f, targets=%s, loss=%s",
                    args.lora_rank, args.lora_alpha, args.lora_target_modules, args.lora_loss)
        logger.info("=" * 72)
        if args.lora_init_seed is not None:
            seed_adapter_initialization(args.lora_init_seed)
            logger.info("Adapter initialization reseeded with --lora_init_seed %d",
                        args.lora_init_seed)
        model = apply_adc_lora(
            model,
            target_modules=args.lora_target_modules,
            rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            mode=args.lora_mode,
            layer_indices=set(args.lora_layer_indices) if args.lora_layer_indices else None,
        )
        # --lora_nsamples is in sequences of the 4-sequence loader: 256 = 64 batches
        model = calibrate_adc_lora(
            model,
            dataloader=lora_loader,
            device=device,
            nsamples=args.lora_nsamples,
            cali_bsz=args.calibration_batch_size,
            epochs=args.lora_epochs,
            lora_lr=args.lora_lr,
            lora_loss=args.lora_loss,
            teacher_name_or_path=args.model_name if args.lora_loss == "ce_kl" else None,
            kl_weight=args.lora_kl_weight,
            kl_temperature=args.lora_kl_temperature,
            microbatch_size=args.lora_microbatch_size,
            gradient_accumulation_steps=args.lora_gradient_accumulation_steps,
            teacher_device=device if args.lora_teacher_device == "cuda" else "cpu",
        )

    # ---- converter-bypassed reference ------------------------------------
    if args.run_no_adc_eval:
        logger.info("=" * 72)
        logger.info("EVALUATION WITH THE CONVERTER BYPASSED")
        logger.info("=" * 72)
        set_bypass_adc(model, True)
        no_adc = evaluate_perplexity(model, tokenizer, device, args, "no ADC")
        results.update({f"ppl_no_adc_{d}": float(m["perplexity"]) for d, m in no_adc.items()})
        set_bypass_adc(model, False)

    if args.adc_off_eval_only:
        logger.info("Final evaluation keeps integer quantisation and bypasses the converter")
        set_bypass_adc(model, True)

    # ---- final evaluation ------------------------------------------------
    logger.info("=" * 72)
    logger.info("FINAL EVALUATION (%s)",
                "converter bypassed" if args.adc_off_eval_only else "converter enabled")
    logger.info("=" * 72)
    final = evaluate_perplexity(model, tokenizer, device, args, "final")
    if args.adc_off_eval_only:
        stage = "int4_ptq_adc_off"
    elif args.lora_rank > 0:
        stage = "adc_lora"
    else:
        stage = "adc_ptq"
    results.update({f"ppl_{stage}_{d}": float(m["perplexity"]) for d, m in final.items()})

    if args.run_lm_eval:
        results[f"downstream_{stage}"] = run_lm_evaluation(
            model, tokenizer, device,
            tasks=args.lm_eval_tasks,
            batch_size=args.lm_eval_batch_size,
            limit=args.lm_eval_limit,
            stage=stage,
        )

    record(args, layout_info, stage, results)

    logger.info("=" * 72)
    logger.info("SUMMARY")
    logger.info("=" * 72)
    logger.info("%s", json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
