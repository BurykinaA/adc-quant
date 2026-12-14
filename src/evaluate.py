"""Sliding-window perplexity, downstream harness, results bookkeeping."""

import json
import logging
import math
import os

import torch
import torch.nn as nn
from tqdm import tqdm

logger = logging.getLogger(__name__)


def compute_perplexity_sliding_window(
    model,
    encodings,
    device,
    max_length: int = 2048,
    stride: int = None,
    desc: str = "Evaluating"
):
    """Compute perplexity using sliding window approach (standard for papers)."""
    if stride is None:
        stride = max_length // 2

    model.eval()

    input_ids = encodings["input_ids"]
    seq_len = input_ids.size(1)

    logger.info(f"  Total tokens in corpus: {seq_len:,}")
    logger.info(f"  Context window: {max_length}, Stride: {stride}")

    nlls = []
    total_tokens = 0

    num_windows = max(1, (seq_len - max_length) // stride + 1)

    prev_end_loc = 0
    with torch.no_grad():
        for begin_loc in tqdm(range(0, seq_len, stride), desc=desc, total=num_windows):
            end_loc = min(begin_loc + max_length, seq_len)

            input_ids_window = input_ids[:, begin_loc:end_loc].to(device)
            target_len = end_loc - prev_end_loc

            labels = input_ids_window.clone()
            labels[:, :-target_len] = -100

            outputs = model(input_ids=input_ids_window, labels=labels)

            neg_log_likelihood = outputs.loss * target_len
            nlls.append(neg_log_likelihood.item())
            total_tokens += target_len

            prev_end_loc = end_loc
            if end_loc >= seq_len:
                break

    avg_loss = sum(nlls) / total_tokens
    perplexity = math.exp(avg_loss)

    return {
        "perplexity": perplexity,
        "avg_loss": avg_loss,
        "total_tokens": total_tokens,
        "num_windows": len(nlls),
        "max_length": max_length,
        "stride": stride,
    }


PAPER_LM_EVAL_TASKS = [
    "hellaswag",
    "mmlu",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "openbookqa",
    "boolq",
]

PAPER_LM_EVAL_FEWSHOT = {
    "hellaswag": 0,
    "mmlu": 5,
    "winogrande": 0,
    "arc_easy": 0,
    "arc_challenge": 0,
    "piqa": 0,
    "openbookqa": 0,
    "boolq": 0,
}

PAPER_LM_EVAL_METRICS = {
    "hellaswag": ("acc_norm", "acc"),
    "mmlu": ("acc",),
    "winogrande": ("acc",),
    "arc_easy": ("acc_norm", "acc"),
    "arc_challenge": ("acc_norm", "acc"),
    "piqa": ("acc_norm", "acc"),
    "openbookqa": ("acc_norm", "acc"),
    "boolq": ("acc",),
}

def _extract_lm_eval_accuracy(task: str, output: dict) -> tuple[float, str]:
    """Extract the paper metric from an lm-evaluation-harness result."""
    candidates = []
    for section_name in ("results", "groups"):
        section = output.get(section_name, {})
        if task in section and isinstance(section[task], dict):
            candidates.append(section[task])

    for metric_name in PAPER_LM_EVAL_METRICS[task]:
        for result in candidates:
            for key, value in result.items():
                if key.split(",", 1)[0] == metric_name and isinstance(value, (int, float)):
                    return float(value), key

    if task == "mmlu":
        # Older harness versions omit the aggregate MMLU entry; use the macro mean of the subjects
        subject_accuracies = []
        for result_name, result in output.get("results", {}).items():
            if not result_name.startswith("mmlu_") or not isinstance(result, dict):
                continue
            for key, value in result.items():
                if key.split(",", 1)[0] == "acc" and isinstance(value, (int, float)):
                    subject_accuracies.append(float(value))
                    break
        if subject_accuracies:
            return sum(subject_accuracies) / len(subject_accuracies), "acc,macro_subjects"

    available = sorted(
        {
            key
            for result in candidates
            for key, value in result.items()
            if isinstance(value, (int, float))
        }
    )
    raise KeyError(
        f"Could not find a supported accuracy metric for {task!r}; available={available}"
    )


def run_lm_evaluation(
    model: nn.Module,
    tokenizer,
    device,
    tasks: list[str],
    batch_size: str,
    limit: float | None = None,
    stage: str = "final",
) -> dict:
    """Evaluate the in-memory model with the paper's 0/5-shot protocol."""
    unknown_tasks = sorted(set(tasks) - set(PAPER_LM_EVAL_TASKS))
    if unknown_tasks:
        raise ValueError(
            f"Unsupported paper lm-eval tasks: {unknown_tasks}; "
            f"choose from {PAPER_LM_EVAL_TASKS}"
        )

    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is required for --run_lm_eval. "
            "Install it in the remote environment before running downstream evaluation."
        ) from exc

    if isinstance(device, torch.device):
        lm_device = str(device)
    elif isinstance(device, int):
        lm_device = f"cuda:{device}"
    else:
        lm_device = str(device)

    logger.info(
        "Starting lm-evaluation-harness stage=%s tasks=%s batch_size=%s limit=%s",
        stage,
        tasks,
        batch_size,
        limit,
    )
    model.eval()
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=lm_device,
    )

    combined_output: dict = {"results": {}, "groups": {}}
    for num_fewshot in sorted({PAPER_LM_EVAL_FEWSHOT[task] for task in tasks}):
        grouped_tasks = [
            task for task in tasks if PAPER_LM_EVAL_FEWSHOT[task] == num_fewshot
        ]
        if not grouped_tasks:
            continue
        output = evaluator.simple_evaluate(
            model=lm,
            tasks=grouped_tasks,
            num_fewshot=num_fewshot,
            limit=limit,
            log_samples=False,
        )
        combined_output["results"].update(output.get("results", {}))
        combined_output["groups"].update(output.get("groups", {}))

    metrics = {}
    for task in tasks:
        accuracy, metric_name = _extract_lm_eval_accuracy(task, combined_output)
        metrics[task] = {
            "accuracy": accuracy,
            "accuracy_pct": accuracy * 100.0,
            "metric": metric_name,
            "num_fewshot": PAPER_LM_EVAL_FEWSHOT[task],
        }
        logger.info(
            "lm-eval %s/%s: %.2f%% (%s, %d-shot)",
            stage,
            task,
            accuracy * 100.0,
            metric_name,
            PAPER_LM_EVAL_FEWSHOT[task],
        )

    if metrics:
        mean_accuracy = sum(item["accuracy"] for item in metrics.values()) / len(metrics)
        metrics["mean"] = {
            "accuracy": mean_accuracy,
            "accuracy_pct": mean_accuracy * 100.0,
            "num_tasks": len(metrics),
        }
        logger.info("lm-eval %s mean accuracy: %.2f%%", stage, mean_accuracy * 100.0)
    return metrics


def upsert_results_record(path: str, record: dict) -> None:
    """Atomically add or replace one run in the shared JSON result list."""
    import json

    existing = []
    try:
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    if not isinstance(existing, list):
        raise ValueError(f"Results file must contain a JSON list: {path}")

    run_name = record["run_name"]
    existing = [item for item in existing if item.get("run_name") != run_name]
    existing.append(record)

    absolute_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temporary_path = f"{absolute_path}.tmp.{os.getpid()}"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(existing, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, absolute_path)
    logger.info("Results written to: %s", absolute_path)
