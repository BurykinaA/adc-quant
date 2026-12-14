"""Evaluation protocol: window accounting, task configuration, bookkeeping."""

import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.data import collate_batch, limit_sliding_window_encodings
from src.evaluate import (
    PAPER_LM_EVAL_FEWSHOT,
    PAPER_LM_EVAL_METRICS,
    PAPER_LM_EVAL_TASKS,
    compute_perplexity_sliding_window,
    upsert_results_record,
)

VOCAB = 50


class UniformLogitModel(nn.Module):
    """Predicts a uniform distribution, so its perplexity is exactly |V|."""

    def __init__(self, vocab_size: int = VOCAB):
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, labels=None, **kwargs):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab_size)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].reshape(-1, self.vocab_size)
            shift_labels = labels[:, 1:].reshape(-1)
            loss = nn.functional.cross_entropy(shift_logits, shift_labels,
                                               ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


# Downstream task configuration

def test_task_list_is_the_reported_eight():
    assert PAPER_LM_EVAL_TASKS == [
        "hellaswag", "mmlu", "winogrande", "arc_easy",
        "arc_challenge", "piqa", "openbookqa", "boolq",
    ]


def test_mmlu_is_the_only_few_shot_task():
    assert PAPER_LM_EVAL_FEWSHOT["mmlu"] == 5
    others = {t: n for t, n in PAPER_LM_EVAL_FEWSHOT.items() if t != "mmlu"}
    assert set(others) == set(PAPER_LM_EVAL_TASKS) - {"mmlu"}
    assert all(n == 0 for n in others.values())


def test_primary_metric_per_task_matches_the_reported_table():
    expected_primary = {
        "hellaswag": "acc_norm",
        "mmlu": "acc",
        "winogrande": "acc",
        "arc_easy": "acc_norm",
        "arc_challenge": "acc_norm",
        "piqa": "acc_norm",
        "openbookqa": "acc_norm",
        "boolq": "acc",
    }
    for task, metrics in PAPER_LM_EVAL_METRICS.items():
        assert metrics[0] == expected_primary[task]


# Sliding-window perplexity

def test_uniform_model_has_perplexity_equal_to_the_vocabulary_size():
    torch.manual_seed(0)
    encodings = {"input_ids": torch.randint(0, VOCAB, (1, 1024))}
    out = compute_perplexity_sliding_window(
        UniformLogitModel(), encodings, torch.device("cpu"),
        max_length=256, stride=128, desc="test",
    )
    assert out["perplexity"] == pytest.approx(VOCAB, rel=1e-4)
    assert out["avg_loss"] == pytest.approx(math.log(VOCAB), rel=1e-4)


def test_window_accounting_covers_every_token_once():
    """Overlapping windows must not double-count the overlap."""
    seq_len = 1000
    encodings = {"input_ids": torch.randint(0, VOCAB, (1, seq_len))}
    out = compute_perplexity_sliding_window(
        UniformLogitModel(), encodings, torch.device("cpu"),
        max_length=256, stride=128, desc="test",
    )
    assert out["total_tokens"] == seq_len
    assert out["num_windows"] > 1


def test_stride_defaults_to_half_the_context():
    encodings = {"input_ids": torch.randint(0, VOCAB, (1, 600))}
    out = compute_perplexity_sliding_window(
        UniformLogitModel(), encodings, torch.device("cpu"),
        max_length=256, stride=None, desc="test",
    )
    assert out["stride"] == 128


# Window cap and collation

def test_window_cap_keeps_exactly_the_requested_number_of_windows():
    encodings = {"input_ids": torch.zeros(1, 10_000, dtype=torch.long)}
    capped = limit_sliding_window_encodings(encodings, 256, 128, 2)
    assert capped["input_ids"].size(1) == 256 + 128


def test_window_cap_is_a_no_op_without_a_limit():
    encodings = {"input_ids": torch.zeros(1, 500, dtype=torch.long)}
    assert limit_sliding_window_encodings(encodings, 256, 128, None) is encodings


def test_collator_stacks_ids_and_masks():
    batch = collate_batch([
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
        {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 0]},
    ])
    assert batch["input_ids"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 3)
    assert batch["input_ids"].dtype is torch.int64


# Results bookkeeping

def test_results_record_is_upserted_by_run_name():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "results.json")
        upsert_results_record(path, {"run_name": "a", "results": {"ppl": 1.0}})
        upsert_results_record(path, {"run_name": "b", "results": {"ppl": 2.0}})
        upsert_results_record(path, {"run_name": "a", "results": {"ppl": 3.0}})

        records = json.loads(Path(path).read_text())
        by_name = {r["run_name"]: r for r in records}
        assert set(by_name) == {"a", "b"}
        assert by_name["a"]["results"]["ppl"] == 3.0
