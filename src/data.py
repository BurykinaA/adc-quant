"""Calibration and evaluation data preparation."""

import logging

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Subset

logger = logging.getLogger(__name__)


def collate_batch(features):
    """Collator for the calibration loaders."""
    return {
        "input_ids": torch.tensor([f["input_ids"] for f in features]),
        "attention_mask": torch.tensor([f["attention_mask"] for f in features]),
    }


def load_dataset_by_name(dataset_name: str, split: str = "train"):
    """Load a dataset by name."""
    if dataset_name == "wikitext2":
        raw = load_dataset("wikitext", "wikitext-2-raw-v1")
        return raw[split]
    elif dataset_name == "c4":
        if split == "train":
            raw = load_dataset("allenai/c4", "en", split="train", streaming=True)
            return raw
        else:
            raw = load_dataset("allenai/c4", "en", split="validation", streaming=True)
            return raw
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Supported: wikitext2, c4")


def load_and_tokenize_for_sliding_window(
    dataset_name: str,
    split: str,
    tokenizer,
    max_samples: int = 1000
):
    """
    Load and tokenize a dataset into one long sequence for sliding window evaluation.
    This is the standard approach used in papers like GPTQ, AWQ, FlatQuant.
    """
    _effective_split = ("validation" if (dataset_name == "c4" and split == "test") else split)
    logger.info(f"Loading {dataset_name} ({_effective_split} split) for sliding window evaluation...")

    if dataset_name == "wikitext2":
        raw = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n\n".join([t for t in raw["text"] if t.strip()])
    elif dataset_name == "c4":
        # C4 has only train and validation splits; map test to validation
        c4_split = "validation" if split == "test" else split
        try:
            raw = load_dataset("allenai/c4", "en", split=c4_split, streaming=True)
            texts = []
            for i, example in enumerate(raw):
                if max_samples and i >= max_samples:
                    break
                if example["text"].strip():
                    texts.append(example["text"])
            text = "\n\n".join(texts)
            logger.info(f"Loaded {len(texts)} samples from C4")
        except Exception as e:
            logger.warning(f"Could not load C4 (network unavailable?): {e}")
            logger.warning("Skipping C4 evaluation — returning empty encodings.")
            return None
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"Total text length: {len(text):,} characters")

    encodings = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )

    logger.info(f"Total tokens: {encodings['input_ids'].size(1):,}")
    return encodings


def limit_sliding_window_encodings(
    encodings: dict,
    max_length: int,
    stride: int | None,
    max_windows: int | None,
) -> dict:
    """Limit an evaluation corpus without changing perplexity accounting."""
    if max_windows is None:
        return encodings
    if max_windows < 1:
        raise ValueError("max_eval_windows must be at least 1")

    effective_stride = stride if stride is not None else max_length // 2
    max_tokens = max_length + (max_windows - 1) * effective_stride
    current_tokens = encodings["input_ids"].size(1)
    if current_tokens <= max_tokens:
        return encodings

    logger.info(
        "Smoke/eval limit: truncating corpus from %s to %s tokens (%s windows)",
        f"{current_tokens:,}",
        f"{max_tokens:,}",
        max_windows,
    )
    return {
        key: value[:, :max_tokens]
        if isinstance(value, torch.Tensor) and value.dim() >= 2
        else value
        for key, value in encodings.items()
    }


def prepare_dataset_for_lm(dataset, tokenizer, max_length: int, max_samples: int = None,
                           min_text_length: int = 50, streaming: bool = False):
    """Prepare a dataset for language modeling evaluation."""
    def tokenize_function(examples):
        texts = [t for t in examples["text"] if t.strip() and len(t.strip()) > min_text_length]
        if not texts:
            return {"input_ids": [], "attention_mask": []}
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )
        return tokenized

    if streaming:
        samples = []
        for i, example in enumerate(dataset):
            if max_samples and i >= max_samples:
                break
            if len(example["text"].strip()) > min_text_length:
                samples.append(example)
        from datasets import Dataset
        dataset = Dataset.from_list(samples)
    else:
        dataset = dataset.filter(lambda x: len(x["text"].strip()) > min_text_length)
        if max_samples and len(dataset) > max_samples:
            dataset = dataset.select(range(max_samples))

    dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    dataset = dataset.filter(lambda x: len(x["input_ids"]) > 0)
    return dataset


def build_lora_dataloader(dataset, batch_size: int, collate_fn, data_seed: "int | None"):
    """Loader of the Stage 3 residual's calibration data.

    Without a seed: the first batches of the pool in corpus order, as in the
    single-seed runs. With a seed: the pool is permuted once by a local
    generator, so the subset and its order change with the seed but not
    between epochs.
    """
    if data_seed is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    generator = torch.Generator().manual_seed(int(data_seed))
    order = torch.randperm(len(dataset), generator=generator).tolist()
    return DataLoader(Subset(dataset, order), batch_size=batch_size, shuffle=False,
                      collate_fn=collate_fn)
