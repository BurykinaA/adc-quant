"""Stage 3 residual training for the vision path.

The residual branch and its injection come unchanged from ``adc_lora.py``;
``apply_adc_lora`` matches ``.linear`` inside a ``FlatQuantLinear`` by
module-name suffix, so the fused ``qkv`` carries one branch rather than three.
Only the training loop is vision-specific: cross-entropy on the labels plus KL
against the full-precision backbone, the decoder recipe.
"""

import logging

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def calibrate_adc_lora_vit(
    model, dataloader, device,
    nsamples=1024, epochs=5, lora_lr=1e-4,
    lora_loss="ce_kl", teacher_model_name=None,
    kl_weight=0.5, kl_temperature=2.0,
):
    """Fine-tune the LoRA adapters on calibration images.

    lora_loss="ce"     cross-entropy on the labels only.
    lora_loss="ce_kl"  CE + lambda * KL against the full-precision teacher;
                       needs ``teacher_model_name``.
    """
    # Freeze the backbone during adapter training
    for n, p in model.named_parameters():
        is_lora = ("lora_A.weight" in n or "lora_B.weight" in n
                   or ("lora_A" in n and "weight" not in n)
                   or ("lora_B" in n and "weight" not in n))
        p.requires_grad_(is_lora)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    if not lora_params:
        logger.warning("[stage3] no LoRA parameters found — skipping calibration")
        return model
    n_params = sum(p.numel() for p in lora_params)
    logger.info(f"[stage3] Trainable params: {n_params:,} across {len(lora_params)} tensors")

    optimizer = torch.optim.AdamW(lora_params, lr=lora_lr)

    teacher = None
    if lora_loss == "ce_kl":
        if teacher_model_name is None:
            logger.warning("[stage3] ce_kl requested but no teacher — falling back to ce")
            lora_loss = "ce"
        else:
            logger.info(f"[stage3] Loading FP teacher: {teacher_model_name}")
            teacher = timm.create_model(teacher_model_name, pretrained=True).to(device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

    # Batches stay on the CPU and move to the GPU one at a time. The loader's batch
    # size is the LoRA batch size.
    samples = []
    collected = 0
    for imgs, labels in dataloader:
        if collected >= nsamples:
            break
        samples.append((imgs, labels))
        collected += imgs.shape[0]

    ce = nn.CrossEntropyLoss()
    logger.info(f"[stage3] Training {epochs} epochs on {len(samples)} batches "
                f"({collected} images) lr={lora_lr} loss={lora_loss}")

    model.train()
    for epoch in range(epochs):
        total = 0.0
        for imgs, labels in samples:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss = ce(logits, labels)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(imgs).float()
                s_logits = logits.float()
                kl = F.kl_div(
                    F.log_softmax(s_logits / kl_temperature, dim=-1),
                    F.softmax(t_logits / kl_temperature, dim=-1),
                    reduction="batchmean",
                ) * (kl_temperature ** 2)
                loss = loss + kl_weight * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        logger.info(f"[stage3] epoch {epoch + 1}/{epochs}  avg loss={total / len(samples):.4f}")

    if teacher is not None:
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.eval()
    return model
