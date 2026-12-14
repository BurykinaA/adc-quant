"""
ADC-LoRA post-correction for FlatQuant PTQ models.

  ResidualLoRATiledLinearADC, mode="residual", default; post-ADC correction:
        y = frozen_TiledLinearADC(x) + scaling * lora_B(lora_A(x.float()))
    Gradients never touch the weight quantizer or the ADC clamp. LoRA in fp32.

  PreADCLoRATiledLinearADC, mode="pre_adc"; correction inside the quantization path:
        y = QA(Qx(X) @ Qw(W + scaling * B_i @ A_i))   [per tile]
    LoRA in fp32, cast to the model dtype before it is added to the tile weights.

B is initialised to zero in both variants, so the initial output equals the frozen model.
"""
import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grad_functions import round_ste, safe_divide, floor_ste
from .adc_layers import TiledLinearADC


class ResidualLoRATiledLinearADC(nn.Module):
    """
    Post-ADC residual LoRA wrapper.

        y = TiledLinearADC(x)  +  scaling * lora_B(lora_A(x.float()))
    """

    def __init__(self,
                 tiled_layer: TiledLinearADC,
                 r: int = 4,
                 alpha: float = 8.0,
                 dropout: float = 0.0):
        super().__init__()
        self.tiled_layer = tiled_layer
        self.scaling = alpha / r
        dev = tiled_layer.tiles[0].weight.device

        self.lora_A = nn.Linear(tiled_layer.in_features_total, r,
                                bias=False, dtype=torch.float32, device=dev)
        self.lora_B = nn.Linear(r, tiled_layer.out_features,
                                bias=False, dtype=torch.float32, device=dev)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        for p in self.tiled_layer.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_base = self.tiled_layer(x)
        y_lora = self.lora_B(self.lora_A(self.dropout(x.float()))) * self.scaling
        return y_base + y_lora.to(y_base.dtype)

    def set_quantizer_mode(self, mode): self.tiled_layer.set_quantizer_mode(mode)
    def set_adc_bits(self, ba):         self.tiled_layer.set_adc_bits(ba)
    def get_adc_bits(self):             return self.tiled_layer.get_adc_bits()

    def get_num_trainable_params(self) -> int:
        return self.lora_A.weight.numel() + self.lora_B.weight.numel()

    def get_compression_ratio(self) -> float:
        full = self.tiled_layer.in_features_total * self.tiled_layer.out_features
        lora = self.get_num_trainable_params()
        return full / lora if lora > 0 else float('inf')


class PreADCLoRATiledLinearADC(nn.Module):
    """
    Pre-ADC LoRA: correction inside the quantization path.

    Per tile i:
        effective_W_i = W_i + (scaling * B_i @ A_i).to(W_i.dtype)
        y_i = QA(Qx(x_i) @ Qw(effective_W_i))

    A_i, B_i in fp32; fp16 Adam diverges.
    """

    def __init__(self,
                 tiled_layer: TiledLinearADC,
                 r: int = 4,
                 alpha: float = 8.0):
        super().__init__()
        self.tiled_layer = tiled_layer
        self.scaling = alpha / r
        self.n_tiles = tiled_layer.n_tiles
        self.in_features_total = tiled_layer.in_features_total
        self.out_features = tiled_layer.out_features
        self.in_features_tile = tiled_layer.in_features_tile
        dev = tiled_layer.tiles[0].weight.device

        # Per tile, fp32: A [r, tile_in], B [out, r]
        self.lora_A = nn.ParameterList([
            nn.Parameter(torch.zeros(r, self.in_features_tile,
                                     dtype=torch.float32, device=dev))
            for _ in range(self.n_tiles)
        ])
        self.lora_B = nn.ParameterList([
            nn.Parameter(torch.zeros(self.out_features, r,
                                     dtype=torch.float32, device=dev))
            for _ in range(self.n_tiles)
        ])
        for a in self.lora_A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

        for p in self.tiled_layer.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features_total)
        y2d = torch.zeros(x2d.shape[0], self.out_features,
                          dtype=x2d.dtype, device=x2d.device)

        tile_in = self.in_features_tile
        for i, tile in enumerate(self.tiled_layer.tiles):
            xi = (x2d.narrow(1, i * tile_in, tile_in)
                  if x2d.is_contiguous()
                  else x2d[:, i * tile_in:(i + 1) * tile_in])

            delta = (self.scaling * (self.lora_B[i] @ self.lora_A[i])).to(tile.weight.dtype)
            effective_w = tile.weight + delta

            act_q = tile.activation_quantizer
            s_x = act_q.scale
            if act_q.symmetric:
                code_x = round_ste(safe_divide(xi, s_x))
                code_x = torch.clamp(code_x, act_q.qmin, act_q.qmax)
            else:
                zp_x = act_q.zero_point
                tmp = round_ste(safe_divide(xi, s_x) + zp_x)
                tmp = torch.clamp(tmp, 0, act_q.qmax)
                code_x = tmp - tile.C if tile.ashift else tmp - zp_x

            w_q = tile.weight_quantizer
            s_w = w_q.scale
            s_w_b = s_w.view(-1, 1)
            code_w = round_ste(safe_divide(effective_w, s_w_b))
            code_w = torch.clamp(code_w, w_q.qmin, w_q.qmax)

            y_int = F.linear(code_x, code_w, bias=None)
            y_adc = floor_ste(y_int / tile.delta)
            y_adc = torch.clamp(y_adc, tile.na, tile.pa) * tile.delta
            y_real = y_adc * s_x * s_w

            if not act_q.symmetric:
                wq_sum = code_w.sum(dim=1)
                if tile.ashift:
                    zp_x = act_q.zero_point
                    y_real = y_real - (zp_x * s_x) * (s_w * wq_sum)
                    y_real = y_real + (tile.C * s_x) * (s_w * wq_sum)

            if tile.bias is not None:
                y_real = y_real + tile.bias
            y2d.add_(y_real)

        return y2d.reshape(*orig_shape[:-1], self.out_features)

    def set_quantizer_mode(self, mode): self.tiled_layer.set_quantizer_mode(mode)
    def set_adc_bits(self, ba):         self.tiled_layer.set_adc_bits(ba)
    def get_adc_bits(self):             return self.tiled_layer.get_adc_bits()

    def get_num_trainable_params(self) -> int:
        return sum(a.numel() + b.numel()
                   for a, b in zip(self.lora_A, self.lora_B))


def apply_adc_lora(
    model: nn.Module,
    target_modules: list,
    rank: int = 4,
    lora_alpha: float = 8.0,
    mode: str = "residual",
    layer_indices: set | None = None,
) -> nn.Module:
    """
    Wrap the TiledLinearADC inside each target FlatQuantLinear with a LoRA variant.

    target_modules: projection name suffixes, e.g. ["down_proj", "o_proj"]
    layer_indices:  transformer layer indices to wrap; None means all
    mode:           "residual", post-ADC, or "pre_adc", inside the quantization path
    """
    from .flat_quant import FlatQuantLinear

    count = 0
    for name, module in model.named_modules():
        attr = name.rsplit(".", 1)[-1] if "." in name else name
        if attr not in target_modules:
            continue
        if not isinstance(module, FlatQuantLinear):
            continue
        if not isinstance(module.linear, TiledLinearADC):
            continue

        if layer_indices is not None:
            m = re.search(r'\.layers\.(\d+)\.', name)
            if m is None or int(m.group(1)) not in layer_indices:
                continue

        if mode == "residual":
            module.linear = ResidualLoRATiledLinearADC(
                module.linear, r=rank, alpha=lora_alpha)
        elif mode == "pre_adc":
            module.linear = PreADCLoRATiledLinearADC(
                module.linear, r=rank, alpha=lora_alpha)
        else:
            raise ValueError(f"Unknown lora mode: {mode!r}. Choose 'residual' or 'pre_adc'.")
        count += 1

    layer_info = (f"layers={sorted(layer_indices)[:3]}..."
                  if layer_indices is not None else "all layers")
    print(f"[ADC-LoRA] Applied {mode} LoRA (r={rank}, α={lora_alpha}) "
          f"to {count} modules in {layer_info}: {target_modules}")
    return model


def calibrate_adc_lora(
    model: nn.Module,
    dataloader,
    device: torch.device,
    nsamples: int = 1024,
    cali_bsz: int = 4,
    epochs: int = 5,
    lora_lr: float = 1e-4,
    lora_loss: str = "ce",
    teacher_name_or_path: str | None = None,
    kl_weight: float = 0.5,
    kl_temperature: float = 2.0,
) -> nn.Module:
    """
    Fine-tune LoRA adapters.

    lora_loss="ce"     — standard LM cross-entropy
    lora_loss="ce_kl"  — CE + λ·KL(FP_teacher || student); requires teacher_name_or_path
    """
    # Freeze the backbone during adapter training
    for n, p in model.named_parameters():
        is_lora = ("lora_A.weight" in n or "lora_B.weight" in n   # nn.Linear variant
                   or ("lora_A" in n and "weight" not in n)        # nn.Parameter variant
                   or ("lora_B" in n and "weight" not in n))
        p.requires_grad_(is_lora)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    if not lora_params:
        print("[ADC-LoRA] Warning: no LoRA parameters found — skipping calibration")
        return model

    n_params = sum(p.numel() for p in lora_params)
    print(f"[ADC-LoRA] Trainable params: {n_params:,} across {len(lora_params)} tensors")

    optimizer = torch.optim.AdamW(lora_params, lr=lora_lr)

    # The teacher stays on the CPU to save GPU memory
    teacher = None
    if lora_loss == "ce_kl":
        if teacher_name_or_path is None:
            print("[ADC-LoRA] Warning: ce_kl requested but teacher_name_or_path=None → "
                  "falling back to ce")
            lora_loss = "ce"
        else:
            from transformers import AutoModelForCausalLM
            print(f"[ADC-LoRA] Loading FP teacher on CPU: {teacher_name_or_path}")
            teacher = AutoModelForCausalLM.from_pretrained(
                teacher_name_or_path,
                torch_dtype=torch.float16,
                device_map="cpu",
            ).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

    samples = []
    for batch in dataloader:
        if len(samples) * cali_bsz >= nsamples:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        samples.append((input_ids, attention_mask))

    print(f"[ADC-LoRA] Training {epochs} epochs on {len(samples)} batches  "
          f"lr={lora_lr}  loss={lora_loss}")

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for input_ids, attention_mask in samples:
            labels = input_ids.clone()
            if attention_mask is not None:
                labels[attention_mask == 0] = -100

            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels)
            ce_loss = outputs.loss

            if lora_loss == "ce_kl" and teacher is not None:
                with torch.no_grad():
                    t_out = teacher(
                        input_ids=input_ids.cpu(),
                        attention_mask=attention_mask.cpu() if attention_mask is not None else None,
                    )
                    teacher_logits = t_out.logits.to(device).float()
                student_logits = outputs.logits.float()
                kl = F.kl_div(
                    F.log_softmax(student_logits / kl_temperature, dim=-1),
                    F.softmax(teacher_logits  / kl_temperature, dim=-1),
                    reduction="batchmean",
                ) * (kl_temperature ** 2)
                loss = ce_loss + kl_weight * kl
            else:
                loss = ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[ADC-LoRA] Epoch {epoch + 1}/{epochs}  "
              f"avg loss={total_loss / len(samples):.4f}")

    if teacher is not None:
        del teacher
        torch.cuda.empty_cache()

    model.eval()
    return model
