"""Transform wrappers for timm vision transformers.

Vision analogue of the decoder wrappers in ``flat_quant.py``; ``FlatQuantLinear``
and ``KroneckerTransform`` are reused unchanged. Encoder block against decoder
block::

    norm1 -> attn            ~   input_layernorm -> self_attn
    norm2 -> mlp             ~   post_attention_layernorm -> mlp
    attn.qkv (fused)         ~   q_proj / k_proj / v_proj
    attn.proj                ~   o_proj
    mlp.fc1 -> GELU -> fc2   ~   gate/up_proj -> SiLU -> down_proj

Transforms per block: ``ln_trans`` on the attention input, ``proj_trans`` on the
attention output when ``use_proj_trans`` is set, ``in_trans`` on the MLP input,
``mid_trans`` on the fc2 input.

Inverse transforms are folded into the projection weights by ``reparameterize()``.
``diag_scale`` is not folded into a normalisation weight: the activation-side
multiplication and the weight-side division cancel over the shared feature axis.
The activation clipping bound stays at its default, so inference uses the
per-token amax.
"""

import gc
import functools
import logging
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from .flat_quant import FlatQuantLinear, KroneckerTransform

logger = logging.getLogger(__name__)


class FlatQuantViTAttention(nn.Module):
    """Encoder attention wrapped with the learned transforms.

    Keeps the original attention module for the softmax math and intercepts only
    the ``qkv`` and ``proj`` linear layers.

    ln_trans   : shared transform on the normalised attention input.
    proj_trans : transform on the output projection's input. The attention output
                 is not a transformable upstream activation, so the transform is
                 applied live at inference and its inverse is folded into the
                 projection weight; the two cancel exactly, as for mlp.mid_trans.
                 ``use_proj_trans=False`` quantizes the output projection without
                 a transform, as the decoder path does.
    """

    def __init__(self, attn: nn.Module, w_bits, a_bits, add_diag, lwc, lac,
                 adc_config=None, use_proj_trans: bool = True):
        super().__init__()
        self._orig_attn = attn
        in_dim = attn.qkv.weight.shape[1]
        proj_in_dim = attn.proj.weight.shape[1]

        self.qkv = FlatQuantLinear(attn.qkv, w_bits, a_bits, lwc, lac, adc_config)
        self.proj = FlatQuantLinear(attn.proj, w_bits, a_bits, lwc, lac, adc_config)

        self.use_proj_trans = use_proj_trans
        self.ln_trans = KroneckerTransform(in_dim, add_diag=add_diag)
        self.proj_trans = (KroneckerTransform(proj_in_dim, add_diag=add_diag)
                           if use_proj_trans else None)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._ln_smax = torch.ones(in_dim, device="cpu") * 1e-5
            self._proj_smax = torch.ones(proj_in_dim, device="cpu") * 1e-5

    def forward(self, x: torch.Tensor, attn_mask=None,
                is_causal: bool = False) -> torch.Tensor:
        # Newer timm versions pass attn_mask and is_causal, older ones only the tensor
        if self._ori_mode:
            return self._ori_forward(x, attn_mask=attn_mask, is_causal=is_causal)
        return self._train_forward(x, attn_mask=attn_mask, is_causal=is_causal)

    def _attn_output(self, x: torch.Tensor, qkv_fn, attn_mask=None,
                     is_causal: bool = False) -> torch.Tensor:
        """timm ViT attention math up to, but excluding, the ``proj`` layer.

        Re-implemented so the transform can be inserted on proj's input;
        ``qkv_fn`` produces the qkv projection. Returns [B, N, C].
        """
        a = self._orig_attn
        B, N, C = x.shape
        qkv = qkv_fn(x).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = a.q_norm(q), a.k_norm(k)
        if a.fused_attn:
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                dropout_p=a.attn_drop.p if self.training else 0.0)
        else:
            attn = (q * a.scale) @ k.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn + attn_mask
            if is_causal:
                length = attn.shape[-1]
                causal = torch.ones(length, length, dtype=torch.bool,
                                    device=attn.device).tril()
                attn = attn.masked_fill(~causal, float("-inf"))
            attn = a.attn_drop(attn.softmax(dim=-1))
            o = attn @ v
        return o.transpose(1, 2).reshape(B, N, C)

    def _ori_forward(self, x: torch.Tensor, attn_mask=None,
                     is_causal: bool = False) -> torch.Tensor:
        if self._collect_smax and hasattr(self, "_ln_smax"):
            self._ln_smax = torch.maximum(
                self._ln_smax.to(x.device),
                x.reshape(-1, x.shape[-1]).abs().amax(dim=0).detach(),
            )
        attn_out = self._attn_output(x, self.qkv.ori_forward,
                                     attn_mask=attn_mask, is_causal=is_causal)
        if self.use_proj_trans and self._collect_smax and hasattr(self, "_proj_smax"):
            self._proj_smax = torch.maximum(
                self._proj_smax.to(attn_out.device),
                attn_out.reshape(-1, attn_out.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self.proj.ori_forward(attn_out)

    def _train_forward(self, x: torch.Tensor, attn_mask=None,
                       is_causal: bool = False) -> torch.Tensor:
        x_t = self.ln_trans(x)
        attn_out = self._attn_output(
            x_t, lambda t: self.qkv.train_forward(t, qa_trans=self.ln_trans),
            attn_mask=attn_mask, is_causal=is_causal)
        if not self.use_proj_trans:
            return self.proj.train_forward(attn_out, qa_trans=None)
        proj_in_t = self.proj_trans(attn_out)
        return self.proj.train_forward(proj_in_t, qa_trans=self.proj_trans)

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        if not hasattr(self, "_ln_smax"):
            return
        eps = 1e-5
        qkv_w = self.qkv.linear.weight.abs().amax(dim=0)
        self.ln_trans.diag_scale.data = (
            qkv_w.pow(1 - alpha) / self._ln_smax.to(qkv_w.device).pow(alpha)
        ).clamp(min=eps)
        if self.use_proj_trans:
            proj_w = self.proj.linear.weight.abs().amax(dim=0)
            self.proj_trans.diag_scale.data = (
                proj_w.pow(1 - alpha) / self._proj_smax.to(proj_w.device).pow(alpha)
            ).clamp(min=eps)
        del self._ln_smax, self._proj_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        self.ln_trans.to_eval_mode()
        self.qkv.reparameterize(qa_trans=self.ln_trans)
        if self.use_proj_trans:
            self.proj_trans.to_eval_mode()
            self.proj.reparameterize(qa_trans=self.proj_trans)
        else:
            self.proj.reparameterize(qa_trans=None)


class FlatQuantViTMlp(nn.Module):
    """timm ViT MLP (fc1 → GELU → fc2) wrapped with FlatQuant transforms.

    in_trans  : applied to the MLP input (before fc1).
    mid_trans : applied to fc2's input (after GELU).  Its diagonal cannot be
                folded into a preceding linear (GELU is nonlinear), so it stays
                active at inference — the ·diag / ÷diag pair cancels exactly.
    """

    def __init__(self, mlp: nn.Module, w_bits, a_bits, add_diag, lwc, lac,
                 adc_config=None):
        super().__init__()
        self.act = mlp.act

        self.fc1 = FlatQuantLinear(mlp.fc1, w_bits, a_bits, lwc, lac, adc_config)
        self.fc2 = FlatQuantLinear(mlp.fc2, w_bits, a_bits, lwc, lac, adc_config)

        in_dim = mlp.fc1.weight.shape[1]
        hidden_dim = mlp.fc2.weight.shape[1]

        self.in_trans = KroneckerTransform(in_dim, add_diag=add_diag)
        self.mid_trans = KroneckerTransform(hidden_dim, add_diag=add_diag)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._in_smax = torch.ones(in_dim, device="cpu") * 1e-5
            self._mid_smax = torch.ones(hidden_dim, device="cpu") * 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ori_mode:
            return self._ori_forward(x)
        return self._trans_forward(x)

    def _ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._collect_smax and hasattr(self, "_in_smax"):
            self._in_smax = torch.maximum(
                self._in_smax.to(x.device),
                x.reshape(-1, x.shape[-1]).abs().amax(dim=0).detach(),
            )
        h = self.act(self.fc1.ori_forward(x))
        if self._collect_smax and hasattr(self, "_mid_smax"):
            self._mid_smax = torch.maximum(
                self._mid_smax.to(h.device),
                h.reshape(-1, h.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self.fc2.ori_forward(h)

    def _trans_forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = self.in_trans(x)
        h = self.act(self.fc1.train_forward(x_t, qa_trans=self.in_trans))
        h_t = self.mid_trans(h)
        return self.fc2.train_forward(h_t, qa_trans=self.mid_trans)

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        if not hasattr(self, "_in_smax"):
            return
        eps = 1e-5
        fc1_w = self.fc1.linear.weight.abs().amax(dim=0)
        fc2_w = self.fc2.linear.weight.abs().amax(dim=0)
        self.in_trans.diag_scale.data = (
            fc1_w.pow(1 - alpha) / self._in_smax.to(fc1_w.device).pow(alpha)
        ).clamp(min=eps)
        self.mid_trans.diag_scale.data = (
            fc2_w.pow(1 - alpha) / self._mid_smax.to(fc2_w.device).pow(alpha)
        ).clamp(min=eps)
        del self._in_smax, self._mid_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        self.in_trans.to_eval_mode()
        self.mid_trans.to_eval_mode()
        self.fc1.reparameterize(qa_trans=self.in_trans)
        self.fc2.reparameterize(qa_trans=self.mid_trans)


def _vit_blocks(model: nn.Module):
    """Return the encoder blocks; timm exposes them as ``model.blocks``."""
    return model.blocks


def apply_flatquant_to_vit(model, w_bits=4, a_bits=4, add_diag=True,
                           lwc=True, lac=True, adc_config=None,
                           use_proj_trans=True):
    """Replace each encoder block's attn/mlp with transform-wrapped versions."""
    blocks = _vit_blocks(model)
    for i in tqdm(range(len(blocks)), desc="Applying transform wrappers"):
        blk = blocks[i]
        blk.attn = FlatQuantViTAttention(blk.attn, w_bits, a_bits, add_diag, lwc, lac,
                                         adc_config, use_proj_trans=use_proj_trans)
        blk.mlp = FlatQuantViTMlp(blk.mlp, w_bits, a_bits, add_diag, lwc, lac, adc_config)
    return model


def reparameterize_vit(model):
    """Fold every transform into the projection weights.

    The wrappers stay in place, since their Kronecker transform is still applied
    to activations. ``diag_scale`` also stays active and cancels analytically
    against the inverse-transformed weights, so nothing is folded into a
    normalisation layer.
    """
    for blk in _vit_blocks(model):
        if isinstance(blk.attn, FlatQuantViTAttention):
            blk.attn.reparameterize()
        if isinstance(blk.mlp, FlatQuantViTMlp):
            blk.mlp.reparameterize()
    return model


def _get_params_by_pattern(module, patterns):
    params = []
    for name, param in module.named_parameters():
        if any(p in name for p in patterns):
            param.requires_grad = True
            params.append(param)
    return params


@torch.no_grad()
def _capture_block0_inputs(model, dataloader, device, nsamples, embed_dim):
    """Capture the input tensor of the first encoder block by running
    calibration images through the patch-embedding and position stages."""
    blocks = _vit_blocks(model)
    inps = None
    cache = {"i": 0}

    class _Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, x):
            nonlocal inps
            n = x.shape[0]
            if cache["i"] < nsamples:
                if inps is None:
                    inps = torch.zeros((nsamples, x.shape[1], embed_dim),
                                       dtype=torch.float32, device=device)
                take = min(n, nsamples - cache["i"])
                inps[cache["i"]:cache["i"] + take] = x[:take].float()
                cache["i"] += take
            raise ValueError("catch")

    orig = blocks[0]
    blocks[0] = _Catcher(orig)
    model_dev = next(model.parameters()).device
    try:
        for imgs, _ in dataloader:
            if cache["i"] >= nsamples:
                break
            try:
                model(imgs.to(model_dev))
            except ValueError:
                pass
    finally:
        blocks[0] = orig

    n = cache["i"]
    logger.info(f"Captured {n} block-0 input samples")
    return inps[:n], n


def calibrate_flat_quant_vit(
    model, dataloader, device,
    nsamples=1024, cali_bsz=16, epochs=30, flat_lr=5e-3,
    diag_alpha=0.5, add_diag=True, lwc=True, lac=True,
    propagate_quant_inputs=False, propagate_quant_alpha=0.5,
    diag_attn=True, diag_mlp=True,
):
    """Train the transforms block by block, MSE against full-precision outputs.

    Mirrors ``calibrate_flat_quant``, specialised to encoder blocks: they take a
    single positional tensor, with no attention mask or rotary keyword
    arguments, and return a single tensor.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    traincast = (functools.partial(torch.amp.autocast, device_type="cuda", dtype=dtype)
                 if torch.cuda.is_available() else nullcontext)

    blocks = _vit_blocks(model)
    embed_dim = model.embed_dim

    orig_device = next(model.parameters()).device
    model.to(device)
    fp_inps, actual_nsamples = _capture_block0_inputs(
        model, dataloader, device, nsamples, embed_dim)
    # Only the block being calibrated lives on the device
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp_inps = fp_inps.float()
    fp_outs = torch.zeros_like(fp_inps)
    quant_inps = fp_inps.clone() if propagate_quant_inputs else fp_inps
    loss_func = nn.MSELoss()

    num_blocks = len(blocks)
    for i in tqdm(range(num_blocks), desc="Transform calibration", unit="blk"):
        logger.info(f"===== transform calibration: block {i}/{num_blocks - 1} =====")
        blk = blocks[i].to(device)

        dtype_dict = {n: p.dtype for n, p in blk.named_parameters()}
        blk.float()

        # FP reference outputs
        blk.attn._ori_mode = True
        blk.mlp._ori_mode = True
        with torch.no_grad():
            for j in range(actual_nsamples):
                fp_outs[j] = blk(fp_inps[j].unsqueeze(0)).squeeze(0)
        blk.attn._ori_mode = False
        blk.mlp._ori_mode = False

        if torch.isnan(fp_outs[:actual_nsamples]).any() or torch.isinf(fp_outs[:actual_nsamples]).any():
            logger.warning(f"block {i}: FP reference has NaN/Inf — training may be unstable")

        if add_diag:
            if diag_attn:
                blk.attn.init_diag_scale(alpha=diag_alpha)
            if diag_mlp:
                blk.mlp.init_diag_scale(alpha=diag_alpha)

        blk = blk.to(device)
        for p in blk.parameters():
            p.requires_grad = False

        # Trainable parameters
        trained = [{
            "params": _get_params_by_pattern(
                blk, ["trans.u_", "trans.v_", "trans.diag_left", "trans.diag_right"]),
            "lr": flat_lr,
        }]
        if add_diag:
            diag_params = []
            for n, p in blk.named_parameters():
                if "diag_scale" not in n:
                    continue
                is_attn = "attn.ln_trans" in n
                is_mlp = "mlp.in_trans" in n or "mlp.mid_trans" in n
                if (is_attn and diag_attn) or (is_mlp and diag_mlp):
                    p.requires_grad_(True)
                    diag_params.append(p)
            if diag_params:
                trained.append({"params": diag_params, "lr": flat_lr})
        if lwc:
            trained.append({"params": _get_params_by_pattern(blk, ["clip_factor_w"]),
                            "lr": flat_lr * 10})
        if lac:
            trained.append({"params": _get_params_by_pattern(blk, ["clip_factor_a"]),
                            "lr": flat_lr * 10})

        optimizer = torch.optim.AdamW(trained)
        n_batches = max(1, actual_nsamples // cali_bsz)
        total_steps = epochs * n_batches
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=flat_lr * 1e-3)

        for epoch in range(epochs):
            epoch_mse, nan_count = 0.0, 0
            for j in range(n_batches):
                idx = j * cali_bsz
                fp_ref = fp_outs[idx:idx + cali_bsz]
                with traincast():
                    if propagate_quant_inputs and 0.0 < propagate_quant_alpha < 1.0:
                        out_fp = blk(fp_inps[idx:idx + cali_bsz])
                        out_q = blk(quant_inps[idx:idx + cali_bsz])
                        loss = ((1.0 - propagate_quant_alpha) * loss_func(fp_ref, out_fp)
                                + propagate_quant_alpha * loss_func(fp_ref, out_q))
                    else:
                        train_inp = (quant_inps[idx:idx + cali_bsz]
                                     if propagate_quant_inputs else fp_inps[idx:idx + cali_bsz])
                        loss = loss_func(fp_ref, blk(train_inp))

                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    scheduler.step()
                    continue
                epoch_mse += loss.detach().item()
                # Normalised loss and float32 backward avoid fp16 overflow
                loss_f32 = loss.float()
                norm_loss = loss_f32 / loss_f32.clone().detach()
                optimizer.zero_grad()
                norm_loss.backward()
                all_params = [p for g in optimizer.param_groups for p in g["params"]]
                if any(p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                       for p in all_params):
                    nan_count += 1
                    optimizer.zero_grad()
                    scheduler.step()
                    continue
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()
                # Bound the diagonals so the inverse transform cannot blow up the weights
                with torch.no_grad():
                    for n, p in blk.named_parameters():
                        if "diag_left" in n or "diag_right" in n:
                            p.data.clamp_(min=0.1)
                        elif "diag_scale" in n:
                            p.data.clamp_(min=1e-4, max=10.0)
                scheduler.step()
            logger.info(f"  block {i} epoch {epoch}: mse={epoch_mse:.4e} "
                        f"ok={n_batches - nan_count}/{n_batches} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if propagate_quant_inputs:
            with torch.no_grad():
                for j in range(n_batches):
                    idx = j * cali_bsz
                    quant_inps[idx:idx + cali_bsz] = blk(
                        quant_inps[idx:idx + cali_bsz]).detach().float()

        # Swap buffers: this block's FP output is the next block's input
        fp_inps, fp_outs = fp_outs, fp_inps

        for n, p in blk.named_parameters():
            p.requires_grad = False
            if n in dtype_dict:
                p.data = p.to(dtype_dict[n])
        blocks[i] = blk.cpu()
        del blk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del fp_inps, fp_outs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.to(orig_device)
    logger.info("Transform calibration complete")
    return model
