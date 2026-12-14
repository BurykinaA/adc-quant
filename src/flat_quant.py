"""
FlatQuant: Flatness-aware Post-Training Quantization for LLMs

Adapted from the official FlatQuant repository, MIT License, see LICENSES/FlatQuant-MIT.txt:
  https://github.com/ruikangliu/FlatQuant

Learns per-layer Kronecker-decomposed affine transforms (orthogonal factors,
optional diagonal scaling, learnable clipping) that flatten weight and
activation distributions before quantisation.

Pipeline (in order):
  1. apply_flatquant_to_model   — wrap attention / MLP with FlatQuant modules
  2. calibrate_flat_quant       — layer-by-layer MSE training of transforms
  3. reparameterize_model       — fold transforms into weights / LayerNorm
  4. strip_flatquant_wrappers   — restore plain nn.Linear for downstream use
"""

import functools
import gc
import logging
import math
import os
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .grad_functions import floor_ste, round_ste

logger = logging.getLogger(__name__)


# =========================================================================
# Part 1 — Fake quantizers, used during FlatQuant calibration only
# =========================================================================

class _WeightQuantizer(nn.Module):
    """Symmetric per-channel fake quantizer for weights."""

    def __init__(self, bits: int = 8):
        super().__init__()
        self.bits = bits
        self.maxq = 2 ** (bits - 1) - 1
        self.scale: torch.Tensor | None = None

    def find_params(self, weight: torch.Tensor) -> None:
        w_max = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        self.scale = w_max / self.maxq

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.scale is None:
            self.find_params(weight)
        return (
            (weight / self.scale).round().clamp(-self.maxq - 1, self.maxq) * self.scale
        )


class _ActivationQuantizer(nn.Module):
    """Symmetric per-token fake quantizer for activations.

    With ``lac`` the clipping bound is a learnable sigmoid-gated factor.
    """

    def __init__(self, bits: int = 8, lac: bool = False):
        super().__init__()
        self.bits = bits
        self.maxq = 2 ** (bits - 1) - 1
        self.lac = lac
        if lac:
            self.clip_factor = nn.Parameter(torch.tensor(4.0))
            self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32: a float16 scale can underflow to zero and give NaN gradients
        orig_dtype = x.dtype
        x = x.float()
        x_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.lac:
            x_max = x_max * self.sigmoid(self.clip_factor)
        scale = x_max / self.maxq
        return ((x / scale).round().clamp(-self.maxq - 1, self.maxq) * scale).to(orig_dtype)


# =========================================================================
# Part 2 — Kronecker-decomposed SVD transform
# =========================================================================
#   T(x) = (x * diag_scale) @ kron(L, R),  T⁻¹(w) = (w / diag_scale) @ kron(L⁻¹, R⁻¹)
# with L = U_L @ diag(s_L) @ V_L^T, U and V orthogonal; without quantisation
# T(x) @ T⁻¹(W)^T = x @ W^T exactly.


def _kronecker_matmul(
    x: torch.Tensor, mat_l: torch.Tensor, mat_r: torch.Tensor,
) -> torch.Tensor:
    """Kronecker product matmul x @ kron(mat_l, mat_r) without forming the full product."""
    shape = x.shape
    x = x.reshape(-1, mat_l.shape[0], mat_r.shape[0])
    x = torch.matmul(x, mat_r)
    x = torch.matmul(mat_l.T, x)
    return x.reshape(shape)


def _get_decompose_dim(n: int) -> tuple[int, int]:
    """Factor *n* into (p, q) with p*q == n and p ≈ q, via n = (a − b)(a + b)."""
    a = int(math.sqrt(n))
    if a * a < n:
        a += 1
    while True:
        tmp = a * a - n
        b = int(math.sqrt(tmp))
        if b * b == tmp:
            break
        a += 1
    return a - b, a + b


def _random_orthogonal(size: int) -> torch.Tensor:
    """Random orthogonal matrix via QR decomposition (Haar measure), computed in float64."""
    h = torch.randn(size, size, dtype=torch.float64)
    q, r = torch.linalg.qr(h)
    q = q @ torch.diag(torch.sign(torch.diag(r)))
    return q.float()


def _hadamard_matrix(n: int) -> torch.Tensor:
    """Return the normalized n×n Hadamard matrix (float32); n must be a power of two."""
    assert n >= 1 and (n & (n - 1)) == 0, f"Hadamard requires power-of-2 size, got {n}"
    h = torch.ones(1, 1, dtype=torch.float64)
    cur = 1
    while cur < n:
        h = torch.cat([torch.cat([h, h], dim=1),
                       torch.cat([h, -h], dim=1)], dim=0)
        cur *= 2
    return (h / math.sqrt(n)).float()


def _init_kronecker_hadamard(trans: "KroneckerTransform") -> None:
    """Re-initialize Kronecker factors so P ≈ H_left ⊗ H_right.

    No-op unless both factor sizes are powers of two; the current weights are kept otherwise.
    """
    def _is_pow2(n: int) -> bool:
        return n >= 1 and (n & (n - 1)) == 0

    if not (_is_pow2(trans.left_size) and _is_pow2(trans.right_size)):
        logger.debug(
            "_init_kronecker_hadamard: skipping (left=%d right=%d not both pow2)",
            trans.left_size, trans.right_size,
        )
        return

    dev = trans.diag_left.device

    def _reinit(m: nn.Linear, w: torch.Tensor) -> None:
        """Replace the parametrized weight's base point with *w*."""
        torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        m.weight.data = w.to(dev)
        nn.utils.parametrizations.orthogonal(
            m, orthogonal_map="matrix_exp", use_trivialization=True,
        )

    h_l   = _hadamard_matrix(trans.left_size)
    h_r   = _hadamard_matrix(trans.right_size)
    eye_l = torch.eye(trans.left_size)
    eye_r = torch.eye(trans.right_size)

    _reinit(trans.u_left,  h_l)
    _reinit(trans.v_left,  eye_l)
    _reinit(trans.u_right, h_r)
    _reinit(trans.v_right, eye_r)

    trans.diag_left.data.fill_(1.0)
    trans.diag_right.data.fill_(1.0)


class KroneckerTransform(nn.Module):
    """Learnable Kronecker-decomposed transform with optional diagonal.

    *dim* is factored automatically into left_size × right_size.
    """

    def __init__(self, dim: int, add_diag: bool = False):
        super().__init__()
        left_size, right_size = _get_decompose_dim(dim)
        self.left_size = left_size
        self.right_size = right_size
        self.dim = dim

        # matrix_exp rather than cayley, whose linear solve can be singular
        # use_trivialization=True keeps the initial weight exactly at Q0
        self.u_left = nn.Linear(left_size, left_size, bias=False, dtype=torch.float32)
        self.u_left.weight.data = _random_orthogonal(left_size)
        self.u_left = nn.utils.parametrizations.orthogonal(
            self.u_left, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.v_left = nn.Linear(left_size, left_size, bias=False, dtype=torch.float32)
        self.v_left.weight.data = _random_orthogonal(left_size)
        self.v_left = nn.utils.parametrizations.orthogonal(
            self.v_left, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.diag_left = nn.Parameter(torch.ones(left_size, dtype=torch.float32))

        self.u_right = nn.Linear(right_size, right_size, bias=False, dtype=torch.float32)
        self.u_right.weight.data = _random_orthogonal(right_size)
        self.u_right = nn.utils.parametrizations.orthogonal(
            self.u_right, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.v_right = nn.Linear(right_size, right_size, bias=False, dtype=torch.float32)
        self.v_right.weight.data = _random_orthogonal(right_size)
        self.v_right = nn.utils.parametrizations.orthogonal(
            self.v_right, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.diag_right = nn.Parameter(torch.ones(right_size, dtype=torch.float32))

        self.add_diag = add_diag
        self.use_diag = True
        if add_diag:
            self.diag_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        self._eval_mode = False

    def forward(self, x: torch.Tensor, inv_t: bool = False) -> torch.Tensor:
        """Apply forward (*inv_t=False*) or inverse (*inv_t=True*) transform.

        Computed in float32: diag_scale can exceed the float16 range after init_diag_scale.
        """
        orig_dtype = x.dtype
        x = x.float()

        if self.add_diag and self.use_diag:
            _ds = self.diag_scale.abs().clamp(min=1e-8)
            x = x / _ds if inv_t else x * _ds

        if not self._eval_mode:
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            dl = 1.0 / _dl if inv_t else _dl
            dr = 1.0 / _dr if inv_t else _dr
            mat_l = self.u_left.weight @ torch.diag(dl) @ self.v_left.weight.T
            mat_r = self.u_right.weight @ torch.diag(dr) @ self.v_right.weight.T
        else:
            if inv_t:
                mat_l, mat_r = self.matrix_left_inv, self.matrix_right_inv
            else:
                mat_l, mat_r = self.matrix_left, self.matrix_right

        return _kronecker_matmul(x, mat_l, mat_r).to(orig_dtype)

    def to_eval_mode(self) -> None:
        """Pre-compute and cache forward / inverse / transpose matrices, free SVD params."""
        if self._eval_mode:
            return
        with torch.no_grad():
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            mat_l = self.u_left.weight @ torch.diag(_dl) @ self.v_left.weight.T
            mat_r = self.u_right.weight @ torch.diag(_dr) @ self.v_right.weight.T
            mat_l_inv = self.u_left.weight @ torch.diag(1.0 / _dl) @ self.v_left.weight.T
            mat_r_inv = self.u_right.weight @ torch.diag(1.0 / _dr) @ self.v_right.weight.T
            # L^T = V @ D @ U^T, consumed by apply_kron_transpose
            mat_l_T = self.v_left.weight @ torch.diag(_dl) @ self.u_left.weight.T
            mat_r_T = self.v_right.weight @ torch.diag(_dr) @ self.u_right.weight.T
        self.matrix_left = nn.Parameter(mat_l, requires_grad=False)
        self.matrix_right = nn.Parameter(mat_r, requires_grad=False)
        self.matrix_left_inv = nn.Parameter(mat_l_inv, requires_grad=False)
        self.matrix_right_inv = nn.Parameter(mat_r_inv, requires_grad=False)
        self.matrix_left_T = nn.Parameter(mat_l_T, requires_grad=False)
        self.matrix_right_T = nn.Parameter(mat_r_T, requires_grad=False)
        del self.u_left, self.v_left, self.diag_left
        del self.u_right, self.v_right, self.diag_right
        self._eval_mode = True

    def apply_kron_transpose(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Kron^T = kron(V_L D_L U_L^T, V_R D_R U_R^T) to x, without diag_scale.

        Cancels the Kron^{-T} folded into a reparameterised weight, leaving w / diag
        for inference without the activation-side transform.
        """
        orig_dtype = x.dtype
        x = x.float()
        if not self._eval_mode:
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            mat_l = self.v_left.weight @ torch.diag(_dl) @ self.u_left.weight.T
            mat_r = self.v_right.weight @ torch.diag(_dr) @ self.u_right.weight.T
        else:
            mat_l, mat_r = self.matrix_left_T, self.matrix_right_T
        return _kronecker_matmul(x, mat_l, mat_r).to(orig_dtype)


# =========================================================================
# Part 3 — FlatQuantLinear: linear + transform + fake quantisation / ADC simulation
# =========================================================================

class FlatQuantLinear(nn.Module):
    """Linear layer augmented with FlatQuant transform and fake quantisation.

    Wraps an existing ``nn.Linear``; ``reparameterize()`` folds the transform
    into its weight permanently.
    """

    def __init__(
        self,
        linear: nn.Linear,
        w_bits: int = 8,
        a_bits: int = 8,
        lwc: bool = False,
        lac: bool = False,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self.linear = linear
        self.w_quantizer = _WeightQuantizer(bits=w_bits)
        self.a_quantizer = _ActivationQuantizer(bits=a_bits, lac=lac)
        self.lwc = lwc
        self._adc_config = dict(adc_config) if adc_config is not None else None
        self._reparameterized = False
        # Relative std of multiplicative noise on the pre-ADC partial sum; 0 disables it
        self._adc_noise_std = 0.0
        self._penalty_lambda_clip    = 0.0
        self._penalty_lambda_dead    = 0.0
        self._penalty_clip_margin    = 1.0
        self._penalty_dead_threshold = 1.0
        self._penalty_enabled        = False
        self._last_clip_penalty: torch.Tensor | None = None
        self._last_dead_penalty: torch.Tensor | None = None
        # Band penalty: pushes |z| = |y_int / delta| into (tau_lo, tau_hi)
        self._band_enabled      = False
        self._band_lambda       = 0.0
        self._band_tau_lo       = 1.0
        self._band_tau_hi       = 64.0
        self._band_beta         = 5.0
        self._band_topk_frac    = 0.2   # top-k% worst tiles by band loss
        self._last_band_penalty: torch.Tensor | None = None
        # Bin-centre penalty: cos²(π·z) is minimal at half-integer z, the ADC bin centres
        self._penalty_lambda_center: float = 0.0
        self._last_center_penalty: torch.Tensor | None = None
        # PACT clip threshold alpha_adc = softplus(raw_alpha_adc), applied only at
        # inference through TiledLinearADC.set_alpha_adc; None without adc_config
        self.raw_alpha_adc: nn.Parameter | None = None
        self._alpha_adc_initialized = False
        self._alpha_calib_mode: bool = False
        self._alpha_calib_tiles: list = []   # [tile_idx][batch]
        if adc_config is not None:
            # One threshold per input tile: outlier features concentrate in a few
            # dimensions, so a single alpha saturates some tiles and leaves others dead.
            _mvm_lim = adc_config.get("mvm_limit", 256)
            _in_f = linear.weight.shape[1]
            _ti = _in_f
            while _ti > _mvm_lim and _ti % 2 == 0:
                _ti //= 2
            _nt = max(1, _in_f // _ti)
            # Large init means no clipping during transform training. Frozen because
            # learning alpha jointly distorts the transforms; calibrated per tile afterwards.
            self.raw_alpha_adc = nn.Parameter(
                torch.full((_nt,), 100.0), requires_grad=False
            )
        if lwc:
            out_features = linear.weight.shape[0]
            self.clip_factor_w_max = nn.Parameter(
                torch.full((out_features, 1), 4.0), requires_grad=True,
            )
            self.clip_factor_w_min = nn.Parameter(
                torch.full((out_features, 1), 4.0), requires_grad=True,
            )
            self.sigmoid = nn.Sigmoid()

    def _apply_wclip(self, weight: torch.Tensor) -> torch.Tensor:
        wmin = weight.min(dim=1, keepdim=True).values
        wmax = weight.max(dim=1, keepdim=True).values
        wmax = wmax * self.sigmoid(self.clip_factor_w_max)
        wmin = wmin * self.sigmoid(self.clip_factor_w_min)
        return torch.clamp(weight, min=wmin, max=wmax)

    def init_alpha_adc(self, act_stats: torch.Tensor) -> None:
        """Initialise raw_alpha_adc from percentile of activation magnitudes.

        Deprecated and not called by the pipeline; calibrate_flat_quant sets per-tile alphas.
        """
        if self.raw_alpha_adc is None:
            return
        p50 = torch.quantile(act_stats.float(), 0.50).clamp(min=1e-3)
        raw = torch.log(torch.expm1(p50)).clamp(min=-5.0, max=5.0)
        self.raw_alpha_adc.data.fill_(raw.item())
        self._alpha_adc_initialized = True

    def ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Original FP forward — no transform, no quantisation."""
        return self.linear(x)

    def train_forward(
        self,
        x: torch.Tensor,
        qa_trans: KroneckerTransform | None = None,
    ) -> torch.Tensor:
        """Quantised forward with optional transform (calibration path).

        Once reparameterised, delegates to ``self.linear``, an nn.Linear or
        TiledLinearADC; with ``adc_config`` the ADC pipeline is simulated.
        """
        if self._reparameterized:
            return self.linear(x)

        if self._adc_config is not None:
            return self._train_forward_adc(x, qa_trans)

        weight = self.linear.weight.data
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)
        if self.lwc:
            weight = self._apply_wclip(weight)
        self.w_quantizer.find_params(weight)
        weight = self.w_quantizer(weight)
        x = self.a_quantizer(x)
        return F.linear(x, weight.to(x.dtype), self.linear.bias)

    def _train_forward_adc(
        self,
        x: torch.Tensor,
        qa_trans: KroneckerTransform | None = None,
    ) -> torch.Tensor:
        """ADC-aware forward: mirrors TiledLinearADC tile-by-tile (Eq. 2-3)."""
        cfg = self._adc_config
        bx: int = cfg["bx"]
        bw: int = cfg["bw"]
        ba: int = cfg["ba"]
        k: int  = cfg["k"]
        mvm_limit: int = cfg["mvm_limit"]
        signed: bool   = cfg.get("signed_activations", True)
        # bypass_floor_ste skips the converter's floor and clamp, which calibrates
        # the transforms without a converter; tiling and integer codes are unchanged.
        bypass_floor: bool = cfg.get("bypass_floor_ste", False)

        if signed:
            qmax_x = 2 ** (bx - 1) - 1
            qmin_x = -(2 ** (bx - 1))
        else:
            qmax_x = 2 ** bx - 1
            qmin_x = 0
        act_levels = float(qmax_x)

        qmax_w = 2 ** (bw - 1) - 1
        qmin_w = -(2 ** (bw - 1))
        w_levels = float(qmax_w)

        na = -(2 ** (ba - 1))
        pa = 2 ** (ba - 1) - 1

        # Must match the tiling in TiledLinearADC.__init__
        in_features = self.linear.in_features
        tile_in = in_features
        while tile_in > mvm_limit and tile_in % 2 == 0:
            tile_in //= 2
        n_tiles = in_features // tile_in

        # ADC step size (Eq. 3)
        delta = 2.0 * tile_in * act_levels * w_levels / (float(2 ** ba) * k)

        weight = self.linear.weight.data
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)
        if self.lwc:
            weight = self._apply_wclip(weight)
        w_f32 = weight.float()

        x_f32 = x.float()
        orig_shape = x_f32.shape
        x2d = x_f32.reshape(-1, in_features)                # [B, in_features]

        y2d = torch.zeros(
            x2d.shape[0], self.linear.out_features,
            device=x2d.device, dtype=x2d.dtype,
        )

        clip_acc = x2d.new_zeros(()).float()
        dead_acc = x2d.new_zeros(()).float()
        center_acc = x2d.new_zeros(()).float()
        band_tile_losses: list[torch.Tensor] = []   # one scalar per tile, for top-k selection
        n_tiles_eff = 0

        for i in range(n_tiles):
            xi = x2d[:, i * tile_in:(i + 1) * tile_in]     # [B, tile_in]
            wi = w_f32[:, i * tile_in:(i + 1) * tile_in]   # [out, tile_in]

            # xi is the transformed activation, which is what the PACT clip sees at inference
            if self._alpha_calib_mode:
                if not self._alpha_calib_tiles:
                    self._alpha_calib_tiles = [[] for _ in range(n_tiles)]
                if len(self._alpha_calib_tiles[i]) < 4:
                    self._alpha_calib_tiles[i].append(xi.detach().float().cpu())

            s_wi = wi.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / w_levels
            code_wi = round_ste(wi / s_wi).clamp(qmin_w, qmax_w)

            # Per-token amax rather than the PACT alpha: clipping here distorts the
            # transforms, since a large alpha zeroes most codes. Alpha applies at inference only.
            s_xi = xi.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / act_levels
            code_xi = round_ste(xi / s_xi).clamp(qmin_x, qmax_x)

            # Integer MVM in float32: y_int can reach tile_in * qmax_x * qmax_w and overflow float16
            _dev_type = "cuda" if code_xi.is_cuda else "cpu"
            with torch.amp.autocast(device_type=_dev_type, enabled=False):
                y_int = F.linear(code_xi.float(), code_wi.float())       # [B, out], float32
            if self._adc_noise_std > 0.0 and not bypass_floor:
                # Kept in the graph so the transforms get the gradient of the expected noisy loss
                noise = torch.randn_like(y_int) * self._adc_noise_std + 1.0
                y_int = y_int * noise
            if bypass_floor:
                y_adc = y_int                                            # [B, out]
            else:
                y_adc = floor_ste(y_int / delta).clamp(na, pa) * delta   # [B, out]

            if self._penalty_enabled or self._band_enabled or self._penalty_lambda_center > 0:
                z = y_int / delta   # ADC input in units of delta
                if self._penalty_enabled:
                    clip_acc = clip_acc + F.relu(z.abs() - (float(pa) - self._penalty_clip_margin)).pow(2).mean()
                    dead_acc = dead_acc + F.relu(self._penalty_dead_threshold - z.abs()).mean()
                if self._penalty_lambda_center > 0:
                    # Masked near the clip bound, where centring conflicts with the clip penalty
                    _mask = (z.abs() < float(pa) - 1.0).detach().float()
                    center_acc = center_acc + (torch.cos(math.pi * z).pow(2) * _mask).mean()
                if self._band_enabled:
                    z_abs = z.abs()
                    in_band = (torch.sigmoid(self._band_beta * (z_abs - self._band_tau_lo))
                               * torch.sigmoid(self._band_beta * (self._band_tau_hi - z_abs)))
                    band_tile_losses.append(1.0 - in_band.mean())
                n_tiles_eff += 1

            y2d = y2d + y_adc * s_xi * s_wi.squeeze(1)

        self._last_clip_penalty = clip_acc / max(n_tiles_eff, 1)
        self._last_dead_penalty = dead_acc / max(n_tiles_eff, 1)
        self._last_center_penalty = center_acc / max(n_tiles_eff, 1)
        if band_tile_losses:
            stacked = torch.stack(band_tile_losses)          # [n_tiles]
            k = max(1, int(len(stacked) * self._band_topk_frac))
            self._last_band_penalty = stacked.topk(k).values.mean()
        else:
            self._last_band_penalty = x2d.new_zeros(()).float()

        y = y2d.reshape(*orig_shape[:-1], self.linear.out_features)
        if self.linear.bias is not None:
            y = y + self.linear.bias
        return y.to(x.dtype)

    def reparameterize(
        self, qa_trans: KroneckerTransform | None = None,
    ) -> None:
        """Fold transform + clipping into weights permanently.

        Stores clip(w / diag @ Kron^{-T}); the wrappers keep applying the
        Kronecker transform to the activations, so
        (x * D @ Kron) @ (W/D @ Kron^{-T})^T = x @ W^T.
        """
        weight = self.linear.weight.data
        ori_dtype = weight.dtype
        weight = weight.to(torch.float64)
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)  # w / diag @ Kron^{-T}
        if self.lwc:
            weight = self._apply_wclip(weight)
        self.linear.weight.data = weight.to(ori_dtype)
        self._reparameterized = True


# =========================================================================
# Part 4 — LLaMA module wrappers
# =========================================================================
# RoPE and attention math stay in the original HuggingFace modules, which keeps
# this code independent of the transformers version; only the linear projections are intercepted.


class FlatQuantLlamaMLP(nn.Module):
    """LLaMA MLP wrapped with FlatQuant transforms.

    up_gate_trans is shared by gate_proj and up_proj; down_trans precedes down_proj.
    """

    def __init__(
        self, mlp: nn.Module, w_bits: int, a_bits: int,
        add_diag: bool, lwc: bool, lac: bool,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self._orig_mlp_cls = type(mlp)
        self._orig_mlp_attrs = {
            name: getattr(mlp, name)
            for name in ("config", "hidden_size", "intermediate_size")
            if hasattr(mlp, name)
        }
        self.act_fn = mlp.act_fn

        self.gate_proj = FlatQuantLinear(mlp.gate_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.up_proj   = FlatQuantLinear(mlp.up_proj,   w_bits, a_bits, lwc, lac, adc_config)
        self.down_proj = FlatQuantLinear(mlp.down_proj, w_bits, a_bits, lwc, lac, adc_config)

        in_dim = mlp.up_proj.weight.shape[1]
        intermediate_dim = mlp.down_proj.weight.shape[1]

        self.up_gate_trans = KroneckerTransform(in_dim, add_diag=add_diag)
        self.down_trans = KroneckerTransform(intermediate_dim, add_diag=add_diag)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._up_smax = torch.ones(in_dim, device="cpu") * 1e-5
            self._down_smax = torch.ones(intermediate_dim, device="cpu") * 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ori_mode:
            return self._ori_forward(x)
        return self._trans_forward(x)

    def _ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        """FP forward — collects activation statistics for diagonal init."""
        if self._collect_smax and hasattr(self, "_up_smax"):
            self._up_smax = torch.maximum(
                self._up_smax.to(x.device),
                x.reshape(-1, x.shape[-1]).abs().amax(dim=0).detach(),
            )
        gate = self.act_fn(self.gate_proj.ori_forward(x))
        up = self.up_proj.ori_forward(x)
        intermediate = gate * up
        if self._collect_smax and hasattr(self, "_down_smax"):
            self._down_smax = torch.maximum(
                self._down_smax.to(intermediate.device),
                intermediate.reshape(-1, intermediate.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self.down_proj.ori_forward(intermediate)

    def _trans_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantised forward with transforms."""
        x_ts = self.up_gate_trans(x)
        gate = self.act_fn(self.gate_proj.train_forward(x_ts, qa_trans=self.up_gate_trans))
        up = self.up_proj.train_forward(x_ts, qa_trans=self.up_gate_trans)
        intermediate = gate * up
        x_ts2 = self.down_trans(intermediate)
        return self.down_proj.train_forward(x_ts2, qa_trans=self.down_trans)

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        """SmoothQuant-style diagonal init from activation / weight stats."""
        if not hasattr(self, "_up_smax"):
            return
        up_w = torch.cat([
            self.up_proj.linear.weight, self.gate_proj.linear.weight,
        ], dim=0).abs().amax(dim=0)
        down_w = self.down_proj.linear.weight.abs().amax(dim=0)
        eps = 1e-5
        self.up_gate_trans.diag_scale.data = (
            up_w.pow(1 - alpha) / self._up_smax.to(up_w.device).pow(alpha)
        ).clamp(min=eps)
        self.down_trans.diag_scale.data = (
            down_w.pow(1 - alpha) / self._down_smax.to(down_w.device).pow(alpha)
        ).clamp(min=eps)
        del self._up_smax, self._down_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        """Fold transforms into projection weights permanently."""
        self.up_gate_trans.to_eval_mode()
        self.down_trans.to_eval_mode()
        self.gate_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.up_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.down_proj.reparameterize(qa_trans=self.down_trans)
        # Fold the down_trans diagonal into up_proj so the intermediate arrives pre-scaled
        if self.down_trans.add_diag:
            w = self.up_proj.linear.weight
            ori_dtype = w.dtype
            w = w.to(torch.float64).T.mul(
                self.down_trans.diag_scale.to(torch.float64),
            ).T
            self.up_proj.linear.weight.data = w.to(ori_dtype)
            self.down_trans.use_diag = False


class _QuantProjectionWrapper(nn.Module):
    """Temporary drop-in for ``nn.Linear`` during attention calibration.

    Routes the original attention module's projections through ``FlatQuantLinear.train_forward``.
    """

    def __init__(
        self,
        fq_linear: FlatQuantLinear,
        qa_trans: KroneckerTransform | None = None,
    ):
        super().__init__()
        self._fq = fq_linear
        self._qa = qa_trans

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fq.train_forward(x, qa_trans=self._qa)


class FlatQuantLlamaAttention(nn.Module):
    """LLaMA self-attention wrapped with FlatQuant transforms.

    The original attention module is kept and called as is; on the quantised
    path its projections are temporarily swapped for quantised wrappers.
    ln_trans is shared by q/k/v_proj and applied after the LayerNorm.
    """

    def __init__(
        self, attn: nn.Module, w_bits: int, a_bits: int,
        add_diag: bool, lwc: bool, lac: bool,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self._orig_attn = attn
        in_dim = attn.q_proj.weight.shape[1]

        self.q_proj = FlatQuantLinear(attn.q_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.k_proj = FlatQuantLinear(attn.k_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.v_proj = FlatQuantLinear(attn.v_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.o_proj = FlatQuantLinear(attn.o_proj, w_bits, a_bits, lwc, lac, adc_config)

        self.ln_trans = KroneckerTransform(in_dim, add_diag=add_diag)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._ln_smax = torch.ones(in_dim, device="cpu") * 1e-5

    def forward(self, *args, **kwargs):
        """Dispatch to FP or quantised path based on ``_ori_mode``."""
        if self._ori_mode:
            return self._ori_forward(*args, **kwargs)
        return self._train_forward(*args, **kwargs)

    def _ori_forward(self, *args, **kwargs):
        """FP reference path: collect activation stats, delegate to original."""
        hs = args[0] if args else kwargs.get("hidden_states")
        if hs is not None and self._collect_smax and hasattr(self, "_ln_smax"):
            self._ln_smax = torch.maximum(
                self._ln_smax.to(hs.device),
                hs.reshape(-1, hs.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self._orig_attn(*args, **kwargs)

    def _train_forward(self, *args, **kwargs):
        """Quantised training path via projection swapping."""
        if args:
            args = (self.ln_trans(args[0]),) + args[1:]
        elif "hidden_states" in kwargs:
            kwargs["hidden_states"] = self.ln_trans(kwargs["hidden_states"])

        saved = (
            self._orig_attn.q_proj,
            self._orig_attn.k_proj,
            self._orig_attn.v_proj,
            self._orig_attn.o_proj,
        )
        try:
            self._orig_attn.q_proj = _QuantProjectionWrapper(self.q_proj, self.ln_trans)
            self._orig_attn.k_proj = _QuantProjectionWrapper(self.k_proj, self.ln_trans)
            self._orig_attn.v_proj = _QuantProjectionWrapper(self.v_proj, self.ln_trans)
            self._orig_attn.o_proj = _QuantProjectionWrapper(self.o_proj, None)
            return self._orig_attn(*args, **kwargs)
        finally:
            (
                self._orig_attn.q_proj,
                self._orig_attn.k_proj,
                self._orig_attn.v_proj,
                self._orig_attn.o_proj,
            ) = saved

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        """SmoothQuant-style diagonal init from activation / weight stats."""
        if not hasattr(self, "_ln_smax"):
            return
        qkv_w = torch.cat([
            self.q_proj.linear.weight,
            self.k_proj.linear.weight,
            self.v_proj.linear.weight,
        ], dim=0).abs().amax(dim=0)
        eps = 1e-5
        self.ln_trans.diag_scale.data = (
            qkv_w.pow(1 - alpha) / self._ln_smax.to(qkv_w.device).pow(alpha)
        ).clamp(min=eps)
        del self._ln_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        """Fold transforms into projection weights permanently."""
        self.ln_trans.to_eval_mode()
        self.q_proj.reparameterize(qa_trans=self.ln_trans)
        self.k_proj.reparameterize(qa_trans=self.ln_trans)
        self.v_proj.reparameterize(qa_trans=self.ln_trans)
        self.o_proj.reparameterize()


# =========================================================================
# Part 5 — Model-level operations
# =========================================================================

def get_decoder_backbone(model: nn.Module) -> nn.Module:
    """Return the Hugging Face decoder backbone containing ``layers``.

    Accepts ``model.model``, as in Llama, Qwen2/2.5, OLMo-HF and TinyLlama, or a bare decoder.
    """
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "layers"):
        backbone = model if hasattr(model, "layers") else None
    if backbone is None:
        model_type = getattr(getattr(model, "config", None), "model_type", type(model).__name__)
        raise ValueError(
            f"Unsupported decoder layout for {model_type!r}: "
            "expected model.model.layers or model.layers"
        )
    return backbone


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the decoder layer container for a supported causal LM."""
    layers = get_decoder_backbone(model).layers
    if not isinstance(layers, (nn.ModuleList, list, tuple)) or len(layers) == 0:
        raise ValueError("Unsupported decoder layout: decoder layers must be non-empty")
    return layers


def validate_model_layout(model: nn.Module) -> dict:
    """Validate the shared gated-decoder layout required by FlatQuant.

    q/k/v/o attention and gate/up/down SwiGLU projections, all plain ``nn.Linear``.
    """
    layers = get_decoder_layers(model)
    required_layer = ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm")
    required_attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    required_mlp = ("gate_proj", "up_proj", "down_proj", "act_fn")

    for index, layer in enumerate(layers):
        missing_layer = [name for name in required_layer if not hasattr(layer, name)]
        if missing_layer:
            raise ValueError(f"Layer {index} is missing required modules: {missing_layer}")

        missing_attn = [name for name in required_attn if not hasattr(layer.self_attn, name)]
        if missing_attn:
            raise ValueError(f"Layer {index} attention is missing projections: {missing_attn}")

        missing_mlp = [name for name in required_mlp if not hasattr(layer.mlp, name)]
        if missing_mlp:
            raise ValueError(f"Layer {index} MLP is missing components: {missing_mlp}")

        for name in required_attn:
            projection = getattr(layer.self_attn, name)
            if not isinstance(projection, nn.Linear):
                raise ValueError(
                    f"Layer {index} attention.{name} must be nn.Linear before wrapping, "
                    f"got {type(projection).__name__}"
                )
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(layer.mlp, name)
            if not isinstance(projection, nn.Linear):
                raise ValueError(
                    f"Layer {index} mlp.{name} must be nn.Linear before wrapping, "
                    f"got {type(projection).__name__}"
                )

    model_type = getattr(getattr(model, "config", None), "model_type", type(model).__name__)
    return {
        "model_type": model_type,
        "num_layers": len(layers),
        "attention_class": type(layers[0].self_attn).__name__,
        "mlp_class": type(layers[0].mlp).__name__,
        "affine_input_norm": getattr(layers[0].input_layernorm, "weight", None) is not None,
        "affine_post_attention_norm": (
            getattr(layers[0].post_attention_layernorm, "weight", None) is not None
        ),
    }


def apply_flatquant_to_model(
    model: nn.Module,
    w_bits: int = 8,
    a_bits: int = 8,
    add_diag: bool = True,
    lwc: bool = True,
    lac: bool = True,
    adc_config: dict | None = None,
) -> nn.Module:
    """Replace compatible gated-decoder attention and MLP modules.

    adc_config: when given, calibration simulates the tiled integer MVM and
        ADC. Keys ``{bx, bw, ba, k, mvm_limit, signed_activations}``; optional
        ``bypass_floor_ste`` skips the ADC floor/clamp for converter-free calibration.
    """
    layout = validate_model_layout(model)
    logger.info(
        "FlatQuant layout: model_type=%s, layers=%d, attention=%s, mlp=%s, "
        "affine_norms=(%s, %s)",
        layout["model_type"],
        layout["num_layers"],
        layout["attention_class"],
        layout["mlp_class"],
        layout["affine_input_norm"],
        layout["affine_post_attention_norm"],
    )
    layers = get_decoder_layers(model)
    for i in tqdm(range(len(layers)), desc="Applying FlatQuant wrappers"):
        layer = layers[i]
        layers[i].self_attn = FlatQuantLlamaAttention(
            layer.self_attn, w_bits, a_bits, add_diag, lwc, lac, adc_config,
        )
        layers[i].mlp = FlatQuantLlamaMLP(
            layer.mlp, w_bits, a_bits, add_diag, lwc, lac, adc_config,
        )
    return model


def reparameterize_model(model: nn.Module) -> nn.Module:
    """Fold all FlatQuant transforms into model weights and LayerNorm.

    The wrappers remain; ``strip_flatquant_wrappers`` removes them afterwards.
    """
    for layer in get_decoder_layers(model):
        attn = layer.self_attn
        mlp = layer.mlp

        if isinstance(attn, FlatQuantLlamaAttention):
            attn.reparameterize()
            if attn.ln_trans.add_diag:
                _reparameterize_ln(layer.input_layernorm, attn.ln_trans)
        if isinstance(mlp, FlatQuantLlamaMLP):
            mlp.reparameterize()
            if mlp.up_gate_trans.add_diag:
                _reparameterize_ln(layer.post_attention_layernorm, mlp.up_gate_trans)
    return model


def _reparameterize_ln(ln: nn.Module, trans: KroneckerTransform) -> None:
    """Absorb diagonal scaling into an affine norm when possible.

    For a non-affine norm, as in OLMo, the diagonal stays active inside the transform instead.
    """
    weight = getattr(ln, "weight", None)
    if weight is None:
        logger.info(
            "Keeping FlatQuant diagonal active for non-affine norm %s",
            type(ln).__name__,
        )
        return

    w = weight.data
    ori_dtype = w.dtype
    weight.data = (w.to(torch.float64) * trans.diag_scale.to(torch.float64)).to(ori_dtype)
    trans.use_diag = False


def strip_flatquant_wrappers(model: nn.Module) -> nn.Module:
    """Remove FlatQuant wrappers, restoring plain ``nn.Linear`` layers.

    Must be called after ``reparameterize_model()``.
    """
    for layer in get_decoder_layers(model):
        attn_wrapper = layer.self_attn
        if isinstance(attn_wrapper, FlatQuantLlamaAttention):
            orig = attn_wrapper._orig_attn
            orig.q_proj = attn_wrapper.q_proj.linear
            orig.k_proj = attn_wrapper.k_proj.linear
            orig.v_proj = attn_wrapper.v_proj.linear
            orig.o_proj = attn_wrapper.o_proj.linear
            layer.self_attn = orig

        # Rebuild the HF MLP around the reparameterised projections without running its constructor
        mlp_wrapper = layer.mlp
        if isinstance(mlp_wrapper, FlatQuantLlamaMLP):
            new_mlp = object.__new__(mlp_wrapper._orig_mlp_cls)
            nn.Module.__init__(new_mlp)
            for name, value in mlp_wrapper._orig_mlp_attrs.items():
                setattr(new_mlp, name, value)
            new_mlp.gate_proj = mlp_wrapper.gate_proj.linear
            new_mlp.up_proj = mlp_wrapper.up_proj.linear
            new_mlp.down_proj = mlp_wrapper.down_proj.linear
            new_mlp.act_fn = mlp_wrapper.act_fn
            layer.mlp = new_mlp

    return model


# =========================================================================
# Part 5b — Layer-by-layer MSE calibration, the core training loop
# =========================================================================


def _project_flatquant_parameters(module: nn.Module) -> None:
    """Bound transform scales after an optimizer step."""
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "diag_left" in name or "diag_right" in name:
                parameter.data.clamp_(min=0.1, max=10.0)
            elif "diag_scale" in name:
                parameter.data.clamp_(min=1e-4, max=10.0)
            elif "raw_alpha_adc" in name:
                parameter.data.clamp_(min=-2.25, max=100.0)


def _resolve_flatquant_amp_dtype(
    model: nn.Module,
    requested_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Choose calibration autocast dtype without narrowing BF16 models to FP16."""
    supported_dtypes = {torch.float16, torch.bfloat16, torch.float32}
    if requested_dtype is not None:
        if requested_dtype not in supported_dtypes:
            raise ValueError(
                f"Unsupported FlatQuant calibration dtype: {requested_dtype}"
            )
        return requested_dtype

    for parameter in model.parameters():
        if parameter.is_floating_point() and parameter.dtype in supported_dtypes:
            return parameter.dtype
    return torch.float32


def _capture_calibration_batch(
    storage: torch.Tensor,
    batch: torch.Tensor,
    start: int,
    limit: int,
) -> int:
    """Copy every available batch element into calibration storage."""
    count = min(batch.shape[0], limit - start)
    if count <= 0:
        return start
    storage[start:start + count].copy_(batch[:count])
    return start + count


def calibrate_flat_quant(
    model: nn.Module,
    dataloader,
    device: torch.device,
    nsamples: int = 128,
    cali_bsz: int = 4,
    epochs: int = 15,
    flat_lr: float = 5e-3,
    diag_alpha: float = 0.5,
    add_diag: bool = True,
    lwc: bool = True,
    lac: bool = True,
    lambda_clip: float = 0.0,
    lambda_dead: float = 0.0,
    clip_margin: float = 1.0,
    dead_threshold: float = 1.0,
    penalty_projections: list[str] | None = None,
    lambda_band: float = 0.0,
    band_tau_lo: float = 1.0,
    band_tau_hi: float = 64.0,
    band_beta: float = 5.0,
    band_topk_frac: float = 0.2,
    freeze_clip: bool = False,
    kronecker_init: str = "random",
    loss_type: str = "mse",
    huber_delta: float = 1.0,
    lambda_center: float = 0.0,
    propagate_quant_inputs: bool = False,
    propagate_quant_alpha: float = 1.0,
    prop_alpha_early: float | None = None,
    prop_late_start: int = 8,
    diag_attn: bool = True,
    diag_mlp: bool = True,
    diag_mlp_up: bool = True,
    diag_mlp_down: bool = True,
    stochastic_prop: bool = False,
    stochastic_mode: str = "bernoulli",  # "bernoulli" | "beta"
    beta_param: float = 2.0,
    adc_noise_std: float = 0.0,
    amp_dtype: torch.dtype | None = None,
    calibration_layer_indices: set[int] | None = None,
    progress_checkpoint_path: str | None = None,
    progress_stage: str = "stage_a",
    resume_after_layer: int = -1,
) -> nn.Module:
    """Train FlatQuant transforms layer-by-layer using MSE loss.

    Follows the official ``cali_flat_quant`` procedure: each layer is trained
    to reproduce the full-precision layer output, then its output feeds the
    next layer. ``model`` must already carry the FlatQuant wrappers;
    ``dataloader`` yields ``(input_ids, …)`` tuples or dicts with ``input_ids``;
    ``diag_alpha`` is the SmoothQuant exponent of the diagonal initialisation.
    """
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False

    for param in model.parameters():
        param.requires_grad = False

    # Autocast in the model's own dtype; forcing FP16 on a BF16 model overflows late MLP transforms
    dtype = _resolve_flatquant_amp_dtype(model, amp_dtype)
    if torch.cuda.is_available() and dtype in (torch.float16, torch.bfloat16):
        traincast = functools.partial(
            torch.amp.autocast,
            device_type="cuda",
            dtype=dtype,
        )
    else:
        traincast = nullcontext
    logger.info("FlatQuant calibration compute dtype: %s", dtype)

    backbone = get_decoder_backbone(model)
    layers = get_decoder_layers(model)
    hidden_size = model.config.hidden_size

    layers[0] = layers[0].to(device)
    backbone.embed_tokens = backbone.embed_tokens.to(device)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.to(device)

    # Capture the first layer's inputs and kwargs for replay. inps is allocated
    # lazily so its sequence length follows the data, not max_position_embeddings.

    inps = None  # (nsamples, seqlen, hidden_size)
    cache = {"i": 0, "layer_kwargs": None}

    class _Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def __getattr__(self, name):
            """Expose decoder metadata inspected before the layer forward."""
            try:
                return super().__getattr__(name)
            except AttributeError:
                module = super().__getattr__("module")
                return getattr(module, name)

        def forward(self, inp, **kwargs):
            nonlocal inps
            if cache["i"] < nsamples:
                if inps is None:
                    inps = torch.zeros(
                        (nsamples, inp.shape[1], hidden_size),
                        dtype=dtype, device=device,
                    )
                cache["i"] = _capture_calibration_batch(
                    inps,
                    inp,
                    cache["i"],
                    nsamples,
                )
                if cache["layer_kwargs"] is None:
                    cache["layer_kwargs"] = kwargs
            raise ValueError("catch")

    layers[0] = _Catcher(layers[0])
    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= nsamples:
                break
            try:
                ids = batch[0] if isinstance(batch, (list, tuple)) else batch["input_ids"]
                model(ids.to(device))
            except ValueError:
                pass

    actual_nsamples = cache["i"]
    logger.info(f"Captured {actual_nsamples} calibration samples")
    inps = inps[:actual_nsamples]

    # Normalise the captured kwargs to batch 1. Only attention_mask needs explicit
    # expansion for the batched calls; everything else broadcasts.
    layer_kwargs = cache["layer_kwargs"] or {}

    for key in list(layer_kwargs.keys()):
        val = layer_kwargs[key]
        if isinstance(val, torch.Tensor) and val.dim() >= 1 and val.shape[0] > 1:
            layer_kwargs[key] = val[:1]
        elif isinstance(val, tuple):
            layer_kwargs[key] = tuple(
                v[:1] if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] > 1 else v
                for v in val
            )

    batch_kwargs = dict(layer_kwargs)
    attention_mask = layer_kwargs.get("attention_mask")
    if attention_mask is not None:
        batch_kwargs["attention_mask"] = attention_mask.expand(cali_bsz, -1, -1, -1)

    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    backbone.embed_tokens = backbone.embed_tokens.cpu()
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp_inps = inps.float()
    fp_outs = torch.zeros_like(fp_inps)
    # With propagation, quant_inps holds the previous layers' quantised outputs and
    # each layer trains on them against the FP reference; otherwise quant_inps aliases fp_inps.
    quant_inps: torch.Tensor = fp_inps.clone() if propagate_quant_inputs else fp_inps
    if loss_type == "l1":
        loss_func = nn.L1Loss()
    elif loss_type == "huber":
        loss_func = nn.HuberLoss(delta=huber_delta)
    else:
        loss_func = nn.MSELoss()

    num_layers = len(layers)
    selected_layers = (
        set(calibration_layer_indices)
        if calibration_layer_indices is not None
        else None
    )
    if selected_layers is not None:
        invalid_layers = sorted(
            index for index in selected_layers
            if index < 0 or index >= num_layers
        )
        if invalid_layers:
            raise ValueError(
                f"FlatQuant calibration layer indices out of range: "
                f"{invalid_layers}; model has {num_layers} layers"
            )
        logger.info(
            "FlatQuant targeted calibration layers: %s",
            sorted(selected_layers),
        )
    if resume_after_layer < -1 or resume_after_layer >= num_layers:
        raise ValueError(
            f"FlatQuant resume layer {resume_after_layer} is out of range for "
            f"a {num_layers}-layer model"
        )
    if resume_after_layer >= 0:
        logger.info(
            "FlatQuant resuming after completed layer %d",
            resume_after_layer,
        )
    if progress_checkpoint_path and not progress_stage:
        raise ValueError("FlatQuant progress stage must be non-empty")
    layer_bar = tqdm(range(num_layers), desc="FlatQuant layers", unit="layer")
    for i in layer_bar:
        layer_bar.set_postfix(layer=i)
        logger.info(f"========= FlatQuant calibration: Layer {i}/{num_layers - 1} =========")
        layer = layers[i].to(device)

        dtype_dict = {}
        for name, param in layer.named_parameters():
            dtype_dict[name] = param.dtype
        with torch.no_grad():
            layer.float()

        # FP reference outputs
        layer.self_attn._ori_mode = True
        layer.mlp._ori_mode = True
        with torch.no_grad():
            for j in range(actual_nsamples):
                out = layer(fp_inps[j].unsqueeze(0), **layer_kwargs)
                if isinstance(out, tuple):
                    out = out[0]
                fp_outs[j] = out.squeeze(0)
        layer.self_attn._ori_mode = False
        layer.mlp._ori_mode = False

        _inp_bad = torch.isnan(fp_inps[:actual_nsamples]).any() or torch.isinf(fp_inps[:actual_nsamples]).any()
        _out_bad = torch.isnan(fp_outs[:actual_nsamples]).any() or torch.isinf(fp_outs[:actual_nsamples]).any()
        if _inp_bad:
            logger.warning(f"Layer {i}: fp_inps contains NaN/Inf — skipping calibration")
            fp_inps, fp_outs = fp_outs, fp_inps
            continue
        if _out_bad:
            logger.warning(f"Layer {i}: fp_outs (FP reference) contains NaN/Inf — training may be unstable")

        resume_skip = i <= resume_after_layer
        targeted_skip = selected_layers is not None and i not in selected_layers
        if resume_skip or targeted_skip:
            skip_reason = (
                "already present in progress checkpoint"
                if resume_skip
                else "excluded from targeted test"
            )
            logger.info(
                "  layer %d: skipping optimization (%s); forwarding FP reference",
                i,
                skip_reason,
            )
            if resume_skip and propagate_quant_inputs:
                with torch.no_grad():
                    for batch_index in range(actual_nsamples // cali_bsz):
                        start = batch_index * cali_bsz
                        quant_output = layer(
                            quant_inps[start:start + cali_bsz],
                            **batch_kwargs,
                        )
                        if isinstance(quant_output, tuple):
                            quant_output = quant_output[0]
                        quant_inps[start:start + cali_bsz] = (
                            quant_output.detach().float()
                        )
            fp_inps, fp_outs = fp_outs, fp_inps
            for name, param in layer.named_parameters():
                param.requires_grad = False
                if name in dtype_dict:
                    param.data = param.to(dtype_dict[name])
            layers[i] = layer.cpu()
            del layer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        if add_diag:
            if diag_attn:
                layer.self_attn.init_diag_scale(alpha=diag_alpha)
            if diag_mlp:
                layer.mlp.init_diag_scale(alpha=diag_alpha)

        if kronecker_init == "hadamard":
            for _name, _m in layer.named_modules():
                if isinstance(_m, KroneckerTransform):
                    _init_kronecker_hadamard(_m)

        # raw_alpha_adc keeps its large init here; per-tile values are set after training

        layer = layer.to(device)

        for param in layer.parameters():
            param.requires_grad = False

        trained_params = [
            {
                "params": _get_params_by_pattern(
                    layer, ["trans.u_", "trans.v_", "trans.diag_left", "trans.diag_right"],
                ),
                "lr": flat_lr,
            },
        ]
        if add_diag:
            _diag_params = []
            for _n, _p in layer.named_parameters():
                if "diag_scale" not in _n:
                    continue
                _is_attn   = "self_attn" in _n
                _is_mlp_up = "up_gate_trans" in _n
                _is_mlp_dn = "down_trans" in _n
                _should_train = (
                    (_is_attn   and diag_attn) or
                    (_is_mlp_up and diag_mlp and diag_mlp_up) or
                    (_is_mlp_dn and diag_mlp and diag_mlp_down)
                )
                if _should_train:
                    _p.requires_grad_(True)
                    _diag_params.append(_p)
                else:
                    _p.requires_grad_(False)
            if _diag_params:
                trained_params.append({"params": _diag_params, "lr": flat_lr})
        if lwc and not freeze_clip:
            trained_params.append({
                "params": _get_params_by_pattern(layer, ["clip_factor_w"]),
                "lr": flat_lr * 10,
            })
        if lac and not freeze_clip:
            trained_params.append({
                "params": _get_params_by_pattern(layer, ["clip_factor_a"]),
                "lr": flat_lr * 10,
            })

        # Penalty settings live on the modules, not in the shared adc_config dict
        _penalty_projs = penalty_projections or ["o_proj", "down_proj"]
        for _name, _m in layer.named_modules():
            if isinstance(_m, FlatQuantLinear) and _m._adc_config is not None:
                _is_target = any(p in _name for p in _penalty_projs)
                _m._penalty_enabled        = _is_target and (lambda_clip > 0.0 or lambda_dead > 0.0)
                _m._penalty_lambda_clip    = lambda_clip
                _m._penalty_lambda_dead    = lambda_dead
                _m._penalty_clip_margin    = clip_margin
                _m._penalty_dead_threshold = dead_threshold
                _m._band_enabled           = _is_target and (lambda_band > 0.0)
                _m._band_lambda            = lambda_band
                _m._band_tau_lo            = band_tau_lo
                _m._band_tau_hi            = band_tau_hi
                _m._band_beta              = band_beta
                _m._band_topk_frac         = band_topk_frac
                _m._penalty_lambda_center  = lambda_center if _is_target else 0.0
                _m._adc_noise_std          = adc_noise_std

        optimizer = torch.optim.AdamW(trained_params)
        total_steps = epochs * (actual_nsamples // cali_bsz)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=flat_lr * 1e-3,
        )

        # Early layers may use a smaller propagation weight to preserve the FP signal
        _layer_alpha = propagate_quant_alpha
        if prop_alpha_early is not None and i < prop_late_start:
            _layer_alpha = prop_alpha_early

        n_batches = actual_nsamples // cali_bsz
        validation_batches = min(4, n_batches)

        def _validation_objective() -> float:
            """Evaluate fixed clean/propagated batches without updating parameters."""
            total = 0.0
            with torch.no_grad():
                for validation_index in range(validation_batches):
                    start = validation_index * cali_bsz
                    reference = fp_outs[start:start + cali_bsz]
                    with traincast():
                        if propagate_quant_inputs and 0.0 < _layer_alpha < 1.0:
                            clean_output = layer(
                                fp_inps[start:start + cali_bsz],
                                **batch_kwargs,
                            )
                            clean_hidden = (
                                clean_output[0]
                                if isinstance(clean_output, tuple)
                                else clean_output
                            )
                            quant_output = layer(
                                quant_inps[start:start + cali_bsz],
                                **batch_kwargs,
                            )
                            quant_hidden = (
                                quant_output[0]
                                if isinstance(quant_output, tuple)
                                else quant_output
                            )
                            objective = (
                                (1.0 - _layer_alpha)
                                * loss_func(reference, clean_hidden)
                                + _layer_alpha
                                * loss_func(reference, quant_hidden)
                            )
                        else:
                            validation_inputs = (
                                quant_inps[start:start + cali_bsz]
                                if propagate_quant_inputs and _layer_alpha > 0.0
                                else fp_inps[start:start + cali_bsz]
                            )
                            output = layer(validation_inputs, **batch_kwargs)
                            hidden = output[0] if isinstance(output, tuple) else output
                            objective = loss_func(reference, hidden)
                    total += objective.float().item()
            return total / max(validation_batches, 1)

        trainable_parameters = {
            name: parameter
            for name, parameter in layer.named_parameters()
            if parameter.requires_grad
        }
        best_validation = _validation_objective()
        best_parameters = {
            name: parameter.detach().clone()
            for name, parameter in trainable_parameters.items()
        }
        best_epoch = -1
        logger.info(
            "  layer %d initial validation objective=%.4e",
            i,
            best_validation,
        )
        if not math.isfinite(best_validation):
            raise RuntimeError(
                f"FlatQuant layer {i} has a non-finite initial validation "
                "objective; refusing to start calibration"
            )

        _nan_found: list[str] = []
        _nan_reported_tags: set[str] = set()

        def _make_nan_hook(tag: str) -> callable:
            def _hook(module, inp, out):
                if _nan_found:
                    return
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor) and (torch.isnan(t).any() or torch.isinf(t).any()):
                    _nan_found.append(tag)
                    if tag not in _nan_reported_tags:
                        _nan_reported_tags.add(tag)
                        logger.warning(
                            f"Layer {i}: first NaN/Inf tensor → {tag}  "
                            f"shape={list(t.shape)}"
                        )
            return _hook

        _hooks = []
        for name, mod in layer.named_modules():
            _hooks.append(mod.register_forward_hook(_make_nan_hook(name)))

        epoch_bar = tqdm(range(epochs), desc=f"  L{i} epochs", unit="ep", leave=False)
        layer_aborted = False
        invalid_batch_limit = min(4, n_batches)
        for epoch in epoch_bar:
            epoch_mse = 0.0
            epoch_dead = 0.0
            epoch_clip = 0.0
            epoch_center = 0.0
            epoch_band = 0.0
            epoch_pen_count = 0
            nan_count = 0
            consecutive_invalid_batches = 0
            processed_batches = 0
            batch_bar = tqdm(range(n_batches), desc=f"    L{i} E{epoch} batches", unit="batch", leave=False)
            for j in batch_bar:
                processed_batches = j + 1
                idx = j * cali_bsz
                _nan_found.clear()
                # Autocast covers the forward only; the backward runs in float32
                with traincast():
                    _fp_ref = fp_outs[idx:idx + cali_bsz]
                    # QDrop-style stochastic mixing: Bernoulli picks FP or quantised inputs
                    # per batch; Beta(b, b) samples a mixing weight and runs both forwards.
                    if propagate_quant_inputs and stochastic_prop:
                        if stochastic_mode == "bernoulli":
                            _batch_alpha = float(torch.bernoulli(torch.tensor(0.5)).item())
                        else:
                            _batch_alpha = float(
                                torch.distributions.Beta(beta_param, beta_param).sample().item()
                            )
                    else:
                        _batch_alpha = _layer_alpha
                    if propagate_quant_inputs and 0.0 < _batch_alpha < 1.0:
                        _out_fp = layer(fp_inps[idx:idx + cali_bsz], **batch_kwargs)
                        _fp_hidden = _out_fp[0] if isinstance(_out_fp, tuple) else _out_fp
                        _out_q = layer(quant_inps[idx:idx + cali_bsz], **batch_kwargs)
                        quant_out = _out_q[0] if isinstance(_out_q, tuple) else _out_q
                        loss = ((1.0 - _batch_alpha) * loss_func(_fp_ref, _fp_hidden)
                                + _batch_alpha * loss_func(_fp_ref, quant_out))
                    else:
                        if propagate_quant_inputs and _batch_alpha > 0.0:
                            _train_inp = quant_inps[idx:idx + cali_bsz]
                        else:
                            _train_inp = fp_inps[idx:idx + cali_bsz]
                        out = layer(_train_inp, **batch_kwargs)
                        quant_out = out[0] if isinstance(out, tuple) else out
                        loss = loss_func(_fp_ref, quant_out)
                    if lambda_clip > 0.0 or lambda_dead > 0.0 or lambda_band > 0.0 or lambda_center > 0.0:
                        _clip_acc = loss.new_zeros(())
                        _dead_acc = loss.new_zeros(())
                        _center_acc = loss.new_zeros(())
                        _band_acc = loss.new_zeros(())
                        _n_pen = 0
                        _n_center = 0
                        for _, _m in layer.named_modules():
                            if isinstance(_m, FlatQuantLinear):
                                if (_m._penalty_enabled
                                        and _m._last_clip_penalty is not None):
                                    _clip_acc = _clip_acc + _m._last_clip_penalty.to(loss.device)
                                    _dead_acc = _dead_acc + _m._last_dead_penalty.to(loss.device)
                                    _n_pen += 1
                                if (_m._penalty_lambda_center > 0
                                        and _m._last_center_penalty is not None):
                                    _center_acc = _center_acc + _m._last_center_penalty.to(loss.device)
                                    _n_center += 1
                                if (_m._band_enabled
                                        and _m._last_band_penalty is not None):
                                    _band_acc = _band_acc + _m._last_band_penalty.to(loss.device)
                        if _n_pen > 0:
                            loss = loss + lambda_clip * _clip_acc / _n_pen \
                                       + lambda_dead * _dead_acc / _n_pen
                            epoch_clip += (_clip_acc / _n_pen).item()
                            epoch_dead += (_dead_acc / _n_pen).item()
                            epoch_pen_count += 1
                        if _n_center > 0:
                            loss = loss + lambda_center * _center_acc / _n_center
                            epoch_center += (_center_acc / _n_center).item()
                        _n_band = sum(
                            1 for _, _m in layer.named_modules()
                            if isinstance(_m, FlatQuantLinear) and _m._band_enabled
                        )
                        if _n_band > 0:
                            loss = loss + lambda_band * _band_acc / _n_band
                            epoch_band += (_band_acc / _n_band).item()
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    consecutive_invalid_batches += 1
                    batch_bar.set_postfix(loss="NaN", nan=nan_count)
                    scheduler.step()
                    if consecutive_invalid_batches >= invalid_batch_limit:
                        layer_aborted = True
                        logger.error(
                            "Layer %d epoch %d: %d consecutive invalid forward "
                            "batches; aborting the layer and restoring its best checkpoint",
                            i,
                            epoch,
                            consecutive_invalid_batches,
                        )
                        break
                    continue
                epoch_mse += loss.detach().item()
                # Dividing by the detached loss makes the gradient scale-free; in
                # float32 because 1/loss can overflow float16.
                loss_f32 = loss.float()
                normalized_loss = loss_f32 / loss_f32.clone().detach()
                optimizer.zero_grad()
                normalized_loss.backward()
                # Skip the step on any NaN/Inf gradient: clip_grad_norm_ would
                # spread the NaN to every parameter.
                all_params = [p for g in optimizer.param_groups for p in g["params"]]
                has_nan_grad = any(
                    p.grad is not None
                    and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                    for p in all_params
                )
                if has_nan_grad:
                    param_name_map = {id(lp): n for n, lp in layer.named_parameters()}
                    for g in optimizer.param_groups:
                        for p in g["params"]:
                            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                                pname = param_name_map.get(id(p), "<unknown>")
                                finite_mask = ~torch.isnan(p.grad) & ~torch.isinf(p.grad)
                                if finite_mask.any():
                                    gmin = p.grad[finite_mask].min().item()
                                    gmax = p.grad[finite_mask].max().item()
                                else:
                                    gmin = gmax = float("nan")
                                n_nan = torch.isnan(p.grad).sum().item()
                                n_inf = torch.isinf(p.grad).sum().item()
                                logger.warning(
                                    f"Layer {i} batch {j}: NaN/Inf grad in '{pname}'  "
                                    f"nan={n_nan} inf={n_inf}  finite_range=[{gmin:.3e}, {gmax:.3e}]"
                                )
                    nan_count += 1
                    consecutive_invalid_batches += 1
                    batch_bar.set_postfix(loss="NaN/grad", nan=nan_count)
                    optimizer.zero_grad()
                    scheduler.step()
                    if consecutive_invalid_batches >= invalid_batch_limit:
                        layer_aborted = True
                        logger.error(
                            "Layer %d epoch %d: %d consecutive invalid gradient "
                            "batches; aborting the layer and restoring its best checkpoint",
                            i,
                            epoch,
                            consecutive_invalid_batches,
                        )
                        break
                    continue
                consecutive_invalid_batches = 0
                # Guards against blow-up through the 1/diag paths
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()
                # Bound the diagonals: they amplify forward and inverse paths, and
                # diag_scale ends up in the LayerNorm, inflating inference activation scales.
                _project_flatquant_parameters(layer)
                scheduler.step()
                _pf: dict = dict(
                    loss=f"{loss.item():.3e}",
                    mse=f"{epoch_mse / (j + 1 - nan_count):.3e}" if (j + 1 - nan_count) > 0 else "N/A",
                    nan=nan_count,
                )
                if lambda_clip > 0.0 or lambda_dead > 0.0:
                    if _n_pen > 0:
                        _pf["clip"] = f"{(_clip_acc / _n_pen).item():.3e}"
                        _pf["dead"] = f"{(_dead_acc / _n_pen).item():.3e}"
                if lambda_center > 0.0 and _n_center > 0:
                    _pf["center"] = f"{(_center_acc / _n_center).item():.3e}"
                if lambda_band > 0.0 and _n_band > 0:
                    _pf["band"] = f"{(_band_acc / _n_band).item():.3e}"
                batch_bar.set_postfix(**_pf)
            lr = optimizer.param_groups[0]["lr"]
            ok = processed_batches - nan_count
            _epf = dict(
                lr=f"{lr:.2e}",
                mse=f"{epoch_mse:.3e}",
                ok=f"{ok}/{processed_batches}",
            )
            _log_extra = ""
            if epoch_pen_count > 0:
                _mean_dead = epoch_dead / epoch_pen_count
                _mean_clip = epoch_clip / epoch_pen_count
                _epf["dead"] = f"{_mean_dead:.3e}"
                if lambda_clip > 0.0:
                    _epf["clip"] = f"{_mean_clip:.3e}"
                _log_extra = f", dead={_mean_dead:.4e}, clip={_mean_clip:.4e}"
            if lambda_center > 0.0 and n_batches > 0:
                _mean_center = epoch_center / n_batches
                _epf["center"] = f"{_mean_center:.3e}"
                _log_extra += f", center={_mean_center:.4e}"
            if lambda_band > 0.0 and n_batches > 0:
                _mean_band = epoch_band / n_batches
                _epf["band"] = f"{_mean_band:.3e}"
                _log_extra += f", band={_mean_band:.4e}"
            epoch_bar.set_postfix(**_epf)
            logger.info(
                f"  layer {i} epoch {epoch}, lr={lr:.8f}, "
                f"mse={epoch_mse:.4e}, ok_batches={ok}/{processed_batches}"
                f" (target={n_batches}){_log_extra}"
            )
            if layer_aborted:
                break
            validation_objective = _validation_objective()
            logger.info(
                "  layer %d epoch %d validation objective=%.4e",
                i,
                epoch,
                validation_objective,
            )
            if math.isfinite(validation_objective) and validation_objective < best_validation:
                best_validation = validation_objective
                best_epoch = epoch
                with torch.no_grad():
                    for name, parameter in trainable_parameters.items():
                        best_parameters[name].copy_(parameter)

        with torch.no_grad():
            for name, parameter in trainable_parameters.items():
                parameter.copy_(best_parameters[name])
        logger.info(
            "  layer %d restored best checkpoint: epoch=%s validation=%.4e",
            i,
            "initial" if best_epoch < 0 else best_epoch,
            best_validation,
        )
        for name, param in layer.named_parameters():
            if "diag_scale" in name or "diag_left" in name or "diag_right" in name:
                with torch.no_grad():
                    p = param.data
                    logger.info(
                        f"  layer {i} [{name}] "
                        f"min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f}"
                    )
        for h in _hooks:
            h.remove()
        if layer_aborted:
            if best_epoch < 0:
                raise RuntimeError(
                    f"FlatQuant layer {i} became numerically invalid before "
                    "finding an improved checkpoint; refusing to continue"
                )
            logger.warning(
                "Layer %d recovered from invalid batches using epoch %d "
                "(validation %.4e)",
                i,
                best_epoch,
                best_validation,
            )

        # Post-training PACT alpha: per-tile median of the transformed activations
        _fql_with_alpha = [
            m for _, m in layer.named_modules()
            if isinstance(m, FlatQuantLinear) and m.raw_alpha_adc is not None
        ]
        if _fql_with_alpha:
            for _m in _fql_with_alpha:
                _m._alpha_calib_mode = True
                _m._alpha_calib_tiles = []
            with torch.no_grad():
                _n_calib_batches = min(4, actual_nsamples // cali_bsz)
                for j in range(_n_calib_batches):
                    idx = j * cali_bsz
                    layer(fp_inps[idx:idx + cali_bsz], **batch_kwargs)
            for _m in _fql_with_alpha:
                _m._alpha_calib_mode = False
                if _m._alpha_calib_tiles and all(_m._alpha_calib_tiles):
                    _new_raws: list[float] = []
                    for _t_batches in _m._alpha_calib_tiles:
                        if _t_batches:
                            _cat = torch.cat([s.flatten() for s in _t_batches])
                            _sidx = torch.randperm(_cat.numel())[
                                :min(200_000, _cat.numel())
                            ]
                            _p50 = torch.quantile(_cat.abs()[_sidx], 0.50).clamp(min=1e-3)
                            _r = torch.log(torch.expm1(_p50)).clamp(min=-5.0, max=5.0)
                            _new_raws.append(_r.item())
                        else:
                            _new_raws.append(0.541)   # fallback: alpha≈1
                    if len(_new_raws) == _m.raw_alpha_adc.shape[0]:
                        _m.raw_alpha_adc.data.copy_(
                            torch.tensor(_new_raws, device=_m.raw_alpha_adc.device)
                        )
                _m._alpha_calib_tiles = []
            logger.info(
                f"  layer {i}: post-training PACT alpha calibrated for "
                f"{len(_fql_with_alpha)} projections"
            )

        if propagate_quant_inputs:
            with torch.no_grad():
                for _j in range(actual_nsamples // cali_bsz):
                    _idx = _j * cali_bsz
                    _qo = layer(quant_inps[_idx:_idx + cali_bsz], **batch_kwargs)
                    if isinstance(_qo, tuple):
                        _qo = _qo[0]
                    quant_inps[_idx:_idx + cali_bsz] = _qo.detach().float()
            logger.info(f"  layer {i}: propagated quantized activations → next layer")

        # Swap buffers: this layer's outputs are the next layer's inputs
        fp_inps, fp_outs = fp_outs, fp_inps

        for name, param in layer.named_parameters():
            param.requires_grad = False
            if name in dtype_dict:
                param.data = param.to(dtype_dict[name])
        layers[i] = layer.cpu()
        del layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress_checkpoint_path:
            save_flat_transforms(
                model,
                progress_checkpoint_path,
                metadata={
                    "stage": progress_stage,
                    "last_completed_layer": i,
                    "num_layers": num_layers,
                    "amp_dtype": str(dtype),
                    "propagate_quant_inputs": propagate_quant_inputs,
                },
            )
            logger.info(
                "FlatQuant progress checkpoint updated after layer %d: %s",
                i,
                progress_checkpoint_path,
            )

    del inps, fp_inps, fp_outs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    logger.info("FlatQuant calibration complete")
    return model


def _get_params_by_pattern(
    module: nn.Module, patterns: list[str],
) -> list[nn.Parameter]:
    """Collect parameters whose names contain any of *patterns*."""
    params = []
    for name, param in module.named_parameters():
        if any(p in name for p in patterns):
            param.requires_grad = True
            params.append(param)
    return params


# =========================================================================
# Part 6 — Sanity-check helpers: calibration vs. inference outputs
# =========================================================================

def capture_layer_outputs(
    model: nn.Module,
    sample_input: dict,
    device: torch.device,
) -> dict:
    """Capture per-layer FlatQuant wrapper outputs for a fixed sample.

    Returns ``{layer_idx: {'mlp': tensor_cpu, 'attn': tensor_cpu}}``; usable
    before and after ``reparameterize_model()`` + ADC conversion.
    """
    outputs: dict = {}
    hooks: list = []

    for i, layer in enumerate(get_decoder_layers(model)):
        outputs[i] = {}

        if isinstance(layer.mlp, FlatQuantLlamaMLP):
            def _mlp_hook(__m, __inp, out, idx=i):  # noqa: ARG001
                outputs[idx]["mlp"] = out.detach().cpu()
            hooks.append(layer.mlp.register_forward_hook(_mlp_hook))

        if isinstance(layer.self_attn, FlatQuantLlamaAttention):
            def _attn_hook(__m, __inp, out, idx=i):  # noqa: ARG001
                # The attention forward returns (hidden_state, past_kv, ...)
                tensor = out[0] if isinstance(out, (tuple, list)) else out
                outputs[idx]["attn"] = tensor.detach().cpu()
            hooks.append(layer.self_attn.register_forward_hook(_attn_hook))

    # The model may still be on CPU after layer-by-layer calibration, regardless of `device`
    try:
        actual_device = next(model.parameters()).device
    except StopIteration:
        actual_device = device

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            input_ids = sample_input["input_ids"].to(actual_device)
            attn_mask = sample_input.get("attention_mask")
            kwargs = {}
            if attn_mask is not None:
                kwargs["attention_mask"] = attn_mask.to(actual_device)
            model(input_ids=input_ids, **kwargs)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return outputs


def compare_layer_outputs(
    before: dict,
    after: dict,
    log: "logging.Logger | None" = None,
) -> dict:
    """Compare per-layer outputs from two :func:`capture_layer_outputs` calls.

    Returns ``{layer_idx: {part: {'mse': float, 'rel_error': float}}}`` with
    *part* in ``'mlp'``, ``'attn'``.
    """
    if log is None:
        log = logger

    results: dict = {}
    all_mse: list = []
    all_rel: list = []

    for i in sorted(before.keys()):
        results[i] = {}
        for part in ("mlp", "attn"):
            b_dict = before.get(i, {})
            a_dict = after.get(i, {})
            if part not in b_dict or part not in a_dict:
                continue
            b = b_dict[part].float()
            a = a_dict[part].float()
            mse = float((b - a).pow(2).mean())
            ref = float(b.pow(2).mean())
            rel = mse / (ref + 1e-10)
            results[i][part] = {"mse": mse, "rel_error": rel}
            all_mse.append(mse)
            all_rel.append(rel)
            log.debug(f"  Layer {i:3d} {part}: MSE={mse:.4e}  rel={rel:.3%}")

    if all_mse:
        log.info(
            "E3 Sanity Check — calibration vs inference mismatch:\n"
            f"  Mean MSE:       {sum(all_mse) / len(all_mse):.4e}\n"
            f"  Max  MSE:       {max(all_mse):.4e}\n"
            f"  Mean rel error: {sum(all_rel) / len(all_rel):.3%}\n"
            f"  Max  rel error: {max(all_rel):.3%}"
        )
    else:
        log.warning("E3: no layer outputs were captured — check model wrapping")

    return results


# =========================================================================
# Part 7 — Save / load transforms
# =========================================================================

def save_flat_transforms(
    model: nn.Module,
    path: str,
    metadata: dict | None = None,
) -> None:
    """Save FlatQuant transform state dicts for all layers.

    Includes the LWC/LAC clip factors and alpha_adc; the reparameterised weights depend on them.
    """
    transforms = {}
    if metadata is not None:
        transforms["_metadata"] = dict(metadata)
    for i, layer in enumerate(get_decoder_layers(model)):
        state = {}
        if isinstance(layer.self_attn, FlatQuantLlamaAttention):
            state["attn_ln_trans"] = layer.self_attn.ln_trans.state_dict()
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                fql = getattr(layer.self_attn, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    proj_state = {}
                    if fql.lwc and hasattr(fql, "clip_factor_w_max"):
                        proj_state["clip_factor_w_max"] = fql.clip_factor_w_max.data
                        proj_state["clip_factor_w_min"] = fql.clip_factor_w_min.data
                    if hasattr(fql, "a_quantizer") and fql.a_quantizer.lac:
                        proj_state["clip_factor_a"] = fql.a_quantizer.clip_factor.data
                    if fql.raw_alpha_adc is not None:
                        proj_state["raw_alpha_adc"] = fql.raw_alpha_adc.data.clone()
                    if proj_state:
                        state[f"attn_{proj_name}_clip"] = proj_state
        if isinstance(layer.mlp, FlatQuantLlamaMLP):
            state["mlp_up_gate_trans"] = layer.mlp.up_gate_trans.state_dict()
            state["mlp_down_trans"] = layer.mlp.down_trans.state_dict()
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                fql = getattr(layer.mlp, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    proj_state = {}
                    if fql.lwc and hasattr(fql, "clip_factor_w_max"):
                        proj_state["clip_factor_w_max"] = fql.clip_factor_w_max.data
                        proj_state["clip_factor_w_min"] = fql.clip_factor_w_min.data
                    if hasattr(fql, "a_quantizer") and fql.a_quantizer.lac:
                        proj_state["clip_factor_a"] = fql.a_quantizer.clip_factor.data
                    if fql.raw_alpha_adc is not None:
                        proj_state["raw_alpha_adc"] = fql.raw_alpha_adc.data.clone()
                    if proj_state:
                        state[f"mlp_{proj_name}_clip"] = proj_state
        if state:
            transforms[i] = state
    absolute_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temporary_path = f"{absolute_path}.tmp.{os.getpid()}"
    torch.save(transforms, temporary_path)
    os.replace(temporary_path, absolute_path)
    logger.info(f"Saved FlatQuant transforms to {path}")


def load_flat_transform_metadata(path: str) -> dict:
    """Read optional checkpoint metadata without exposing layer state."""
    transforms = torch.load(path, map_location="cpu")
    metadata = transforms.get("_metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid FlatQuant checkpoint metadata in {path}")
    return dict(metadata)


def load_flat_transforms(model: nn.Module, path: str) -> nn.Module:
    """Load pre-trained FlatQuant transforms and clip factors into an already-wrapped model."""
    try:
        _device = next(model.parameters()).device
    except StopIteration:
        _device = torch.device("cpu")

    transforms = torch.load(path, map_location=_device)
    for i, state in transforms.items():
        if not isinstance(i, int):
            continue
        layer = get_decoder_layers(model)[i]

        if "attn_ln_trans" in state and isinstance(layer.self_attn, FlatQuantLlamaAttention):
            layer.self_attn.ln_trans.load_state_dict(state["attn_ln_trans"])
            layer.self_attn.ln_trans.to(_device)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            clip_key = f"attn_{proj_name}_clip"
            if clip_key in state and isinstance(layer.self_attn, FlatQuantLlamaAttention):
                fql = getattr(layer.self_attn, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    ps = state[clip_key]
                    if "clip_factor_w_max" in ps and hasattr(fql, "clip_factor_w_max"):
                        fql.clip_factor_w_max.data.copy_(ps["clip_factor_w_max"].to(_device))
                        fql.clip_factor_w_min.data.copy_(ps["clip_factor_w_min"].to(_device))
                    if "clip_factor_a" in ps and fql.a_quantizer.lac:
                        fql.a_quantizer.clip_factor.data.copy_(ps["clip_factor_a"].to(_device))
                    if "raw_alpha_adc" in ps and fql.raw_alpha_adc is not None:
                        fql.raw_alpha_adc.data.copy_(ps["raw_alpha_adc"].to(_device))

        if "mlp_up_gate_trans" in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
            layer.mlp.up_gate_trans.load_state_dict(state["mlp_up_gate_trans"])
            layer.mlp.up_gate_trans.to(_device)
        if "mlp_down_trans" in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
            layer.mlp.down_trans.load_state_dict(state["mlp_down_trans"])
            layer.mlp.down_trans.to(_device)
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            clip_key = f"mlp_{proj_name}_clip"
            if clip_key in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
                fql = getattr(layer.mlp, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    ps = state[clip_key]
                    if "clip_factor_w_max" in ps and hasattr(fql, "clip_factor_w_max"):
                        fql.clip_factor_w_max.data.copy_(ps["clip_factor_w_max"].to(_device))
                        fql.clip_factor_w_min.data.copy_(ps["clip_factor_w_min"].to(_device))
                    if "clip_factor_a" in ps and fql.a_quantizer.lac:
                        fql.a_quantizer.clip_factor.data.copy_(ps["clip_factor_a"].to(_device))
                    if "raw_alpha_adc" in ps and fql.raw_alpha_adc is not None:
                        fql.raw_alpha_adc.data.copy_(ps["raw_alpha_adc"].to(_device))

    logger.info(f"Loaded FlatQuant transforms from {path}")
    return model


def propagate_alpha_adc_to_tiled(model: nn.Module) -> None:
    """Propagate learned alpha_adc from FlatQuantLinear to TiledLinearADC.

    Call after ``replace_linear_with_adc`` and before any quantised inference.
    """
    from .adc_layers import TiledLinearADC
    n_propagated = 0
    for _, module in model.named_modules():
        if not isinstance(module, FlatQuantLinear):
            continue
        if module.raw_alpha_adc is None:
            continue
        if not isinstance(module.linear, TiledLinearADC):
            continue
        with torch.no_grad():
            alphas = torch.nn.functional.softplus(module.raw_alpha_adc).clamp(min=1e-6)
        if alphas.numel() == 1:
            module.linear.set_alpha_adc(float(alphas.item()))
        else:
            module.linear.set_alpha_adc([float(a) for a in alphas])
        n_propagated += 1
    logger.info(f"Propagated alpha_adc to {n_propagated} TiledLinearADC layers")
