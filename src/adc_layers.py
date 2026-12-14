import torch
import torch.nn as nn
import torch.nn.functional as F
from .grad_functions import *
from .utils import *


class LearnableQuantizer(nn.Module):
    """
    Learnable quantizer with proper gradient flow to scale parameters
    """
    def __init__(self, 
                 num_bits: int = 8, 
                 symmetric: bool = True,
                 per_channel: bool = False,
                 channel_dim: int = 0):
        super().__init__()
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.channel_dim = channel_dim
        
        if symmetric:
            self.qmin = -(2 ** (num_bits - 1))
            self.qmax = 2 ** (num_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** num_bits - 1
        
        init_scale = 0.01 if symmetric else 0.02
        self.scale = nn.Parameter(torch.tensor([init_scale], dtype=torch.float32))
        self._scale_initialized = not per_channel
        
        if not symmetric:
            init_zp = (self.qmax + self.qmin) / 2.0
            self.zero_point = nn.Parameter(torch.tensor([init_zp], dtype=torch.float32))
            self._zp_initialized = not per_channel
        else:
            self.register_buffer('zero_point', torch.zeros(1))
            self._zp_initialized = True
        
        self._mode = 'calibration'
        
    def set_mode(self, mode: str):
        """
        Set quantizer mode:
        - 'calibration': Initialize scales using input statistics (EMA updates, no gradients)
        - 'qat': Learn scales via gradients (gradients enabled, NO EMA updates)
        - 'fixed': Freeze scales (no updates at all)
        """
        if mode not in ['calibration', 'qat', 'fixed']:
            raise ValueError(f"Invalid mode '{mode}'. Must be 'calibration', 'qat', or 'fixed'")
        
        self._mode = mode
        
        if mode == 'calibration' or mode == 'fixed':
            self.scale.requires_grad = False
            if not self.symmetric:
                self.zero_point.requires_grad = False
        elif mode == 'qat':
            self.scale.requires_grad = True
            if not self.symmetric:
                self.zero_point.requires_grad = True
    
    def _initialize_parameters(self, x: torch.Tensor):
        """Initialize parameters with correct shape on first forward pass"""
        if self.per_channel and not self._scale_initialized:
            channel_size = x.shape[self.channel_dim]
            
            with torch.no_grad():
                if self.channel_dim == 0:
                    x_reshaped = x.view(channel_size, -1)
                    x_absmax = x_reshaped.abs().max(dim=1)[0] # [channel_size]
                else:
                    x_transposed = x.transpose(self.channel_dim, 0)
                    x_reshaped = x_transposed.contiguous().view(channel_size, -1)
                    x_absmax = x_reshaped.abs().max(dim=1)[0]
                
                init_scale = x_absmax / (2 ** (self.num_bits - 1) - 1)
                init_scale = torch.where(init_scale == 0, torch.ones_like(init_scale) * 0.1, init_scale)
                
                # Resize in place so the Parameter object is kept
                self.scale.data = self.scale.data.new_zeros(channel_size)
                self.scale.data.copy_(init_scale)
            
            self._scale_initialized = True
            
            if not self.symmetric and not self._zp_initialized:
                with torch.no_grad():
                    self.zero_point.data = self.zero_point.data.new_zeros(channel_size)
                self._zp_initialized = True
    
    def update_params(self, x: torch.Tensor):
        """EMA update of the quantization parameters from input statistics (calibration mode)."""
        if not self.training:
            return
            
        with torch.no_grad():

            if self.per_channel:
                if self.channel_dim == 0:
                    x_reshaped = x.view(x.shape[0], -1)
                    x_min = x_reshaped.min(dim=1)[0]
                    x_max = x_reshaped.max(dim=1)[0]
                else:
                    x_transposed = x.transpose(self.channel_dim, 0).contiguous()
                    x_reshaped = x_transposed.view(x_transposed.shape[0], -1)
                    x_min = x_reshaped.min(dim=1)[0]
                    x_max = x_reshaped.max(dim=1)[0]
            else:
                x_min = x.min()
                x_max = x.max()
            
            if self.symmetric:
                x_absmax = torch.max(x_min.abs(), x_max.abs())
                new_scale = x_absmax / (2 ** (self.num_bits - 1) - 1)
                new_scale = torch.where(new_scale == 0, torch.ones_like(new_scale) * 0.1, new_scale)
                
                momentum = 0.01
                self.scale.data = (1 - momentum) * self.scale.data + momentum * new_scale
                
            else:
                new_scale = (x_max - x_min) / (2 ** self.num_bits - 1)
                new_zero_point = -x_min / new_scale
                new_zero_point = torch.clamp(new_zero_point, self.qmin, self.qmax)
                
                momentum = 0.01
                self.scale.data = (1 - momentum) * self.scale.data + momentum * new_scale
                self.zero_point.data = (1 - momentum) * self.zero_point.data + momentum * new_zero_point
                
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._initialize_parameters(x)
        
        if self._mode == 'calibration':
            self.update_params(x)
        
        if torch.isnan(self.scale).any() or (self.scale <= 0).any():
            print("Warning: Invalid scale detected, resetting")
            with torch.no_grad():
                if self.per_channel:
                    self.scale.data.fill_(0.1)
                else:
                    self.scale.data.fill_(0.1)
        
        if self.per_channel:
            shape = [1] * x.ndim
            shape[self.channel_dim] = -1
            scale_broadcasted = self.scale.view(shape)
            
            if not self.symmetric:
                zero_point_broadcasted = self.zero_point.view(shape)
            else:
                zero_point_broadcasted = torch.zeros_like(scale_broadcasted)
        else:
            scale_broadcasted = self.scale
            if not self.symmetric:
                zero_point_broadcasted = self.zero_point
            else:
                zero_point_broadcasted = torch.zeros_like(scale_broadcasted)
        
        # Broadcast views for the computation, original parameters for their gradients
        result = StraightThroughQuantize.apply(
            x, scale_broadcasted, zero_point_broadcasted, self.qmin, self.qmax, 
            self.symmetric, self.per_channel, self.channel_dim,
            self.scale, self.zero_point
        )
        
        return result

class QATLinearADC(nn.Linear):
    """
    ADC-based Quantization-Aware Training Linear layer
    
    Implements ADC quantization from the paper with:
    - Equation 2: ADC quantization with floor operation
    - Equation 3: Fixed analytical delta calculation
    - Equation 4: A-shift (activation shifting) for better ADC utilization
    - Equation 6 & 7: W-reshape (kurtosis penalty) for weight distribution reshaping
    """
    def __init__(self, 
                 in_features: int, 
                 out_features: int, 
                 bias: bool = True,
                 bx: int = 8,  # Activation bits
                 bw: int = 8,  # Weight bits
                 ba: int = 8,  # ADC bits
                 k: int = 4,   # ADC scaling factor (Eq. 3)
                 ashift: bool = False,
                 signed_activations: bool = False,
                 use_kurtosis_loss: bool = True,
                 kurtosis_weight: float = 0.0006,  # lambda_kappa in the paper
                 target_kurtosis: float = 1.8,  # kurtosis of a uniform distribution
                 mult_noise_std: float = 0.0):  # std of multiplicative Gaussian noise before ADC
        super().__init__(in_features, out_features, bias)
        
        self.bx = bx
        self.bw = bw
        self.ba = ba
        self.k = k
        self.ashift = ashift
        self.signed_activations = signed_activations
        self.mult_noise_std = float(mult_noise_std)
        
        self.use_kurtosis_loss = use_kurtosis_loss
        self.kurtosis_weight = kurtosis_weight
        self.target_kurtosis = target_kurtosis
        
        self.activation_quantizer = LearnableQuantizer(
            num_bits=bx,
            symmetric=signed_activations,
            per_channel=False
        )
        
        self.weight_quantizer = LearnableQuantizer(
            num_bits=bw,
            symmetric=True,
            per_channel=True,
            channel_dim=0
        )
        
        if signed_activations:
            self._activation_level_magnitude = float(2 ** (bx - 1) - 1)
        else:
            self._activation_level_magnitude = float(2 ** bx - 1)
        self._weight_level_max = float(2 ** (bw - 1) - 1)
        
        # Step size (Eq. 3) and code limits
        denom = float((2 ** ba) * k)
        self.delta = (2.0 * float(in_features) * self._activation_level_magnitude * self._weight_level_max) / denom

        self.na = -(2 ** (ba - 1))
        self.pa = 2 ** (ba - 1) - 1
        
        # A-shift constant (Eq. 4)
        if ashift:
            self.C = 2 ** (bx - 1)
        else:
            self.C = 0
        
        # bypass_adc: integer MVM without the converter; bypass_all: plain F.linear
        self.bypass_adc = False
        self.bypass_all = False
        # PACT-style activation clip; when set it replaces the per-token amax so
        # that outliers do not dominate the activation codes.
        self.alpha_adc: float | None = None
    
    def set_quantizer_mode(self, mode: str):
        """Set mode for all quantizers in this layer; see LearnableQuantizer.set_mode."""
        self.activation_quantizer.set_mode(mode)
        self.weight_quantizer.set_mode(mode)
    
    def set_adc_bits(self, ba: int):
        """Set the ADC bit width and recompute delta (Eq. 3) and the code limits."""
        self.ba = ba
        
        denom = float((2 ** ba) * self.k)
        self.delta = (2.0 * float(self.in_features) * self._activation_level_magnitude * self._weight_level_max) / denom
        
        self.na = -(2 ** (ba - 1))
        self.pa = 2 ** (ba - 1) - 1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bypass_all:
            w = self.weight.to(x.dtype)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)

        # Quantization math in float32, the dtype of the quantizer parameters; cast back at the end
        input_dtype = x.dtype
        x = x.float()

        # Activation codes use the per-token amax, or the PACT clip when set, not the
        # calibrated activation_quantizer.scale
        act_q = self.activation_quantizer
        qmin_x, qmax_x = act_q.qmin, act_q.qmax
        act_levels = float(qmax_x)

        if self.alpha_adc is not None and not self.bypass_adc:
            # With bypass_adc the per-token amax is kept, so that path matches training
            alpha_t = x.new_tensor(self.alpha_adc)
            x_c = x.clamp(-alpha_t, alpha_t)
            s_x = alpha_t / act_levels
            code_x = round_ste(x_c / s_x).clamp(qmin_x, qmax_x)
        else:
            # Per-token scale, [B, 1]
            s_x = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / act_levels
            code_x = round_ste(x / s_x).clamp(qmin_x, qmax_x)

        w_q = self.weight_quantizer
        s_w_vec = w_q.scale
        s_w_b = s_w_vec.view(-1, 1)

        # safe_divide clips the gradient w.r.t. the scale; round_ste is a straight-through round
        code_w = round_ste(safe_divide(self.weight, s_w_b))
        qmin_w, qmax_w = w_q.qmin, w_q.qmax
        code_w = torch.clamp(code_w, qmin_w, qmax_w)

        # One ADC on the full dot product (Eq. 2); k enters only through delta (Eq. 3)

        y_int = F.linear(code_x, code_w, bias=None)

        if self.bypass_adc:
            adc_output = y_int
        else:
            # Multiplicative noise on the analog partial sum models conductance variation
            if self.mult_noise_std > 0.0:
                noise = torch.randn_like(y_int) * self.mult_noise_std + 1.0
                if torch.is_grad_enabled():
                    # Straight-through: the noise is in the forward value only, so autograd
                    # does not retain the per-tile noise tensors, which saves memory during LoRA calibration.
                    y_int = y_int + (y_int * noise - y_int).detach()
                else:
                    y_int = y_int * noise
            y_adc_codes = floor_ste(y_int / self.delta)
            y_adc_codes = torch.clamp(y_adc_codes, self.na, self.pa)
            adc_output = y_adc_codes * self.delta

        # W-reshape penalty (Eq. 6, 7)
        if self.training and self.use_kurtosis_loss:
            self._last_kurtosis_loss = self.kurtosis_weight * compute_kurtosis_loss(
                self.weight, self.target_kurtosis
            )
        else:
            self._last_kurtosis_loss = torch.tensor(0.0, device=adc_output.device, dtype=adc_output.dtype)

        # Dequantize: [B, 1] * [out] -> [B, out]
        y_real = adc_output * s_x * s_w_vec

        if self.bias is not None:
            y_real = y_real + self.bias

        return y_real.to(input_dtype)
    
    def get_auxiliary_losses(self) -> dict:
        """Get kurtosis (W-reshape) loss for this layer (Paper Equation 6 & 7)."""
        return {'total': getattr(self, '_last_kurtosis_loss', torch.tensor(0.0))}


class TiledLinearADC(nn.Module):
    """
    Tiled Linear layer with ADC quantization.
    Splits in_features so each tile fits within mvm_limit.
    Each tile is a QATLinearADC with its own M=in_features_tile for correct delta.
    """
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool = True,
                 bx: int = 8,
                 bw: int = 8,
                 ba: int = 8,
                 k:  int = 4,
                 ashift: bool = False,
                 signed_activations: bool = False,
                 mvm_limit: int = 512,
                 use_kurtosis_loss: bool = True,
                 kurtosis_weight: float = 0.0006,
                 target_kurtosis: float = 1.8,
                 mult_noise_std: float = 0.0,
                 logger=None):
        super().__init__()
        self.logger = logger
        self.in_features_total = in_features
        self.out_features = out_features
        self.mvm_limit = mvm_limit
        self.mult_noise_std = float(mult_noise_std)

        n_tiles = 1
        tile_in = in_features
        while (tile_in > mvm_limit) and (tile_in % 2 == 0):
            n_tiles *= 2
            tile_in //= 2
        if tile_in > mvm_limit:
            raise ValueError("in_features is not divisible by a power of 2 to meet mvm_limit")

        self.n_tiles = n_tiles
        self.in_features_tile = tile_in

        self.tiles = nn.ModuleList()
        for i in range(n_tiles):
            use_bias = bias if i == 0 else False
            self.tiles.append(
                QATLinearADC(
                    in_features=tile_in,
                    out_features=out_features,
                    bias=use_bias,
                    bx=bx, bw=bw, ba=ba, k=k,
                    ashift=ashift,
                    signed_activations=signed_activations,
                    use_kurtosis_loss=use_kurtosis_loss,
                    kurtosis_weight=kurtosis_weight,
                    target_kurtosis=target_kurtosis,
                    mult_noise_std=mult_noise_std,
                )
            )
    
    def set_alpha_adc(self, alpha: "float | list[float] | None") -> None:
        """Set PACT-style activation clip threshold.

        Args:
            alpha: Scalar float (same for all tiles), list of per-tile floats
                   (length must match n_tiles), or None to revert to the
                   per-token amax.
        """
        if alpha is None or isinstance(alpha, float):
            for tile in self.tiles:
                tile.alpha_adc = alpha
        else:
            for i, tile in enumerate(self.tiles):
                tile.alpha_adc = float(alpha[i]) if i < len(alpha) else float(alpha[-1])

    def set_bypass_adc(self, bypass: bool):
        """Enable/disable ADC bypass for all tiles."""
        for tile in self.tiles:
            tile.bypass_adc = bypass

    def set_mult_noise_std(self, std: float):
        """Set std of the multiplicative Gaussian noise (before ADC) for all tiles."""
        self.mult_noise_std = float(std)
        for tile in self.tiles:
            tile.mult_noise_std = float(std)
    
    def set_bypass_all(self, bypass: bool):
        """Enable/disable FULL bypass for all tiles (plain linear, no quantization)."""
        for tile in self.tiles:
            tile.bypass_all = bypass
    
    def set_quantizer_mode(self, mode: str):
        """Set mode for all quantizers in all tiles"""
        for tile in self.tiles:
            tile.set_quantizer_mode(mode)
    
    def set_adc_bits(self, ba: int):
        """Set the ADC bit width of every tile."""
        for tile in self.tiles:
            tile.set_adc_bits(ba)
    
    def get_adc_bits(self) -> int:
        """Get current ADC bit precision from first tile"""
        return self.tiles[0].ba if self.tiles else 8
    
    def get_auxiliary_losses(self) -> dict:
        """Get aggregated kurtosis loss from all tiles."""
        total = torch.tensor(0.0)
        for tile in self.tiles:
            total = total + tile.get_auxiliary_losses()['total']
        return {'total': total}

    def train(self, mode: bool = True):
        super().train(mode)
        for t in self.tiles:
            t.train(mode)
        return self

    def eval(self):
        super().eval()
        for t in self.tiles:
            t.eval()
        return self

    def load_weights(self, linear: nn.Linear):
        """Split weights from an nn.Linear across tiles along dim=1 (in_features)."""
        w = linear.weight  # [out_features, in_features]
        if w.shape[1] != self.in_features_total:
            raise ValueError("Input linear width mismatch.")

        splits = torch.split(w, self.in_features_tile, dim=1)
        if len(splits) != self.n_tiles:
            raise RuntimeError("Unexpected number of splits; check tiling.")

        with torch.no_grad():
            for i, t in enumerate(self.tiles):
                t.weight.copy_(splits[i])
                if (linear.bias is not None) and (t.bias is not None):
                    t.bias.copy_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features_total:
            raise ValueError(f"Expected last dim={self.in_features_total}, got {x.shape[-1]}")

        orig_shape = x.shape                  # (..., F)
        x2d = x.reshape(-1, self.in_features_total)   # [B*, F]
        batch_size_2d = x2d.shape[0]

        y2d = torch.zeros(batch_size_2d, self.out_features, dtype=x2d.dtype, device=x2d.device)

        tile_in = self.in_features_tile
        for i, t in enumerate(self.tiles):
            if x2d.is_contiguous():
                xi = x2d.narrow(1, i * tile_in, tile_in)
            else:
                xi = x2d[:, i * tile_in:(i + 1) * tile_in]

            yi = t(xi)                         # [B*, out_features]
            y2d.add_(yi)

        y = y2d.reshape(*orig_shape[:-1], self.out_features)  # (..., out_features)
        return y
