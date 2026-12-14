"""Post-conversion calibration of the ADC activation/weight scales."""

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .adc_layers import QATLinearADC, TiledLinearADC

logger = logging.getLogger(__name__)


class ADCCalibrator:
    """Calibrates ADC quantizers using activation statistics"""

    def __init__(self, model: nn.Module, method: str = "minmax", bx: int = 8, bw: int = 8):
        self.model = model
        self.method = method
        self.bx = bx
        self.bw = bw
        self.stats = {}
        self._current_attention_mask = None

    def register_hooks(self):
        """Register forward hooks to collect activation statistics."""
        hooks = []
        calibrator = self

        def make_hook(name):
            def hook(module, input, output):
                if name not in calibrator.stats:
                    calibrator.stats[name] = {
                        'act_min': [], 'act_max': [], 'act_absmax': [],
                        'w_min': [], 'w_max': [], 'w_absmax': [],
                        'y_int_min': [], 'y_int_max': [], 'y_int_absmax': [],
                        'module': module,
                    }

                x = input[0].detach()

                mask = calibrator._current_attention_mask
                if mask is not None:
                    if x.ndim == 3 and mask.ndim == 2 and mask.shape[0] == x.shape[0] and mask.shape[1] == x.shape[1]:
                        bool_mask = mask.bool()
                        x_valid = x[bool_mask]
                    elif x.ndim == 2 and mask.ndim == 2:
                        flat_mask = mask.reshape(-1).bool()
                        if flat_mask.shape[0] == x.shape[0]:
                            x_valid = x[flat_mask]
                        else:
                            x_valid = x
                    else:
                        x_valid = x
                else:
                    x_valid = x

                if x_valid.numel() == 0:
                    return

                calibrator.stats[name]['act_min'].append(x_valid.min().item())
                calibrator.stats[name]['act_max'].append(x_valid.max().item())
                calibrator.stats[name]['act_absmax'].append(x_valid.abs().max().item())

                w = module.weight.detach()
                calibrator.stats[name]['w_min'].append(w.min().item())
                calibrator.stats[name]['w_max'].append(w.max().item())
                calibrator.stats[name]['w_absmax'].append(w.abs().max().item())

                with torch.no_grad():
                    act_q = module.activation_quantizer
                    s_x = act_q.scale.to(x_valid.device)
                    if act_q.symmetric:
                        code_x = torch.clamp(torch.round(x_valid / s_x), act_q.qmin, act_q.qmax)
                    else:
                        zp_x = act_q.zero_point.to(x_valid.device)
                        code_x_temp = torch.clamp(torch.round(x_valid / s_x + zp_x), 0, act_q.qmax)
                        if hasattr(module, 'ashift') and module.ashift:
                            code_x = code_x_temp - module.C
                        else:
                            code_x = code_x_temp - zp_x

                    w_q = module.weight_quantizer
                    s_w_vec = w_q.scale.to(w.device)
                    s_w_b = s_w_vec.view(-1, 1)
                    code_w = torch.clamp(torch.round(w / s_w_b), w_q.qmin, w_q.qmax)

                    y_int = F.linear(code_x, code_w, bias=None)

                    calibrator.stats[name]['y_int_min'].append(y_int.min().item())
                    calibrator.stats[name]['y_int_max'].append(y_int.max().item())
                    calibrator.stats[name]['y_int_absmax'].append(y_int.abs().max().item())

            return hook

        for name, module in self.model.named_modules():
            if isinstance(module, QATLinearADC):
                hook = module.register_forward_hook(make_hook(name))
                hooks.append(hook)
            elif isinstance(module, TiledLinearADC):
                for tile_idx, tile in enumerate(module.tiles):
                    tile_name = f"{name}.tiles.{tile_idx}"
                    hook = tile.register_forward_hook(make_hook(tile_name))
                    hooks.append(hook)

        logger.info(f"Registered {len(hooks)} calibration hooks")
        return hooks

    def calibrate(self, dataloader, num_batches: int = 100):
        """Run calibration on dataloader."""
        logger.info(f"Running calibration on {num_batches} batches...")

        self.model.eval()
        hooks = self.register_hooks()

        with torch.no_grad():
            for i, batch in enumerate(tqdm(dataloader, total=num_batches, desc="Calibrating")):
                if i >= num_batches:
                    break
                batch = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                self._current_attention_mask = batch.get("attention_mask", None)
                try:
                    _ = self.model(**batch)
                except Exception as e:
                    logger.warning(f"Error in batch {i}: {e}")
                    continue
                finally:
                    self._current_attention_mask = None

        for hook in hooks:
            hook.remove()
        logger.info(f"Collected stats for {len(self.stats)} layers")

    def compute_optimal_params(self) -> dict[str, dict]:
        """Compute optimal quantization scales from collected statistics."""
        optimal_params = {}
        all_act_scales = []
        all_w_scales = []
        all_y_int_targets = []

        for name, stats in self.stats.items():
            if not stats['y_int_absmax']:
                continue

            act_absmax_arr = np.array(stats['act_absmax'])
            act_min_arr = np.array(stats['act_min'])
            act_max_arr = np.array(stats['act_max'])
            w_absmax_arr = np.array(stats['w_absmax'])
            y_int_absmax_arr = np.array(stats['y_int_absmax'])

            module = stats.get('module')
            if module and hasattr(module, 'activation_quantizer'):
                is_symmetric = module.activation_quantizer.symmetric
            else:
                is_symmetric = True

            if self.method == "minmax":
                act_absmax = act_absmax_arr.max()
                act_min_val = act_min_arr.min()
                act_max_val = act_max_arr.max()
                w_absmax = w_absmax_arr.max()
                y_int_target = y_int_absmax_arr.max()
            elif self.method == "percentile":
                act_absmax = np.percentile(act_absmax_arr, 99.9)
                act_min_val = np.percentile(act_min_arr, 0.1)
                act_max_val = np.percentile(act_max_arr, 99.9)
                w_absmax = np.percentile(w_absmax_arr, 99.9)
                y_int_target = np.percentile(y_int_absmax_arr, 99.9)
            elif self.method == "mse":
                act_absmax = self._find_mse_optimal_threshold(act_absmax_arr)
                act_min_val = act_min_arr.min()
                act_max_val = act_max_arr.max()
                w_absmax = self._find_mse_optimal_threshold(w_absmax_arr)
                y_int_target = self._find_mse_optimal_threshold(y_int_absmax_arr)
            else:
                act_absmax = act_absmax_arr.max()
                act_min_val = act_min_arr.min()
                act_max_val = act_max_arr.max()
                w_absmax = w_absmax_arr.max()
                y_int_target = y_int_absmax_arr.max()

            w_levels = 2 ** (self.bw - 1) - 1
            optimal_w_scale = max(w_absmax, 1e-8) / float(w_levels)

            if is_symmetric:
                act_levels = 2 ** (self.bx - 1) - 1
                optimal_act_scale = max(act_absmax, 1e-8) / float(act_levels)
                optimal_act_zp = 0.0
            else:
                act_range = max(act_max_val - act_min_val, 1e-8)
                act_qmax = 2 ** self.bx - 1
                optimal_act_scale = act_range / float(act_qmax)
                optimal_act_zp = float(np.clip(
                    np.round(-act_min_val / optimal_act_scale), 0, act_qmax
                ))

            optimal_params[name] = {
                'act_scale': optimal_act_scale,
                'act_zero_point': optimal_act_zp,
                'act_symmetric': is_symmetric,
                'w_scale': optimal_w_scale,
                'y_int_target': y_int_target,
            }

            all_act_scales.append(optimal_act_scale)
            all_w_scales.append(optimal_w_scale)
            all_y_int_targets.append(y_int_target)


        return optimal_params

    def _find_mse_optimal_threshold(self, values: np.ndarray) -> float:
        """Find threshold that minimizes MSE"""
        candidates = np.percentile(values, [90, 95, 99, 99.5, 99.9, 100])
        best_mse = float('inf')
        best_threshold = candidates[-1]
        for threshold in candidates:
            clipped = np.clip(values, -threshold, threshold)
            mse = np.mean((values - clipped) ** 2)
            if mse < best_mse:
                best_mse = mse
                best_threshold = threshold
        return best_threshold

    def apply_calibration(self, optimal_params: dict[str, dict]):
        """Apply calibrated scales to the model. Does NOT change delta (hardware constant)."""
        logger.info("Applying calibrated scales to model...")
        updated_act = 0
        updated_w = 0

        for name, module in self.model.named_modules():
            if isinstance(module, QATLinearADC) and name in optimal_params:
                params = optimal_params[name]
                with torch.no_grad():
                    if hasattr(module, 'activation_quantizer'):
                        act_q = module.activation_quantizer
                        old_scale = act_q.scale.item()
                        act_q.scale.copy_(torch.tensor(params['act_scale'], dtype=torch.float32))
                        act_q._scale_initialized = True

                        if not act_q.symmetric:
                            old_zp = act_q.zero_point.item()
                            act_q.zero_point.copy_(torch.tensor(params['act_zero_point'], dtype=torch.float32))
                            act_q._zp_initialized = True
                            logger.info(
                                f"{name} [ACT asym]: scale {old_scale:.6f} -> {params['act_scale']:.6f}, "
                                f"zp {old_zp:.2f} -> {params['act_zero_point']:.2f}"
                            )
                        else:
                            logger.info(f"{name} [ACT sym]: scale {old_scale:.6f} -> {params['act_scale']:.6f}")
                        updated_act += 1

                    if hasattr(module, 'weight_quantizer'):
                        w_q = module.weight_quantizer
                        old_scale_mean = w_q.scale.mean().item() if w_q.scale.numel() > 0 else 0.01

                        if w_q.per_channel:
                            weight = module.weight.detach()
                            if w_q.channel_dim == 0:
                                per_channel_absmax = weight.abs().max(dim=1)[0]
                            else:
                                weight_transposed = weight.transpose(w_q.channel_dim, 0)
                                per_channel_absmax = weight_transposed.contiguous().view(weight_transposed.shape[0], -1).abs().max(dim=1)[0]
                            per_channel_absmax = torch.clamp(per_channel_absmax, min=1e-6)
                            w_levels = 2 ** (self.bw - 1) - 1
                            new_scales = per_channel_absmax / float(w_levels)
                            if w_q.scale.numel() != new_scales.numel():
                                w_q.scale.data = w_q.scale.data.new_zeros(new_scales.shape)
                            w_q.scale.data.copy_(new_scales)
                            w_q._scale_initialized = True
                        else:
                            w_q.scale.copy_(torch.tensor(params['w_scale'], dtype=torch.float32))
                            w_q._scale_initialized = True

                        new_scale_mean = w_q.scale.mean().item()
                        logger.info(f"{name} [W sym]: scale {old_scale_mean:.6f} -> {new_scale_mean:.6f}")
                        updated_w += 1

        logger.info(f"Updated {updated_act} activation quantizers and {updated_w} weight quantizers")
        logger.info("NOTE: ADC delta values remain as hardware-defined constants")
