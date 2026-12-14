"""Converter behaviour in isolation, on random tensors, in a few seconds on CPU.

    python examples/minimal_forward.py

Prints the step size, the two failure modes, and the digital zero-point
correction of the unsigned readout, so the formulas of the paper can be checked
without downloading a checkpoint.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.adc_layers import TiledLinearADC  # noqa: E402

M = 256          # tile width
BX = BW = 4      # activation and weight code widths
BA = 8           # converter width
K = 16           # ADC scaling factor
D_IN, D_OUT = 4 * M, 64


def main() -> None:
    torch.manual_seed(0)

    layer = TiledLinearADC(
        D_IN, D_OUT, bias=False,
        bx=BX, bw=BW, ba=BA, k=K,
        signed_activations=True, mvm_limit=M,
        use_kurtosis_loss=False,
    ).float().eval()

    x = torch.randn(8, D_IN)
    layer(x)

    tile = layer.tiles[0]
    step = tile.delta
    span = (1 << BA) * step

    print("Configuration")
    print(f"  tile width M           : {M}")
    print(f"  code widths b_x = b_w  : {BX}")
    print(f"  converter width b_a    : {BA}")
    print(f"  scaling factor k       : {K}")
    print(f"  tiles per projection   : {layer.n_tiles}")
    print()
    print("Converter geometry")
    print(f"  step  Delta            : {step:.4f}")
    print(f"  code limits            : [{tile.na}, {tile.pa}]")
    print(f"  full-scale span        : {span:.1f}")
    print()

    act_q, w_q = tile.activation_quantizer, tile.weight_quantizer
    levels = float(act_q.qmax)
    x0 = x[:, :M]
    s_x = x0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / levels
    code_x = torch.round(x0 / s_x).clamp(act_q.qmin, act_q.qmax)
    code_w = torch.round(tile.weight / w_q.scale.view(-1, 1)).clamp(w_q.qmin, w_q.qmax)
    partial = F.linear(code_x, code_w)

    codes = torch.clamp(torch.floor(partial / step), tile.na, tile.pa)
    dead = (codes == 0).float().mean().item()
    substep = (partial.abs() < step).float().mean().item()
    clipped = ((torch.floor(partial / step) < tile.na)
               | (torch.floor(partial / step) > tile.pa)).float().mean().item()

    print("Diagnostics on one tile")
    print(f"  dead_rate  (code == 0) : {dead:.4f}")
    print(f"  |Z| < Delta            : {substep:.4f}   <- twice dead_rate, one-sided floor")
    print(f"  clip_rate              : {clipped:.4f}")
    print(f"  distinct codes used    : {int(codes.unique().numel())} of {1 << BA}")
    print()

    print("Failure modes of a flooring converter")
    for value, label in ((0.5 * step, "0 <= Z < Delta"),
                         (-0.5 * step, "-Delta < Z < 0")):
        code = int(torch.floor(torch.tensor(value) / step).item())
        print(f"  {label:16s} -> code {code:4d}")
    print("  the dead zone is therefore one-sided")
    print()

    zeta = 1 << (BX - 1)
    x_u, w_u = code_x + zeta, code_w + zeta
    p_u = F.linear(x_u, w_u)
    step_u = M * ((1 << BX) - 1) * ((1 << BW) - 1) / ((1 << BA) * K)
    correction = (zeta * w_u.sum(dim=1)
                  + zeta * x_u.sum(dim=-1, keepdim=True)
                  - float(M) * zeta * zeta)
    residual = (p_u - correction - partial).abs().max().item()

    print("Unsigned shift-subtract readout")
    print(f"  zero point zeta        : {zeta}")
    print(f"  step  Delta_u          : {step_u:.4f}")
    print(f"  shifted sums are >= 0  : {bool((p_u >= 0).all())}")
    print(f"  typical shifted sum    : {p_u.mean().item():.0f} against a span of "
          f"{(1 << BA) * step_u:.0f}")
    print(f"  max |p_u - correction - Z| : {residual:.6f}  <- exact before conversion")
    print()

    dense = F.linear(x, torch.cat([t.weight for t in layer.tiles], dim=1))
    with_adc = layer(x)
    layer.set_bypass_adc(True)
    without_adc = layer(x)
    layer.set_bypass_adc(False)

    print("Relative error against the dense floating-point projection")
    print(f"  converter enabled      : "
          f"{((with_adc - dense).norm() / dense.norm()).item():.4f}")
    print(f"  converter bypassed     : "
          f"{((without_adc - dense).norm() / dense.norm()).item():.4f}")


if __name__ == "__main__":
    main()
