"""FP8 (E4M3) linears for the transformer blocks.

Weights are quantized once with a per-tensor scale; activations get a dynamic
per-tensor scale on every call. The product runs in cuBLASLt through
``torch._scaled_mm`` and returns BF16. This halves the block weights on the GPU
and changes the output slightly, so it is opt-in.

The quantization kernels and the linear are adapted from flashvsr-sm89-ops
(https://github.com/aireet/flashvsr-sm89-ops, Apache-2.0) as vendored in
FlashVSR_plus, by way of the RelayVSR fork (https://github.com/sh202603/RelayVSR).
"""

import warnings

import torch
import torch.nn as nn
import triton
import triton.language as tl

FP8_MAX = 448.0  # largest finite float8_e4m3fn value


@triton.jit
def _absmax_kernel(x_ptr, amax_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.atomic_max(amax_ptr, tl.max(tl.abs(x), axis=0))


@triton.jit
def _quant_kernel(x_ptr, amax_ptr, out_ptr, n, FP8_MAX: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    s = tl.maximum(tl.load(amax_ptr), 1e-12) / FP8_MAX
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Saturate: an out-of-range value would become NaN in e4m3fn.
    v = tl.minimum(tl.maximum(x / s, -FP8_MAX), FP8_MAX)
    tl.store(out_ptr + offs, v.to(tl.float8e4nv), mask=mask)


def quantize_fp8(x2: torch.Tensor):
    """Contiguous [M, K] -> (FP8 codes, FP32 scale), without a host sync."""
    n = x2.numel()
    amax = torch.zeros(1, dtype=torch.float32, device=x2.device)
    block = 8192 if n >= 8192 else triton.next_power_of_2(max(n, 1))
    grid = (triton.cdiv(n, block),)
    warps = 4 if block <= 2048 else 8
    _absmax_kernel[grid](x2, amax, n, BLOCK=block, num_warps=warps)
    x8 = torch.empty(x2.shape, dtype=torch.float8_e4m3fn, device=x2.device)
    _quant_kernel[grid](x2, amax, x8, n, FP8_MAX=FP8_MAX, BLOCK=block, num_warps=warps)
    return x8, amax.clamp_min(1e-12) / FP8_MAX


class FP8Linear(nn.Module):
    """Drop-in for an ``nn.Linear`` on a CUDA BF16 path."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach()
        scale = (weight.abs().amax().float() / FP8_MAX).clamp(min=1e-12)
        self.register_buffer("w_scale", scale, persistent=False)
        self.register_buffer(
            "weight", (weight.float() / scale).to(torch.float8_e4m3fn), persistent=False
        )
        bias = None if linear.bias is None else linear.bias.detach().to(torch.bfloat16)
        self.register_buffer("bias", bias, persistent=False)
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def _apply(self, fn, recurse=True):
        # ``module.to(dtype=...)`` would silently cast the FP8 weight back.
        dtypes = (self.weight.dtype, self.w_scale.dtype)
        super()._apply(fn, recurse)
        if (self.weight.dtype, self.w_scale.dtype) != dtypes:
            raise TypeError("FP8Linear cannot change dtype; convert after the final cast.")
        return self

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        x8, scale = quantize_fp8(x2.contiguous())
        y = torch._scaled_mm(
            x8,
            self.weight.t(),
            scale_a=scale,
            scale_b=self.w_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        return y.reshape(*shape[:-1], self.out_features)


def _probe(device):
    """Raise unless this GPU and cuBLASLt build provide the FP8 product."""
    if torch.cuda.get_device_capability(device) < (8, 9):
        raise RuntimeError("FP8 needs an sm89+ GPU (RTX 40 series or newer)")
    linear = nn.Linear(64, 48, device=device, dtype=torch.bfloat16)
    out = FP8Linear(linear)(torch.randn(40, 64, device=device, dtype=torch.bfloat16))
    if not torch.isfinite(out.float()).all():
        raise RuntimeError("FP8 product returned non-finite values")


def _targets(block):
    """(parent, attribute) of every linear evaluated per step in one block.

    The cross-attention K/V projections are skipped: they only build the static
    text K/V and are released once it exists (``text_kv`` in runtime/transformer.py).
    """
    yield from ((block.attn1, name) for name in ("to_q", "to_k", "to_v"))
    yield block.attn1.to_out, "0"
    yield block.attn2, "to_q"
    yield block.attn2.to_out, "0"
    yield block.ffn.net[0], "proj"
    yield block.ffn.net, "2"


def fp8_usable(device) -> bool:
    """Whether this GPU and build can run the FP8 product; warns when they cannot."""
    try:
        _probe(torch.device(device))
    except Exception as error:  # noqa: BLE001 - any failure means "keep bf16"
        warnings.warn(
            f"FP8 weights disabled ({type(error).__name__}: {error}); using bf16.",
            stacklevel=3,
        )
        return False
    return True


@torch.no_grad()
def convert_block_fp8(block) -> int:
    """Replace the linears of one BF16 block on the GPU in place; returns their number."""
    count = 0
    for parent, name in _targets(block):
        linear = getattr(parent, name)
        if not isinstance(linear, nn.Linear):
            raise RuntimeError("unexpected block layout")
        # One layer at a time, so bf16 and FP8 copies of the block never coexist.
        setattr(parent, name, FP8Linear(linear))
        count += 1
    return count
