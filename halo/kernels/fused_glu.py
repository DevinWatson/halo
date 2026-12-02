"""Fused GLU combines for MoE expert compute and dense/shared MLPs: pure Hopper (sm_90a) raw CUDA C++ + Inline PTX
strided/packed kernels serve SiLU, tanh-GELU and the clamped SwiGLU family with ZERO Triton and ZERO spills.
:meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as one buffer,
so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch

from halo.env import env_flag
from halo.kernels.sm90_mistral4_ptx import get_mistral4_ptx_ext

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

_PTX_GLU_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    ext = get_mistral4_ptx_ext()
    if ext is not None and gate.dtype in _PTX_GLU_DTYPES and up.dtype == gate.dtype:
        return ext.glu_strided_fwd_cuda(
            gate,
            up,
            int(combine.activation),
            float(combine.alpha),
            float(combine.limit),
            bool(combine.clamp_activated),
            bool(combine.up_plus_one),
        )
    return combine._eager(gate, up)


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    ext = get_mistral4_ptx_ext()
    ext.glu_strided_bwd_cuda(
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        int(combine.activation),
        float(combine.alpha),
        float(combine.limit),
        bool(combine.clamp_activated),
        bool(combine.up_plus_one),
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """Pure Hopper sm_90a PTX GLU combine (zero Triton, zero spills, zero copies on packed halves)."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if (
            gate.is_cuda
            and fused_glu_enabled()
            and gate.dtype in _PTX_GLU_DTYPES
            and up.dtype == gate.dtype
            and get_mistral4_ptx_ext() is not None
        ):
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if (
            gate_up.is_cuda
            and fused_glu_enabled()
            and gate_up.dtype in _PTX_GLU_DTYPES
            and get_mistral4_ptx_ext() is not None
        ):
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def packed_fwd(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Raw forward-only packed GLU without autograd wrapping (for fused MoE autograd surgery)."""
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        if rows2d.is_cuda and fused_glu_enabled() and rows2d.dtype in _PTX_GLU_DTYPES:
            out = _glu_forward(rows2d[:, :width], rows2d[:, width:], self)
            return out.view(*shape[:-1], width)
        return self._eager(rows2d[:, :width], rows2d[:, width:]).view(*shape[:-1], width)

    def packed_bwd_only(self, gate_up: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
        """Raw backward-only packed GLU returning ``grad_gate_up``."""
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ext = (
            get_mistral4_ptx_ext()
            if (rows2d.is_cuda and fused_glu_enabled() and rows2d.dtype in _PTX_GLU_DTYPES)
            else None
        )
        if ext is not None:
            grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], self)
            return grad.view(shape)
        with torch.enable_grad():
            gu_req = rows2d.detach().requires_grad_(True)
            out = self._eager(gu_req[:, :width], gu_req[:, width:])
            (grad,) = torch.autograd.grad(out, gu_req, grad_out.reshape_as(out))
        return grad.view(shape)

    def packed_bwd_with_act(self, gate_up: torch.Tensor, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass Hopper PTX packed GLU backward emitting ``(grad_gate_up, recomputed_glu_out)``."""
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        n_rows = rows2d.shape[0]
        width = shape[-1] // 2
        ext = (
            get_mistral4_ptx_ext()
            if (rows2d.is_cuda and fused_glu_enabled() and rows2d.dtype in _PTX_GLU_DTYPES)
            else None
        )
        if ext is not None:
            grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            act_out = torch.empty((n_rows, width), device=rows2d.device, dtype=rows2d.dtype)
            ext.glu_strided_bwd_with_act_cuda(
                rows2d[:, :width],
                rows2d[:, width:],
                grad_out.contiguous().view(n_rows, width),
                grad[:, :width],
                grad[:, width:],
                act_out,
                int(self.activation),
                float(self.alpha),
                float(self.limit),
                bool(self.clamp_activated),
                bool(self.up_plus_one),
            )
            return grad.view(shape), act_out.view(*shape[:-1], width)
        with torch.enable_grad():
            gu_req = rows2d.detach().requires_grad_(True)
            out = self._eager(gu_req[:, :width], gu_req[:, width:])
            (grad,) = torch.autograd.grad(out, gu_req, grad_out.reshape_as(out))
        return grad.view(shape), out.detach().view(*shape[:-1], width)

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
