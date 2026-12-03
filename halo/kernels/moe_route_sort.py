"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a pure Hopper (sm_90a) PTX O(N) atomic-free
counting sort using hardware ``match.any.sync.b32`` (zero Triton, zero bitonic sorts, zero host syncs); off CUDA
the torch construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map
from halo.kernels.sm90_mistral4_ptx import get_mistral4_ptx_ext, replay_slot_pop, replay_slot_store

RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)

_MAX_PTX_LOCAL_EXPERTS = 512
_MAX_PTX_TOP_K = 256
_PTX_WEIGHT_DTYPES = (torch.float32, torch.bfloat16)


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None:
            dest, sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = cached
            ctx.save_for_backward(dest)
            ctx.weights_shape = weights.shape
            ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
            ctx.set_materialize_grads(False)
            return sorted_token_idx, sorted_weights.view_as(sorted_weights), sorted_expert_ids, offs, inv_map
        n_rows, top_k = experts.shape
        n_valid = n_rows * top_k if counts is None else sum(counts)
        if not experts.is_contiguous():
            experts = experts.contiguous()
        if not weights.is_contiguous():
            weights = weights.contiguous()
        ext = get_mistral4_ptx_ext()
        offs, shift, ok = ext.moe_route_hist_scan_cuda(experts, int(num_local_experts), int(n_valid))
        # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
        dest, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = ext.moe_route_place_cuda(
            experts, weights, shift, int(num_local_experts), int(n_valid)
        )
        if replay_info is not None and not replay_info[2]:
            need = (
                dest.nbytes
                + sorted_token_idx.nbytes
                + sorted_weights.nbytes
                + sorted_expert_ids.nbytes
                + offs.nbytes
                + inv_map.nbytes
            )
            replay_slot_store(
                replay_info[0],
                replay_info[1],
                weights.device,
                need,
                (
                    dest.detach(),
                    sorted_token_idx.detach(),
                    sorted_weights.detach(),
                    sorted_expert_ids.detach(),
                    offs.detach(),
                    inv_map.detach(),
                ),
            )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None, None
        (dest,) = ctx.saved_tensors
        # The zero padded on at n_valid is every non-local slot's gradient.
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest.long())
        return grad.view(ctx.weights_shape), None, None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    replay_info: tuple[dict, str, bool] | None = None,
):
    return _CountingSort.apply(weights, experts, num_local_experts, counts, replay_info)


def _argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    replay_info: tuple[dict, str, bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if (
        experts.is_cuda
        and experts.dtype == torch.long
        and weights.dtype in _PTX_WEIGHT_DTYPES
        and 0 < num_local_experts <= _MAX_PTX_LOCAL_EXPERTS
        and 0 < experts.shape[1] <= _MAX_PTX_TOP_K
        and get_mistral4_ptx_ext() is not None
    ):
        return _counting_sort(experts, weights, num_local_experts, counts, replay_info)
    return _argsort_routing(experts, weights, num_local_experts, counts)


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
