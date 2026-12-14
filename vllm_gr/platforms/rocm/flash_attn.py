# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt vLLM's FlashAttention varlen call contract to ROCm FlashAttention.

On ROCm, ``vllm.v1.attention.backends.fa_utils`` exports the upstream
``flash_attn`` (Composable Kernel) ``flash_attn_varlen_func``, whose signature
differs from ``vllm.vllm_flash_attn``. Beam attention is written against the
vLLM contract, so this adapter maps it onto the upstream FA2 API:

* ``seqused_k`` becomes ``cu_seqlens_k``; with ``block_table`` the CK kernel
  reads per-sequence key lengths from the ``cu_seqlens_k`` differences.
* ``return_softmax_lse`` returns ``(out, lse)`` with ``lse`` shaped
  ``[num_heads, total_q]``, matching the vLLM FA2 varlen layout.
* ``fa_version``, ``num_splits`` and ``scheduler_metadata`` tune CUDA
  kernels only and are ignored. Sinks (``s_aux``) and logits soft-capping are rejected.

The CK paged-KV kernel requires a KV block size divisible by
``ROCM_PAGED_KV_BLOCK_SIZE``; ``RocmBeamAttentionBackend`` selects it.
The Triton AMD backend (``FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE``, used where
CK is unavailable, e.g. RDNA / some MI300 images) has no paged varlen path.
Uniform-length paged queries prefer AITER ``flash_attn_with_kvcache`` with
``block_table`` so paged KV is never gathered. Ragged query lengths still
gather into a contiguous buffer (static shapes for graph capture).
Set ``VLLM_GR_ROCM_AITER_PAGED_KV=0`` to force the gather fallback
(``VLLM_GR_ROCM_AITER_PAGED_DECODE`` is accepted as a legacy alias).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch

#: Paged-KV block granularity required by the ROCm CK FlashAttention kernel.
ROCM_PAGED_KV_BLOCK_SIZE = 128


def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:
    cu = torch.zeros(lengths.numel() + 1, dtype=torch.int32, device=lengths.device)
    torch.cumsum(lengths.to(torch.int32), dim=0, out=cu[1:])
    return cu


@lru_cache(maxsize=1)
def is_available() -> bool:
    """Whether the upstream ``flash_attn`` package that this adapter calls imports.

    vLLM's own availability check can also be satisfied by AITER's varlen function on
    some GPUs, but this adapter always calls upstream ``flash_attn``.
    """
    try:
        from flash_attn import flash_attn_varlen_func  # noqa: F401
    except ImportError:
        return False
    return True


def _uses_triton_backend() -> bool:
    """Whether upstream ``flash_attn`` dispatches to its Triton AMD backend."""
    from flash_attn import flash_attn_interface

    return bool(getattr(flash_attn_interface, "USE_TRITON_ROCM", False))


def gather_paged_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    max_seqlen_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack paged ``[blocks, block_size, heads, dim]`` KV into varlen rows.

    Returns ``(key, value, cu_seqlens_k)``. Shapes depend only on the batch
    size and ``max_seqlen_k``; lengths are read on the device, so the copy is
    valid inside a captured graph. Rows past each length go to a scratch row.
    """
    batch = seqused_k.numel()
    block_size = key_cache.shape[1]
    device = key_cache.device
    lengths = seqused_k.to(torch.int64)
    cu_seqlens_k = _cu_seqlens(seqused_k)
    token = torch.arange(max_seqlen_k, device=device)
    column = (token // block_size).clamp_(max=block_table.shape[1] - 1)
    # Index the cache by block and in-block offset. Flattening the first two
    # dimensions would copy the whole cache for strided layouts (such as LBHNC
    # views) on every attention call.
    blocks = block_table.to(torch.int64)[:, column].clamp_(0, key_cache.shape[0] - 1)
    offsets = (token % block_size).expand_as(blocks)
    valid = token.unsqueeze(0) < lengths.unsqueeze(1)
    scratch = batch * max_seqlen_k
    target = torch.where(
        valid, cu_seqlens_k[:-1].to(torch.int64).unsqueeze(1) + token, scratch
    ).flatten()
    blocks, offsets = blocks.flatten(), offsets.flatten()
    packed = []
    for cache in (key_cache, value_cache):
        out = cache.new_empty(scratch + 1, *cache.shape[2:])
        out.index_copy_(0, target, cache[blocks, offsets])
        packed.append(out[:scratch])
    return packed[0], packed[1], cu_seqlens_k


def _aiter_paged_kv_enabled() -> bool:
    """Whether AITER's paged ``flash_attn_with_kvcache`` path may be used.

    On Triton-AMD FlashAttention builds, Beam otherwise gathers paged KV into a
    contiguous buffer before every paged attention call. AITER can read
    ``block_table`` directly and skips that gather when query lengths are uniform.
    """
    flag = os.environ.get("VLLM_GR_ROCM_AITER_PAGED_KV")
    if flag is None:
        flag = os.environ.get("VLLM_GR_ROCM_AITER_PAGED_DECODE", "1")
    if flag.strip().lower() in {"0", "false", "off", "no"}:
        return False
    try:
        from aiter.ops.triton.mha import flash_attn_with_kvcache  # noqa: F401
    except ImportError:
        return False
    return True


def _flash_attn_with_kvcache_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int],
    alibi_slopes: torch.Tensor | None,
    return_softmax_lse: bool,
    out: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Uniform-length paged attention via AITER (no gather).

    ``q`` is FA2 varlen ``[total_q, heads, dim]``. When every request packs to
    ``max_seqlen_q`` tokens (``total_q == batch * max_seqlen_q``), reshape to
    AITER's ``[batch, Sq, heads, dim]``. That shape check is host-side and
    graph-capture safe: if ``sum(lengths) == batch * max_seqlen_q`` with each
    length ``<= max_seqlen_q``, every length equals ``max_seqlen_q``.

    Returns ``None`` when the batch is ragged / not fully packed so the caller
    can gather instead.
    """
    from aiter.ops.triton.mha import flash_attn_with_kvcache

    del cu_seqlens_q  # uniformity is implied by total_q == batch * max_seqlen_q
    if q.ndim != 3:
        raise ValueError(f"expected q [total_q, heads, dim], got {tuple(q.shape)}")
    batch = int(seqused_k.numel())
    if batch == 0 or int(block_table.shape[0]) != batch or max_seqlen_q <= 0:
        return None
    if q.shape[0] != batch * max_seqlen_q:
        return None
    # AITER's kv-cache kernel is not CUDA-graph capture safe on this stack; the
    # gather fallback uses only capture-friendly ops. During capture/replay of
    # vLLM graphs we must stay on gather; eager Beam attention can still skip it.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    seqlen_q = max_seqlen_q

    q_bshd = q.view(batch, seqlen_q, q.shape[1], q.shape[2])
    result = flash_attn_with_kvcache(
        q_bshd,
        k_cache,
        v_cache,
        cache_seqlens=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=0.0,
        block_table=block_table,
        alibi_slopes=alibi_slopes,
        return_softmax_lse=return_softmax_lse,
    )
    if return_softmax_lse:
        attn_bshd, lse_bhs = result
        # AITER: out [B, Sq, H, D], lse [B, H, Sq] -> FA2 varlen [total_q, H, D], [H, total_q]
        attn_out = attn_bshd.reshape(q.shape[0], q.shape[1], q.shape[2]).contiguous()
        if lse_bhs.ndim == 3:
            lse = lse_bhs.permute(1, 0, 2).reshape(q.shape[1], q.shape[0]).contiguous()
        else:
            lse = lse_bhs.reshape(q.shape[1], q.shape[0]).contiguous()
    else:
        attn_out = result.reshape(q.shape[0], q.shape[1], q.shape[2]).contiguous()
        lse = None
    del max_seqlen_k  # validated by caller via seqused_k / block_table geometry
    if out is not None:
        out.copy_(attn_out)
        attn_out = out
    if return_softmax_lse:
        return attn_out, lse
    return attn_out


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_q: int,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_k: int,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: Any = None,
    softcap: float | None = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    return_softmax_lse: bool = False,
    out: torch.Tensor | None = None,
    s_aux: torch.Tensor | None = None,
    fa_version: int | None = None,
    num_splits: int = 0,
    scheduler_metadata: Any = None,
    **unsupported: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run ROCm FlashAttention with the vLLM ``flash_attn_varlen_func`` contract."""
    del fa_version, num_splits, scheduler_metadata
    if unsupported:
        raise TypeError(f"ROCm FlashAttention does not support {sorted(unsupported)}")
    if s_aux is not None:
        raise NotImplementedError("ROCm FlashAttention does not support attention sinks")
    if softcap:
        # The CK kernel accepts this argument and ignores it, so passing it on would
        # silently compute uncapped attention.
        raise NotImplementedError("ROCm FlashAttention does not support logits soft-capping")
    window = (-1, -1) if window_size is None else tuple(int(x) for x in window_size)

    # Triton-AMD FA has no native paged varlen path. Prefer AITER's paged
    # kv-cache kernel for uniform query lengths (skips gather_paged_kv).
    if (
        block_table is not None
        and _uses_triton_backend()
        and seqused_k is not None
        and cu_seqlens_k is None
        and _aiter_paged_kv_enabled()
    ):
        aiter_out = _flash_attn_with_kvcache_paged(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            seqused_k=seqused_k,
            block_table=block_table,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window,
            alibi_slopes=alibi_slopes,
            return_softmax_lse=return_softmax_lse,
            out=out,
        )
        if aiter_out is not None:
            return aiter_out

    from flash_attn import flash_attn_varlen_func as _rocm_flash_attn_varlen_func

    if block_table is not None and _uses_triton_backend():
        if seqused_k is None:
            raise ValueError("Paged ROCm Triton FlashAttention requires seqused_k")
        k, v, cu_seqlens_k = gather_paged_kv(k, v, block_table, seqused_k, max_seqlen_k)
        block_table = seqused_k = None
    if cu_seqlens_k is None:
        if seqused_k is None:
            raise ValueError("cu_seqlens_k or seqused_k is required")
        cu_seqlens_k = _cu_seqlens(seqused_k)
    elif seqused_k is not None and block_table is None:
        raise ValueError("ROCm FlashAttention cannot combine cu_seqlens_k with seqused_k")
    if block_table is not None and k.shape[1] % ROCM_PAGED_KV_BLOCK_SIZE:
        raise ValueError(
            f"ROCm paged FlashAttention requires a KV block size divisible by "
            f"{ROCM_PAGED_KV_BLOCK_SIZE}, got {k.shape[1]}"
        )
    result = _rocm_flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window,
        softcap=0.0,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_softmax_lse,
        block_table=block_table,
    )
    if return_softmax_lse:
        attn_out, lse = result[0], result[1]
    else:
        attn_out, lse = result, None
    if out is not None:
        out.copy_(attn_out)
        attn_out = out
    if return_softmax_lse:
        return attn_out, lse
    return attn_out
