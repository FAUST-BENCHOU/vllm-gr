# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam attention for the ROCm GR platform.

``RocmGRPlatform`` selects ``RocmBeamAttentionBackend`` through
``beam_attention_backend_cls``. Its Impl takes this module as its ``_ops``, the
kernels it owns. Both reuse the CUDA Beam backend, metadata and GPU primitives and
differ only where ROCm FlashAttention does:

* it has FA2 semantics only, so the version is fixed and there is no FA3 prefill;
* it has no attention sinks and does not apply logits soft-capping;
* it is reached through the adapter in ``flash_attn.py``, whose LSE already has the
  canonical layout (no single-query GQA reordering);
* the CK paged-KV kernel needs 128-token KV blocks.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from functools import cached_property, partial
from types import ModuleType
from typing import Any

from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_gr.v1.attention.backends import beam_attn_gpu as gpu
from vllm_gr.v1.attention.backends.cuda.beam_attn import (
    CudaBeamAttentionBackend,
    CudaBeamAttentionImpl,
)

from .flash_attn import ROCM_PAGED_KV_BLOCK_SIZE, flash_attn_varlen_func, is_available

#: ROCm FlashAttention through the vLLM call contract.
ROCM_FLASH_ATTN = gpu.FlashAttnOps(varlen=flash_attn_varlen_func, swaps_single_query_gqa_lse=False)

reshape_and_cache = gpu.reshape_and_cache
cache_unshared_kv = gpu.cache_unshared_kv
validate_short_suffix_attention = gpu.validate_short_suffix_attention

prefill_attention = partial(gpu.prefill_attention, ops=ROCM_FLASH_ATTN)
cascade_attention = partial(gpu.cascade_attention, ops=ROCM_FLASH_ATTN)


def get_flash_attn_version(
    *,
    requires_alibi: bool = False,
    head_size: int | None = None,
) -> int | None:
    """ROCm FlashAttention implements FA2 (vLLM itself reports no version here)."""
    return 2 if is_available() else None


def supports_sinks() -> bool:
    return False


def resolve_prefill_flash_attn_version(
    requested: int | str | None,
    decode_version: int,
    **_: object,
) -> int:  # keyword options (head size, KV dtype, ...) do not matter: there is only FA2
    """Prefill uses the decode version: ROCm provides FlashAttention 2 only."""
    from vllm_gr.config.validation import validate_prefill_flash_attn_version

    validate_prefill_flash_attn_version(requested)
    if requested in (None, "auto", decode_version):
        return decode_version
    raise ValueError(
        f"Cannot select prefill FlashAttention {requested}: ROCm provides FlashAttention 2 only"
    )


class RocmBeamAttentionImpl(CudaBeamAttentionImpl):
    @cached_property
    def _ops(self) -> ModuleType:
        return sys.modules[__name__]

    @property
    def _backend_cls(self) -> type[CudaBeamAttentionBackend]:
        return RocmBeamAttentionBackend

    def _validate_options(self, *, sliding_window, alibi_slopes, logits_soft_cap, sinks):
        if not is_available():
            raise RuntimeError(
                "ROCm Beam attention requires the upstream flash_attn package, which cannot "
                "be imported. Install it as described in the ROCm installation guide."
            )
        if logits_soft_cap:
            # The CK kernel accepts the argument and ignores it, so a capped layer
            # would silently compute different attention. No ROCm backend is known to apply it.
            raise NotImplementedError(
                "ROCm Beam attention does not support logits_soft_cap: ROCm FlashAttention "
                "does not apply it"
            )
        super()._validate_options(
            sliding_window=sliding_window,
            alibi_slopes=alibi_slopes,
            logits_soft_cap=logits_soft_cap,
            sinks=sinks,
        )

    def _initialize_backend(self, config: Any) -> None:
        # Short-suffix merge does not apply ALiBi/sinks/window; keep packed cascade
        # for those layers so ROCm startup does not fail when the flag defaults on.
        if (
            self.alibi_slopes is not None
            or self.sinks is not None
            or self.sliding_window not in (None, (-1, -1), [-1, -1])
        ):
            config = replace(config, enable_short_suffix_attention=False)
        super()._initialize_backend(config)


class RocmBeamAttentionBackend(CudaBeamAttentionBackend):
    """Beam attention backend whose KV blocks suit the ROCm CK paged kernel."""

    @staticmethod
    def get_impl_cls() -> type[RocmBeamAttentionImpl]:
        return RocmBeamAttentionImpl

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(ROCM_PAGED_KV_BLOCK_SIZE)]

    @classmethod
    def _varlen_available(cls) -> bool:
        return is_available()

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # The adapter ignores num_splits, so a single reduction order is not guaranteed.
        return False

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in (None, "auto", "float16", "bfloat16")

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_compute_capability(cls, capability: Any) -> bool:
        # Device capability numbers are NVIDIA's; the FlashAttention build decides on ROCm.
        return True
