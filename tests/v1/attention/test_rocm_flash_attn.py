# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host checks of the ROCm Beam attention policy and FlashAttention adapter."""

import sys
from types import ModuleType
from typing import Any

import pytest
import torch

from vllm_gr.platforms.rocm import attention as rocm_attention
from vllm_gr.platforms.rocm import flash_attn as rocm_flash_attn
from vllm_gr.v1.attention.backends import beam_attn_gpu
from vllm_gr.v1.attention.backends.beam_attention_state import (
    normalize_flash_attn_state,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def upstream(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Install a fake upstream ``flash_attn`` and record its calls."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def flash_attn_varlen_func(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        out = torch.zeros_like(args[0])
        lse = torch.zeros(args[0].shape[1], args[0].shape[0])
        return (out, lse, None) if kwargs["return_attn_probs"] else out

    module = ModuleType("flash_attn")
    module.flash_attn_varlen_func = flash_attn_varlen_func  # type: ignore[attr-defined]
    interface = ModuleType("flash_attn.flash_attn_interface")
    interface.USE_TRITON_ROCM = False  # type: ignore[attr-defined]
    module.flash_attn_interface = interface  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flash_attn", module)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", interface)
    return calls


def test_adapter_maps_seqused_k_and_drops_cuda_only_options(upstream: list[Any]) -> None:
    q = torch.zeros(3, 4, 8)
    k = torch.zeros(2, 128, 2, 8)
    out, lse = rocm_flash_attn.flash_attn_varlen_func(
        q=q,
        k=k,
        v=k,
        cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
        seqused_k=torch.tensor([5, 130], dtype=torch.int32),
        max_seqlen_q=2,
        max_seqlen_k=130,
        softmax_scale=0.5,
        causal=False,
        window_size=None,
        softcap=None,
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        return_softmax_lse=True,
        fa_version=2,
        num_splits=0,
        scheduler_metadata=None,
    )

    assert out.shape == q.shape and lse.shape == (4, 3)
    (args, kwargs) = upstream[0]
    assert args[4].tolist() == [0, 5, 135]
    assert args[5:] == (2, 130)
    assert kwargs["window_size"] == (-1, -1) and kwargs["softcap"] == 0.0
    assert kwargs["return_attn_probs"] is True
    assert not {"fa_version", "num_splits", "scheduler_metadata", "seqused_k"} & kwargs.keys()


def test_gather_paged_kv_packs_rows_in_request_order() -> None:
    blocks, block_size = 5, 4
    key = torch.arange(blocks * block_size, dtype=torch.float32).view(blocks, block_size, 1, 1)
    table = torch.tensor([[3, 1], [0, 4]], dtype=torch.int32)
    lengths = torch.tensor([6, 2], dtype=torch.int32)

    packed_k, packed_v, cu = rocm_flash_attn.gather_paged_kv(key, -key, table, lengths, 8)

    expected = [12, 13, 14, 15, 4, 5, 0, 1]
    assert cu.tolist() == [0, 6, 8]
    assert packed_k[:8].flatten().tolist() == expected
    assert packed_v[:8].flatten().tolist() == [-x for x in expected]


@pytest.mark.parametrize("layout", ["contiguous", "LBHNC", "BLNHC"])  # type: ignore[misc]
def test_gather_paged_kv_reads_strided_cache_views_without_copying_the_cache(
    layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks, tokens, heads, dim = 6, 4, 2, 3
    reference = torch.arange(blocks * tokens * heads * dim, dtype=torch.float32).reshape(
        blocks, tokens, heads, dim
    )
    if layout == "contiguous":
        cache = reference.clone()
    elif layout == "LBHNC":  # [blocks, heads, tokens, dim] storage viewed as [blocks, tokens, ...]
        cache = reference.transpose(1, 2).contiguous().transpose(1, 2)
    else:  # [tokens, blocks, heads, dim] storage
        cache = reference.transpose(0, 1).contiguous().transpose(0, 1)
    assert layout == "contiguous" or not cache.is_contiguous()
    table = torch.tensor([[3, 1], [5, 0]], dtype=torch.int32)
    lengths = torch.tensor([6, 3], dtype=torch.int32)

    def forbid(name: str) -> None:
        original = getattr(torch.Tensor, name)

        def guarded(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if self.shape == cache.shape and self.data_ptr() == cache.data_ptr():
                raise AssertionError(f"Tensor.{name} materialized the whole cache")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, guarded)

    for name in ("reshape", "contiguous", "clone", "flatten"):
        forbid(name)

    packed_k, packed_v, cu = rocm_flash_attn.gather_paged_kv(cache, -cache, table, lengths, 8)

    rows = [reference[3], reference[1], reference[5], reference[0]]
    expected = torch.cat([torch.cat([rows[0], rows[1]])[:6], torch.cat([rows[2], rows[3]])[:3]])
    assert cu.tolist() == [0, 6, 9]
    assert torch.equal(packed_k[:9], expected)
    assert torch.equal(packed_v[:9], -expected)


def test_adapter_rejects_logits_soft_cap(upstream: list[Any]) -> None:
    kwargs: dict[str, Any] = {
        "q": torch.zeros(1, 2, 8),
        "k": torch.zeros(1, 2, 8),
        "v": torch.zeros(1, 2, 8),
        "cu_seqlens_q": torch.tensor([0, 1], dtype=torch.int32),
        "cu_seqlens_k": torch.tensor([0, 1], dtype=torch.int32),
        "max_seqlen_q": 1,
        "max_seqlen_k": 1,
    }
    with pytest.raises(NotImplementedError, match="soft-capping"):
        rocm_flash_attn.flash_attn_varlen_func(softcap=10.0, **kwargs)
    assert upstream == []
    rocm_flash_attn.flash_attn_varlen_func(softcap=0.0, **kwargs)  # off is accepted
    assert len(upstream) == 1


def test_rocm_layer_rejects_logits_soft_cap_before_allocating_state(
    upstream: list[Any], fresh_availability: None
) -> None:
    impl = object.__new__(rocm_attention.RocmBeamAttentionImpl)
    options: dict[str, Any] = {"sliding_window": None, "alibi_slopes": None, "sinks": None}
    with pytest.raises(NotImplementedError, match="logits_soft_cap"):
        impl._validate_options(logits_soft_cap=10.0, **options)
    impl._validate_options(logits_soft_cap=0.0, **options)
    impl._validate_options(logits_soft_cap=None, **options)


def test_triton_backend_gathers_paged_kv(
    upstream: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.modules["flash_attn.flash_attn_interface"].USE_TRITON_ROCM = True  # type: ignore[attr-defined]
    # Force gather fallback (AITER paged KV is covered separately).
    monkeypatch.setenv("VLLM_GR_ROCM_AITER_PAGED_KV", "0")
    q = torch.zeros(2, 2, 8)
    cache = torch.zeros(3, 16, 2, 8)

    rocm_flash_attn.flash_attn_varlen_func(
        q=q,
        k=cache,
        v=cache,
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        seqused_k=torch.tensor([20, 3], dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=32,
        block_table=torch.tensor([[0, 1], [2, 0]], dtype=torch.int32),
    )

    (args, kwargs) = upstream[0]
    assert kwargs["block_table"] is None
    assert args[1].shape == (2 * 32, 2, 8)
    assert args[4].tolist() == [0, 20, 23]


def test_triton_uniform_paged_prefers_aiter_kvcache(
    upstream: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.modules["flash_attn.flash_attn_interface"].USE_TRITON_ROCM = True  # type: ignore[attr-defined]
    monkeypatch.setenv("VLLM_GR_ROCM_AITER_PAGED_KV", "1")
    calls: list[dict[str, Any]] = []

    def fake_kvcache(q: Any, k_cache: Any, v_cache: Any, **kwargs: Any) -> Any:
        calls.append({"q": q, "k": k_cache, "v": v_cache, **kwargs})
        out = torch.zeros_like(q)
        lse = torch.zeros(q.shape[0], q.shape[2], q.shape[1])
        return (out, lse) if kwargs.get("return_softmax_lse") else out

    aiter_mha = ModuleType("aiter.ops.triton.mha")
    aiter_mha.flash_attn_with_kvcache = fake_kvcache  # type: ignore[attr-defined]
    aiter_ops = ModuleType("aiter.ops.triton")
    aiter_ops.mha = aiter_mha  # type: ignore[attr-defined]
    aiter_ops_root = ModuleType("aiter.ops")
    aiter_root = ModuleType("aiter")
    monkeypatch.setitem(sys.modules, "aiter", aiter_root)
    monkeypatch.setitem(sys.modules, "aiter.ops", aiter_ops_root)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton", aiter_ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.mha", aiter_mha)

    # Uniform multi-token queries (matches OneRec short-suffix / extend shapes).
    q = torch.zeros(6, 2, 8)
    cache = torch.zeros(3, 16, 2, 8)
    out, lse = rocm_flash_attn.flash_attn_varlen_func(
        q=q,
        k=cache,
        v=cache,
        cu_seqlens_q=torch.tensor([0, 6], dtype=torch.int32),
        seqused_k=torch.tensor([20], dtype=torch.int32),
        max_seqlen_q=6,
        max_seqlen_k=32,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        return_softmax_lse=True,
    )

    assert upstream == []
    assert len(calls) == 1
    assert calls[0]["q"].shape == (1, 6, 2, 8)
    assert calls[0]["block_table"] is not None
    assert out.shape == q.shape and lse.shape == (2, 6)


def test_adapter_rejects_sinks_and_unaligned_paged_blocks(upstream: list[Any]) -> None:
    q = torch.zeros(1, 2, 8)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    common: dict[str, Any] = {"q": q, "cu_seqlens_q": cu, "max_seqlen_q": 1, "max_seqlen_k": 1}
    with pytest.raises(NotImplementedError, match="sinks"):
        rocm_flash_attn.flash_attn_varlen_func(
            k=q, v=q, cu_seqlens_k=cu, s_aux=torch.zeros(2), **common
        )
    paged = torch.zeros(1, 16, 2, 8)
    with pytest.raises(ValueError, match="divisible by 128"):
        rocm_flash_attn.flash_attn_varlen_func(
            k=paged,
            v=paged,
            seqused_k=torch.tensor([1], dtype=torch.int32),
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            **common,
        )
    assert upstream == []


def test_rocm_single_query_gqa_lse_is_already_canonical() -> None:
    out = torch.zeros(3, 4, 8)
    lse = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ops = rocm_attention.ROCM_FLASH_ATTN

    state = normalize_flash_attn_state(
        out,
        lse,
        fa_version=2,
        num_kv_heads=2,
        max_query_len=1,
        swaps_single_query_gqa_lse=ops.swaps_single_query_gqa_lse,
    )

    assert torch.equal(state.lse, lse)
    # The default is vLLM's CUDA FA2, whose single-query GQA LSE is reordered.
    cuda = normalize_flash_attn_state(out, lse, fa_version=2, num_kv_heads=2, max_query_len=1)
    assert not torch.equal(cuda.lse, lse)


def test_rocm_execution_supplies_its_flash_attention_to_the_shared_primitives() -> None:
    assert rocm_attention.prefill_attention.func is beam_attn_gpu.prefill_attention
    assert rocm_attention.cascade_attention.func is beam_attn_gpu.cascade_attention
    for primitive in (rocm_attention.prefill_attention, rocm_attention.cascade_attention):
        assert primitive.keywords == {"ops": rocm_attention.ROCM_FLASH_ATTN}
    assert rocm_attention.ROCM_FLASH_ATTN.varlen is rocm_flash_attn.flash_attn_varlen_func
    # The CUDA primitives default to vLLM's FlashAttention.
    assert beam_attn_gpu.VLLM_FLASH_ATTN.swaps_single_query_gqa_lse


def test_rocm_attention_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rocm_attention, "is_available", lambda: True)

    assert rocm_attention.get_flash_attn_version() == 2
    assert not rocm_attention.supports_sinks()
    resolve: dict[str, Any] = {
        "decode_version": 2,
        "head_size": 128,
        "kv_cache_dtype": "auto",
        "requires_alibi": False,
        "has_sinks": False,
        "batch_invariant": False,
    }
    assert rocm_attention.resolve_prefill_flash_attn_version(None, **resolve) == 2
    assert rocm_attention.resolve_prefill_flash_attn_version("auto", **resolve) == 2
    assert rocm_attention.resolve_prefill_flash_attn_version(2, **resolve) == 2
    with pytest.raises(ValueError, match="ROCm provides FlashAttention 2 only"):
        rocm_attention.resolve_prefill_flash_attn_version(3, **resolve)


def test_rocm_backend_requires_128_token_kv_blocks() -> None:
    backend = rocm_attention.RocmBeamAttentionBackend
    assert backend.get_impl_cls() is rocm_attention.RocmBeamAttentionImpl
    assert not backend.supports_sink()
    assert not backend.supports_batch_invariance()
    sizes = backend.get_supported_kernel_block_sizes()
    # vLLM passes the KV cache spec; the answer must not depend on it.
    assert backend.get_supported_kernel_block_sizes(object()) == sizes

    assert [size.base for size in sizes] == [rocm_flash_attn.ROCM_PAGED_KV_BLOCK_SIZE]
    assert not backend.supports_block_size(16)
    assert backend.supports_block_size(256)


@pytest.fixture  # type: ignore[misc]
def fresh_availability() -> Any:
    """``is_available`` is cached; start and finish each test with a cold cache."""
    rocm_flash_attn.is_available.cache_clear()
    yield
    rocm_flash_attn.is_available.cache_clear()


def test_rocm_availability_follows_the_import_the_adapter_uses(
    monkeypatch: pytest.MonkeyPatch, fresh_availability: None, upstream: list[Any]
) -> None:
    from vllm.platforms.interface import DeviceCapability

    assert rocm_flash_attn.is_available()
    assert rocm_attention.get_flash_attn_version() == 2

    # vLLM's own check can be satisfied through AITER while upstream flash_attn is absent.
    monkeypatch.setattr(beam_attn_gpu, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    rocm_flash_attn.is_available.cache_clear()
    backend = rocm_attention.RocmBeamAttentionBackend
    assert not rocm_attention.is_available()
    assert rocm_attention.get_flash_attn_version() is None
    assert (
        backend.supports_combination(
            128, torch.bfloat16, "auto", 128, False, False, False, DeviceCapability(9, 4)
        )
        == "No FlashAttention varlen support."
    )
    impl = object.__new__(rocm_attention.RocmBeamAttentionImpl)
    with pytest.raises(RuntimeError, match="requires the upstream flash_attn package"):
        impl._validate_options(
            sliding_window=None, alibi_slopes=None, logits_soft_cap=0.0, sinks=None
        )


def test_rocm_layer_checks_the_kv_dtype_against_the_rocm_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.attention.backends.cuda.beam_attn import (
        CudaBeamAttentionBackend,
        CudaBeamAttentionImpl,
    )

    rocm_backend = rocm_attention.RocmBeamAttentionBackend
    rocm_impl = object.__new__(rocm_attention.RocmBeamAttentionImpl)
    cuda_impl = object.__new__(CudaBeamAttentionImpl)
    assert rocm_impl._backend_cls is rocm_backend
    assert cuda_impl._backend_cls is CudaBeamAttentionBackend

    rocm_impl.kv_cache_dtype = "bfloat16"
    rocm_impl._validate_kv_cache_dtype()
    # The Impl enforces whatever its own backend says, not the CUDA backend's policy.
    monkeypatch.setattr(rocm_backend, "supports_kv_cache_dtype", classmethod(lambda c, d: False))
    with pytest.raises(NotImplementedError, match="RocmBeamAttentionBackend"):
        rocm_impl._validate_kv_cache_dtype()
    cuda_impl.kv_cache_dtype = "bfloat16"
    cuda_impl._validate_kv_cache_dtype()
