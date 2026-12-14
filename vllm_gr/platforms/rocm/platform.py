# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ROCm platform extensions for GR.

ROCm tensors report ``device.type == "cuda"`` and vLLM's ROCm platform exposes
HIP through the ``torch.cuda`` API, so the CUDA Worker, ModelRunner V2, Beam
primitives and constraint kernels are shared. This class inherits the native
``RocmPlatform`` for hardware methods and takes the shared GR defaults from
``cuda_family``, which imports no vendor platform: a ROCm GR platform must load
on a build without vLLM's CUDA extension. What differs lives in this package:
discovery, the accepted vLLM versions, and the attention backend
(``attention.py``) built on the ROCm FlashAttention adapter (``flash_attn.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms.rocm import RocmPlatform

from .. import cuda_family
from ..compat import SUPPORTED_ROCM_VLLM_VERSION_RANGE, check_vllm_runtime_range
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class RocmGRPlatform(GRPlatform, RocmPlatform):
    native_platform_type = RocmPlatform
    backend_id = "rocm"
    beam_attention_backend_cls = "vllm_gr.platforms.rocm.attention.RocmBeamAttentionBackend"
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    # Portable Triton short-suffix merge (not NVIDIA Gluon) is enabled on ROCm.
    supports_short_suffix_attention = True

    def get_gr_worker_cls(self) -> str:
        # ROCm uses the CUDA-placement Worker and graphs.
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        from vllm_gr.config.models import deployment_for

        if deployment_for(config).prefix_policy == "auto":
            # Calibrated prefix segmentation selects a FlashAttention version and its
            # split count from vLLM's CUDA FlashAttention interface, which a ROCm build
            # does not ship, and the ROCm adapter ignores the split count.
            raise ValueError(
                "gr.prefix_policy='auto' is not supported on ROCm: calibrated prefix "
                "segmentation needs vLLM's CUDA FlashAttention interface. "
                "Set gr.prefix_policy to 'off'."
            )
        cuda_family.check_and_update_gr_config(config, "ROCm")

    def check_environment(self) -> dict[str, str]:
        report = check_vllm_runtime_range(SUPPORTED_ROCM_VLLM_VERSION_RANGE)
        report["platform"] = "rocm"
        return report
