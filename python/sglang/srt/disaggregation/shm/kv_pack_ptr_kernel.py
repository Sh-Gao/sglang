from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT_LOCK = threading.Lock()
_EXT_MOD = None
_EXT_FAILED = False


def _ensure_cuda_in_path() -> None:
    """Ensure nvcc is discoverable when CUDA_HOME or /usr/local/cuda is present."""
    for candidate in (
        os.environ.get("CUDA_HOME"),
        "/usr/local/cuda-12.8",
        "/usr/local/cuda",
    ):
        if candidate and Path(candidate, "bin", "nvcc").exists():
            bin_dir = str(Path(candidate, "bin"))
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
            os.environ.setdefault("CUDA_HOME", candidate)
            return


def get_kv_pack_ptr_ext():
    """Lazily JIT-compile and cache the pointer-array uint4 Head-Outer CUDA extension."""
    global _EXT_MOD, _EXT_FAILED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_FAILED:
        return None

    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        if _EXT_FAILED:
            return None
        try:
            _ensure_cuda_in_path()
            from torch.utils.cpp_extension import load

            src_path = Path(__file__).parent / "csrc" / "kv_pack_ptr.cu"
            build_dir = Path(
                os.environ.get(
                    "SGLANG_SHM_KERNEL_BUILD_DIR",
                    str(Path.home() / ".cache" / "sglang_shm_pd_ext"),
                )
            )
            build_dir.mkdir(parents=True, exist_ok=True)
            _EXT_MOD = load(
                name="sglang_shm_kv_pack_ptr",
                sources=[str(src_path)],
                build_directory=str(build_dir),
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False,
            )
            logger.info("Loaded JIT CUDA extension sglang_shm_kv_pack_ptr")
            return _EXT_MOD
        except Exception as e:
            _EXT_FAILED = True
            logger.warning(
                f"Failed to compile sglang_shm_kv_pack_ptr CUDA extension ({e}); "
                "falling back to cudaMemcpyAsync loop."
            )
            return None


def kv_pack_ptr_head_outer(
    kv_ptrs_dev: torch.Tensor,
    page_indices_dev: torch.Tensor,
    canon_buf: torch.Tensor,
    *,
    num_layers: int,
    kv_count: int,
    page_size: int,
    local_heads: int,
    head_offset: int,
    slice_heads: int,
    kv_item_bytes: int,
    head_bytes: int,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Gather paged per-layer SGLang KV into contiguous Head-Outer buffer.

    canon_buf logical shape: [slice_heads, num_layers, kv_count, num_pages * page_size, head_bytes]
    """
    ext = get_kv_pack_ptr_ext()
    if ext is None:
        raise RuntimeError(
            "sglang_shm_kv_pack_ptr CUDA extension is required for pointer-array gather"
        )
    s_ptr = (
        int(stream.cuda_stream)
        if stream is not None
        else int(torch.cuda.current_stream().cuda_stream)
    )
    ext.kv_pack_ptr_head_outer(
        kv_ptrs_dev,
        page_indices_dev,
        canon_buf,
        int(num_layers),
        int(kv_count),
        int(page_size),
        int(local_heads),
        int(head_offset),
        int(slice_heads),
        int(kv_item_bytes),
        int(head_bytes),
        s_ptr,
    )


def kv_unpack_ptr_head_outer(
    kv_ptrs_dev: torch.Tensor,
    page_indices_dev: torch.Tensor,
    canon_buf: torch.Tensor,
    *,
    num_layers: int,
    kv_count: int,
    page_size: int,
    local_heads: int,
    head_offset: int,
    slice_heads: int,
    kv_item_bytes: int,
    head_bytes: int,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Scatter contiguous Head-Outer buffer into paged per-layer SGLang KV."""
    ext = get_kv_pack_ptr_ext()
    if ext is None:
        raise RuntimeError(
            "sglang_shm_kv_pack_ptr CUDA extension is required for pointer-array scatter"
        )
    s_ptr = (
        int(stream.cuda_stream)
        if stream is not None
        else int(torch.cuda.current_stream().cuda_stream)
    )
    ext.kv_unpack_ptr_head_outer(
        kv_ptrs_dev,
        page_indices_dev,
        canon_buf,
        int(num_layers),
        int(kv_count),
        int(page_size),
        int(local_heads),
        int(head_offset),
        int(slice_heads),
        int(kv_item_bytes),
        int(head_bytes),
        s_ptr,
    )
