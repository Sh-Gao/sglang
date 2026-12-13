"""Unit & GPU integration tests for SGLang TransferBackend.SHM."""

from __future__ import annotations

import errno
import mmap
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.arg_groups.choices import DISAGG_TRANSFER_BACKEND_CHOICES
from sglang.srt.disaggregation.common.header import TransportId
from sglang.srt.disaggregation.shm import shm_channel as shm_channel_mod
from sglang.srt.disaggregation.shm.conn import (
    _deserialize_aux_buffers,
    _serialize_aux_buffers,
    _ShmDecodeRegInfo,
    _ShmRecvChunkTask,
    _ShmTransferInfo,
    _ShmTransferKVChunk,
)
from sglang.srt.disaggregation.shm.kv_pack_ptr_kernel import (
    kv_pack_ptr_head_outer,
    kv_unpack_ptr_head_outer,
)
from sglang.srt.disaggregation.shm.shm_channel import (
    ShmPinnedRegion,
    ShmSlotRingPool,
    detect_gpu_numa_node,
)
from sglang.srt.disaggregation.utils import KVClassType, TransferBackend, get_kv_class
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def test_transfer_backend_shm_registration():
    assert "shm" in DISAGG_TRANSFER_BACKEND_CHOICES
    assert TransferBackend("shm") == TransferBackend.SHM
    assert TransportId["SHM"] == TransportId.SHM
    for ct in (
        KVClassType.KVARGS,
        KVClassType.MANAGER,
        KVClassType.SENDER,
        KVClassType.RECEIVER,
        KVClassType.BOOTSTRAP_SERVER,
    ):
        cls = get_kv_class(TransferBackend.SHM, ct)
        assert cls is not None, f"Missing class for {ct}"


def test_aux_data_pack_unpack_and_structs():
    src_a = np.arange(16, dtype=np.int32).reshape(4, 4)
    src_b = np.linspace(0.0, 1.0, 8, dtype=np.float32).reshape(4, 2)
    dst_a = np.zeros_like(src_a)
    dst_b = np.zeros_like(src_b)

    src_kv_args = SimpleNamespace(
        aux_data_ptrs=[src_a.ctypes.data, src_b.ctypes.data],
        aux_item_lens=[src_a.strides[0], src_b.strides[0]],
    )
    dst_kv_args = SimpleNamespace(
        aux_data_ptrs=[dst_a.ctypes.data, dst_b.ctypes.data],
        aux_item_lens=[dst_a.strides[0], dst_b.strides[0]],
    )
    blob = _serialize_aux_buffers(src_kv_args, aux_index=2)
    _deserialize_aux_buffers(dst_kv_args, aux_index=1, blob=blob)
    np.testing.assert_array_equal(dst_a[1], src_a[2])
    np.testing.assert_array_equal(dst_b[1], src_b[2])

    chunk = _ShmTransferKVChunk(
        room=7,
        prefill_kv_indices=np.array([0, 1], dtype=np.int32),
        index_slice=slice(0, 2),
        is_last=True,
        prefill_aux_index=2,
        ready_event=None,
    )
    reg = _ShmDecodeRegInfo("s0", "127.0.0.1", 9000, 0, 1, 8)
    info = _ShmTransferInfo(
        7, "s0", "127.0.0.1", 9000, np.array([3, 4], dtype=np.int32), 1, 1, False
    )
    task = _ShmRecvChunkTask(
        7, 0, 1, 8, "127.0.0.1", 9001, "/shm_test", 0, 0, 2, 0, 2, 128, True, blob
    )
    assert chunk.room == info.room == task.room == 7
    assert reg.dst_kv_head_num == 8


@pytest.mark.parametrize(
    "page_size,num_pages", [(1, 1), (1, 13), (1, 64), (1, 257), (16, 17)]
)
def test_kv_pack_ptr_bitwise_random_pages(page_size: int, num_pages: int):
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    num_layers = 36
    local_heads = 4
    head_dim = 128
    total_pages = num_pages * 3 + 31

    k_bufs = [
        torch.randn(
            (total_pages, page_size, local_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(num_layers)
    ]
    v_bufs = [
        torch.randn(
            (total_pages, page_size, local_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(num_layers)
    ]
    dst_k = [torch.zeros_like(b) for b in k_bufs]
    dst_v = [torch.zeros_like(b) for b in v_bufs]

    src_ptrs = torch.tensor(
        [b.data_ptr() for b in k_bufs] + [b.data_ptr() for b in v_bufs],
        dtype=torch.int64,
        device=device,
    )
    dst_ptrs = torch.tensor(
        [b.data_ptr() for b in dst_k] + [b.data_ptr() for b in dst_v],
        dtype=torch.int64,
        device=device,
    )

    rng = np.random.default_rng(1234 + page_size + num_pages)
    src_pages = torch.tensor(
        rng.choice(total_pages, size=num_pages, replace=False),
        dtype=torch.int32,
        device=device,
    )
    dst_pages = torch.tensor(
        rng.choice(total_pages, size=num_pages, replace=False),
        dtype=torch.int32,
        device=device,
    )

    head_bytes = head_dim * 2
    kv_item_bytes = page_size * local_heads * head_bytes
    num_tokens = num_pages * page_size
    canon = torch.empty(
        (local_heads, num_layers, 2, num_tokens, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    kv_pack_ptr_head_outer(
        src_ptrs,
        src_pages,
        canon,
        num_layers=num_layers,
        kv_count=2,
        page_size=page_size,
        local_heads=local_heads,
        head_offset=0,
        slice_heads=local_heads,
        kv_item_bytes=kv_item_bytes,
        head_bytes=head_bytes,
    )
    kv_unpack_ptr_head_outer(
        dst_ptrs,
        dst_pages,
        canon,
        num_layers=num_layers,
        kv_count=2,
        page_size=page_size,
        local_heads=local_heads,
        head_offset=0,
        slice_heads=local_heads,
        kv_item_bytes=kv_item_bytes,
        head_bytes=head_bytes,
    )
    torch.cuda.synchronize()

    for l in range(num_layers):
        assert torch.equal(
            k_bufs[l][src_pages.long()].view(torch.uint16),
            dst_k[l][dst_pages.long()].view(torch.uint16),
        )
        assert torch.equal(
            v_bufs[l][src_pages.long()].view(torch.uint16),
            dst_v[l][dst_pages.long()].view(torch.uint16),
        )


def test_heterogeneous_tp2_to_tp1_and_tp1_to_tp2_with_sentinel():
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    num_layers = 12
    global_heads = 8
    tp2_heads = 4
    head_dim = 128
    head_bytes = head_dim * 2
    num_pages = 96
    total_pages = 256
    sentinel_u16 = 0xDEAD

    p_k = [
        [
            torch.randn(
                (total_pages, 1, tp2_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(num_layers)
        ]
        for _ in range(2)
    ]
    p_v = [
        [
            torch.randn(
                (total_pages, 1, tp2_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(num_layers)
        ]
        for _ in range(2)
    ]
    d_k = [
        torch.full(
            (total_pages, 1, global_heads, head_dim),
            sentinel_u16,
            dtype=torch.uint16,
            device=device,
        ).view(torch.bfloat16)
        for _ in range(num_layers)
    ]
    d_v = [
        torch.full(
            (total_pages, 1, global_heads, head_dim),
            sentinel_u16,
            dtype=torch.uint16,
            device=device,
        ).view(torch.bfloat16)
        for _ in range(num_layers)
    ]

    pages = torch.randperm(total_pages, dtype=torch.int32, device=device)[:num_pages]
    d_ptrs = torch.tensor(
        [b.data_ptr() for b in d_k] + [b.data_ptr() for b in d_v],
        dtype=torch.int64,
        device=device,
    )

    for r in range(2):
        p_ptrs = torch.tensor(
            [b.data_ptr() for b in p_k[r]] + [b.data_ptr() for b in p_v[r]],
            dtype=torch.int64,
            device=device,
        )
        canon_r = torch.empty(
            (tp2_heads, num_layers, 2, num_pages, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        kv_pack_ptr_head_outer(
            p_ptrs,
            pages,
            canon_r,
            num_layers=num_layers,
            kv_count=2,
            page_size=1,
            local_heads=tp2_heads,
            head_offset=0,
            slice_heads=tp2_heads,
            kv_item_bytes=tp2_heads * head_bytes,
            head_bytes=head_bytes,
        )
        kv_unpack_ptr_head_outer(
            d_ptrs,
            pages,
            canon_r,
            num_layers=num_layers,
            kv_count=2,
            page_size=1,
            local_heads=global_heads,
            head_offset=r * tp2_heads,
            slice_heads=tp2_heads,
            kv_item_bytes=global_heads * head_bytes,
            head_bytes=head_bytes,
        )
        if r == 0:
            torch.cuda.synchronize()
            for l in range(num_layers):
                assert torch.all(
                    d_k[l][pages.long(), :, 4:, :].view(torch.uint16) == sentinel_u16
                )

    torch.cuda.synchronize()
    for l in range(num_layers):
        for r in range(2):
            assert torch.equal(
                p_k[r][l][pages.long()].view(torch.uint16),
                d_k[l][pages.long(), :, r * 4 : (r + 1) * 4, :].view(torch.uint16),
            )
            assert torch.equal(
                p_v[r][l][pages.long()].view(torch.uint16),
                d_v[l][pages.long(), :, r * 4 : (r + 1) * 4, :].view(torch.uint16),
            )

    canon_full = torch.empty(
        (global_heads, num_layers, 2, num_pages, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_pack_ptr_head_outer(
        d_ptrs,
        pages,
        canon_full,
        num_layers=num_layers,
        kv_count=2,
        page_size=1,
        local_heads=global_heads,
        head_offset=0,
        slice_heads=global_heads,
        kv_item_bytes=global_heads * head_bytes,
        head_bytes=head_bytes,
    )
    for r in range(2):
        out_k = [torch.zeros_like(b) for b in p_k[r]]
        out_v = [torch.zeros_like(b) for b in p_v[r]]
        o_ptrs = torch.tensor(
            [b.data_ptr() for b in out_k] + [b.data_ptr() for b in out_v],
            dtype=torch.int64,
            device=device,
        )
        slice_view = canon_full[r * 4 : (r + 1) * 4].contiguous()
        kv_unpack_ptr_head_outer(
            o_ptrs,
            pages,
            slice_view,
            num_layers=num_layers,
            kv_count=2,
            page_size=1,
            local_heads=tp2_heads,
            head_offset=0,
            slice_heads=tp2_heads,
            kv_item_bytes=tp2_heads * head_bytes,
            head_bytes=head_bytes,
        )
        torch.cuda.synchronize()
        for l in range(num_layers):
            assert torch.equal(
                p_k[r][l][pages.long()].view(torch.uint16),
                out_k[l][pages.long()].view(torch.uint16),
            )


def test_kv_pack_ptr_fp8_and_mla():
    device = torch.device("cuda:0")
    num_layers = 8
    num_pages = 32
    head_bytes = 576
    src = [
        torch.randint(0, 255, (64, 1, 1, head_bytes), dtype=torch.uint8, device=device)
        for _ in range(num_layers)
    ]
    dst = [torch.zeros_like(b) for b in src]
    s_ptrs = torch.tensor([b.data_ptr() for b in src], dtype=torch.int64, device=device)
    d_ptrs = torch.tensor([b.data_ptr() for b in dst], dtype=torch.int64, device=device)
    pages = torch.randperm(64, dtype=torch.int32, device=device)[:num_pages]
    canon = torch.empty(
        (1, num_layers, 1, num_pages, head_bytes), dtype=torch.uint8, device=device
    )

    kv_pack_ptr_head_outer(
        s_ptrs,
        pages,
        canon,
        num_layers=num_layers,
        kv_count=1,
        page_size=1,
        local_heads=1,
        head_offset=0,
        slice_heads=1,
        kv_item_bytes=head_bytes,
        head_bytes=head_bytes,
    )
    kv_unpack_ptr_head_outer(
        d_ptrs,
        pages,
        canon,
        num_layers=num_layers,
        kv_count=1,
        page_size=1,
        local_heads=1,
        head_offset=0,
        slice_heads=1,
        kv_item_bytes=head_bytes,
        head_bytes=head_bytes,
    )
    torch.cuda.synchronize()
    for l in range(num_layers):
        assert torch.equal(src[l][pages.long()], dst[l][pages.long()])


def _child_h2d_verify(
    shm_name: str, slot_offset: int, nbytes: int, expected_sum: int, q
) -> None:
    try:
        torch.cuda.set_device(0)
        stream = torch.cuda.Stream(device=0)
        reg = ShmPinnedRegion(shm_name, size_bytes=0, create=False, register_cuda=True)
        buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
        with torch.cuda.stream(stream):
            reg.copy_h2d_async(slot_offset, buf, nbytes, stream)
        stream.synchronize()
        actual = int(buf.sum(dtype=torch.int64).item())
        reg.close()
        q.put((True, actual == expected_sum, actual))
    except Exception as e:
        q.put((False, False, repr(e)))


def test_shm_slot_ring_pool_cross_process_dma_and_cleanup():
    numa = detect_gpu_numa_node(0)
    shm_name = f"/sglang_pd_shm_{os.getpid()}_r0_p0"
    pool = ShmSlotRingPool(
        shm_name,
        total_bytes=64 * (1024**2),
        num_slots=4,
        numa_node=numa,
        touch_threads=4,
    )
    try:
        sid = pool.acquire_slot(ref_count=2)
        assert pool.free_count == 3
        nbytes = 9 * (1024**2)
        src = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="cuda:0")
        expected_sum = int(src.sum(dtype=torch.int64).item())
        stream = torch.cuda.Stream(device=0)
        with torch.cuda.stream(stream):
            pool.region.copy_d2h_async(pool.slot_offset(sid), src, nbytes, stream)
        stream.synchronize()

        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(
            target=_child_h2d_verify,
            args=(shm_name, pool.slot_offset(sid), nbytes, expected_sum, q),
        )
        p.start()
        ok, match, info = q.get(timeout=60)
        p.join(timeout=30)
        assert ok and match, f"Cross-process H2D failed: {info}"

        assert pool.release_slot(sid) is False
        assert pool.free_count == 3
        assert pool.release_slot(sid) is True
        assert pool.free_count == 4
    finally:
        pool.close()
    assert not (Path("/dev/shm") / shm_name.lstrip("/")).exists(), (
        "SHM file leaked after close()"
    )


def test_kv_pack_ptr_bandwidth_smoke():
    device = torch.device("cuda:0")
    num_layers, local_heads, head_dim = 36, 4, 128
    head_bytes = head_dim * 2
    num_pages = 2048
    k_bufs = [
        torch.empty(
            (4096, 1, local_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        for _ in range(num_layers)
    ]
    v_bufs = [
        torch.empty(
            (4096, 1, local_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        for _ in range(num_layers)
    ]
    ptrs = torch.tensor(
        [b.data_ptr() for b in k_bufs] + [b.data_ptr() for b in v_bufs],
        dtype=torch.int64,
        device=device,
    )
    pages = torch.randperm(4096, dtype=torch.int32, device=device)[:num_pages]
    canon = torch.empty(
        (local_heads, num_layers, 2, num_pages, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )

    for _ in range(5):
        kv_pack_ptr_head_outer(
            ptrs,
            pages,
            canon,
            num_layers=num_layers,
            kv_count=2,
            page_size=1,
            local_heads=local_heads,
            head_offset=0,
            slice_heads=local_heads,
            kv_item_bytes=local_heads * head_bytes,
            head_bytes=head_bytes,
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        kv_pack_ptr_head_outer(
            ptrs,
            pages,
            canon,
            num_layers=num_layers,
            kv_count=2,
            page_size=1,
            local_heads=local_heads,
            head_offset=0,
            slice_heads=local_heads,
            kv_item_bytes=local_heads * head_bytes,
            head_bytes=head_bytes,
        )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    gbps = (2 * canon.nbytes / 1e9) / (ms / 1e3)
    print(
        f"\n[Pointer-Array uint4 Kernel] 100% fragmented 2048 tok (144 MiB): {ms:.3f} ms -> {gbps:.1f} GB/s"
    )
    assert gbps > 200.0, f"Unexpectedly low HBM bandwidth: {gbps:.1f} GB/s"


def test_shm_pinned_region_unwinds_on_pin_failure(monkeypatch):
    fake_cudart = SimpleNamespace(
        cudaHostRegister=lambda *args: 2,
        cudaHostUnregister=lambda *args: 0,
    )
    opened_fds: list[int] = []
    opened_mmaps: list[mmap.mmap] = []
    real_open = os.open
    real_mmap = mmap.mmap

    def _spy_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def _spy_mmap(*args, **kwargs):
        mm = real_mmap(*args, **kwargs)
        opened_mmaps.append(mm)
        return mm

    monkeypatch.setattr(shm_channel_mod, "_load_cudart", lambda: fake_cudart)
    monkeypatch.setattr(shm_channel_mod.os, "open", _spy_open)
    monkeypatch.setattr(shm_channel_mod.mmap, "mmap", _spy_mmap)

    # 1. Creator path: mapping, fd, and created /dev/shm segment must all unwind.
    shm_name = f"/sglang_pd_shm_pin_fail_{os.getpid()}"
    shm_path = Path("/dev/shm") / shm_name.lstrip("/")
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        ShmPinnedRegion(shm_name, 1024 * 1024, create=True, register_cuda=True)

    assert len(opened_fds) == 1
    assert len(opened_mmaps) == 1
    assert opened_mmaps[0].closed
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds[0])
    assert exc_info.value.errno == errno.EBADF
    assert not shm_path.exists()

    # 2. Consumer path: mapping and fd must unwind without unlinking creator's segment.
    opened_fds.clear()
    opened_mmaps.clear()
    creator = ShmPinnedRegion(
        f"/sglang_pd_shm_pin_fail_consumer_{os.getpid()}",
        1024 * 1024,
        create=True,
        register_cuda=False,
    )
    try:
        opened_fds.clear()
        opened_mmaps.clear()
        with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
            ShmPinnedRegion(
                creator.shm_name, 1024 * 1024, create=False, register_cuda=True
            )

        assert len(opened_fds) == 1
        assert len(opened_mmaps) == 1
        assert opened_mmaps[0].closed
        with pytest.raises(OSError) as exc_info:
            os.fstat(opened_fds[0])
        assert exc_info.value.errno == errno.EBADF
        assert creator.shm_path.exists()
    finally:
        creator.close()
    assert not creator.shm_path.exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
