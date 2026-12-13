from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import logging
import mmap
import os
import threading
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

import torch

logger = logging.getLogger(__name__)

# CUDA runtime constants
_CUDA_HOST_REGISTER_PORTABLE = 0x01
_CUDA_HOST_REGISTER_MAPPED = 0x02
_CUDA_MEMCPY_HOST_TO_DEVICE = 1
_CUDA_MEMCPY_DEVICE_TO_HOST = 2

# Linux libnuma constants
_MPOL_BIND = 2
_MPOL_MF_STRICT = 1
_MPOL_MF_MOVE = 2

_CUDART_LOCK = threading.Lock()
_CUDART = None
_LIBC = None
_LIBNUMA = None


def _load_cudart() -> ctypes.CDLL:
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    with _CUDART_LOCK:
        if _CUDART is not None:
            return _CUDART
        for name in (
            "libcudart.so",
            "libcudart.so.12",
            "/usr/local/cuda-12.8/lib64/libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
        ):
            try:
                lib = ctypes.CDLL(name)
                lib.cudaHostRegister.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_uint,
                ]
                lib.cudaHostRegister.restype = ctypes.c_int
                lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
                lib.cudaHostUnregister.restype = ctypes.c_int
                lib.cudaMemcpyAsync.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.cudaMemcpyAsync.restype = ctypes.c_int
                _CUDART = lib
                return _CUDART
            except OSError:
                continue
        raise RuntimeError("Could not load libcudart.so for Pinned SHM Copy Engine DMA")


def _load_libnuma() -> Optional[ctypes.CDLL]:
    global _LIBNUMA
    if _LIBNUMA is not None:
        return _LIBNUMA
    for name in ("libnuma.so.1", "libnuma.so"):
        try:
            lib = ctypes.CDLL(name)
            lib.mbind.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_ulong),
                ctypes.c_ulong,
                ctypes.c_uint,
            ]
            lib.mbind.restype = ctypes.c_long
            _LIBNUMA = lib
            return _LIBNUMA
        except OSError:
            continue
    return None


def detect_gpu_numa_node(gpu_id: int) -> int:
    """Auto-detect the local NUMA node of the given visible CUDA device."""
    env_override = os.environ.get("SGLANG_DISAGGREGATION_SHM_NUMA_NODE")
    if env_override is not None:
        return int(env_override)
    try:
        props = torch.cuda.get_device_properties(gpu_id)
        pci_bus_id = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        numa_path = Path(f"/sys/bus/pci/devices/{pci_bus_id}/numa_node")
        if numa_path.exists():
            val = int(numa_path.read_text(encoding="utf-8").strip())
            if val >= 0:
                return val
    except Exception:
        pass
    return 0


def _mbind_numa(addr: int, size_bytes: int, numa_node: int) -> bool:
    lib = _load_libnuma()
    if lib is None or numa_node < 0:
        return False
    nodemask = ctypes.c_ulong(1 << numa_node)
    ret = lib.mbind(
        ctypes.c_void_p(addr),
        ctypes.c_ulong(size_bytes),
        _MPOL_BIND,
        ctypes.byref(nodemask),
        ctypes.c_ulong(64),
        _MPOL_MF_STRICT | _MPOL_MF_MOVE,
    )
    if ret != 0:
        # Fallback without STRICT/MOVE (fresh zero pages will still bind on touch)
        ret = lib.mbind(
            ctypes.c_void_p(addr),
            ctypes.c_ulong(size_bytes),
            _MPOL_BIND,
            ctypes.byref(nodemask),
            ctypes.c_ulong(64),
            0,
        )
    return ret == 0


def _parallel_touch_pages(
    buf: mmap.mmap, size_bytes: int, num_threads: int = 8
) -> None:
    """Touch 1 byte per 4KB page in parallel to fault physical NUMA-local pages quickly."""
    page_size = 4096
    mv = memoryview(buf)
    chunk = max(
        page_size, ((size_bytes // max(1, num_threads)) // page_size) * page_size
    )

    def _touch_range(start: int, end: int) -> None:
        for off in range(start, end, page_size):
            mv[off] = 0

    if num_threads <= 1 or size_bytes <= 16 * (1024**2):
        _touch_range(0, size_bytes)
        mv.release()
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
        futs = []
        for s in range(0, size_bytes, chunk):
            e = min(size_bytes, s + chunk)
            futs.append(ex.submit(_touch_range, s, e))
        for f in futs:
            f.result()
    mv.release()


class ShmPinnedRegion:
    """POSIX /dev/shm region with NUMA mbind + cudaHostRegister for zero-SM Copy Engine DMA."""

    def __init__(
        self,
        shm_name: str,
        size_bytes: int,
        *,
        create: bool,
        numa_node: int = 0,
        register_cuda: bool = True,
        touch_threads: int = 8,
    ) -> None:
        if not shm_name.startswith("/"):
            shm_name = "/" + shm_name
        self.shm_name = shm_name
        self.shm_path = Path("/dev/shm") / shm_name.lstrip("/")
        self.size_bytes = int(size_bytes)
        self.create = create
        self.numa_node = numa_node
        self._closed = False
        self._registered = False
        self._created_segment = False
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._base_ptr: int = 0
        self._cudart = _load_cudart()

        flags = os.O_RDWR | (os.O_CREAT | os.O_TRUNC if create else 0)
        try:
            self._fd = os.open(str(self.shm_path), flags, 0o600)
            if create:
                self._created_segment = True
                os.ftruncate(self._fd, self.size_bytes)
            else:
                st = os.fstat(self._fd)
                if self.size_bytes <= 0:
                    self.size_bytes = st.st_size

            self._mm = mmap.mmap(
                self._fd,
                self.size_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            # Obtain exact virtual base address of mmap buffer
            c_buf = (ctypes.c_char * 1).from_buffer(self._mm)
            self._base_ptr = ctypes.addressof(c_buf)
            del c_buf

            if create:
                _mbind_numa(self._base_ptr, self.size_bytes, self.numa_node)
                _parallel_touch_pages(
                    self._mm, self.size_bytes, num_threads=touch_threads
                )

            if register_cuda:
                rc = self._cudart.cudaHostRegister(
                    ctypes.c_void_p(self._base_ptr),
                    ctypes.c_size_t(self.size_bytes),
                    _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"cudaHostRegister failed for {self.shm_name} ({self.size_bytes} B): cudaError={rc}"
                    )
                self._registered = True
        except BaseException:
            self.close()
            raise

        if create:
            atexit.register(self.close)
            self._install_signal_cleanup()

    def _install_signal_cleanup(self) -> None:
        import signal

        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev = signal.getsignal(sig)

                def _handler(signum, frame, _prev=prev, _self=self):
                    _self.close()
                    if callable(_prev):
                        _prev(signum, frame)
                    elif _prev == signal.SIG_DFL:
                        signal.signal(signum, signal.SIG_DFL)
                        os.kill(os.getpid(), signum)

                signal.signal(sig, _handler)
            except Exception:
                pass

    @property
    def base_ptr(self) -> int:
        return self._base_ptr

    def copy_d2h_async(
        self,
        shm_offset: int,
        src_gpu_tensor: torch.Tensor,
        nbytes: int,
        stream: torch.cuda.Stream,
    ) -> None:
        if shm_offset < 0 or shm_offset + nbytes > self.size_bytes:
            raise ValueError(
                f"SHM D2H out of bounds: offset={shm_offset}, nbytes={nbytes}, cap={self.size_bytes}"
            )
        rc = self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(self._base_ptr + shm_offset),
            ctypes.c_void_p(src_gpu_tensor.data_ptr()),
            ctypes.c_size_t(nbytes),
            _CUDA_MEMCPY_DEVICE_TO_HOST,
            ctypes.c_void_p(int(stream.cuda_stream)),
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync D2H failed: cudaError={rc}")

    def copy_h2d_async(
        self,
        shm_offset: int,
        dst_gpu_tensor: torch.Tensor,
        nbytes: int,
        stream: torch.cuda.Stream,
    ) -> None:
        if shm_offset < 0 or shm_offset + nbytes > self.size_bytes:
            raise ValueError(
                f"SHM H2D out of bounds: offset={shm_offset}, nbytes={nbytes}, cap={self.size_bytes}"
            )
        rc = self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(dst_gpu_tensor.data_ptr()),
            ctypes.c_void_p(self._base_ptr + shm_offset),
            ctypes.c_size_t(nbytes),
            _CUDA_MEMCPY_HOST_TO_DEVICE,
            ctypes.c_void_p(int(stream.cuda_stream)),
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync H2D failed: cudaError={rc}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._registered and self._base_ptr:
            try:
                self._cudart.cudaHostUnregister(ctypes.c_void_p(self._base_ptr))
            except Exception:
                pass
            self._registered = False
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        self._base_ptr = 0
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None
        if self._created_segment:
            try:
                if self.shm_path.exists():
                    self.shm_path.unlink()
            except Exception:
                pass
            self._created_segment = False


def _cleanup_stale_shm_files(prefix: str = "sglang_pd_shm_") -> int:
    """Unlink orphaned /dev/shm files whose creator PID is no longer alive (e.g. after SIGKILL)."""
    removed = 0
    shm_dir = Path("/dev/shm")
    if not shm_dir.exists():
        return 0
    for entry in shm_dir.glob(f"{prefix}*"):
        parts = entry.name.split("_")
        # Expected pattern: sglang_pd_shm_{pid}_r{rank}_p{port}
        if len(parts) >= 4 and parts[3].isdigit():
            pid = int(parts[3])
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                try:
                    entry.unlink()
                    removed += 1
                except OSError:
                    pass
            except PermissionError:
                pass
    return removed


class ShmSlotRingPool:
    """Ref-counted fixed-slot Pinned SHM Ring Pool owned by each Prefill rank.

    Supports:
      - Automatic sub-chunking for arbitrary prompt lengths (bounded SHM footprint)
      - Multiple concurrent Decode instances (1P-multi-D) & heterogeneous TP fan-out (ref_count >= 1)
      - Backpressure blocking when all slots are in-flight
    """

    def __init__(
        self,
        shm_name: str,
        total_bytes: int,
        num_slots: int = 16,
        numa_node: int = 0,
        touch_threads: int = 8,
    ) -> None:
        _cleanup_stale_shm_files()
        self.num_slots = int(num_slots)
        self.slot_bytes = (int(total_bytes) // self.num_slots // 4096) * 4096
        if self.slot_bytes <= 0:
            raise ValueError("slot_bytes must be > 0")
        self.total_bytes = self.slot_bytes * self.num_slots
        self.region = ShmPinnedRegion(
            shm_name=shm_name,
            size_bytes=self.total_bytes,
            create=True,
            numa_node=numa_node,
            register_cuda=True,
            touch_threads=touch_threads,
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._free_slots: Deque[int] = deque(range(self.num_slots))
        self._ref_counts: Dict[int, int] = {}

    @property
    def shm_name(self) -> str:
        return self.region.shm_name

    def slot_offset(self, slot_id: int) -> int:
        return slot_id * self.slot_bytes

    def acquire_slot(self, ref_count: int = 1, timeout_s: float = 120.0) -> int:
        if ref_count <= 0:
            raise ValueError("ref_count must be >= 1")
        with self._cond:
            ok = self._cond.wait_for(
                lambda: len(self._free_slots) > 0, timeout=timeout_s
            )
            if not ok:
                raise TimeoutError(
                    f"Timed out waiting for free SHM ring slot on {self.shm_name} "
                    f"(all {self.num_slots} slots busy)"
                )
            sid = self._free_slots.popleft()
            self._ref_counts[sid] = ref_count
            return sid

    def release_slot(self, slot_id: int) -> bool:
        """Decrement ref_count for slot_id; returns True when slot is recycled to free list."""
        with self._cond:
            rc = self._ref_counts.get(slot_id, 0)
            if rc <= 0:
                return False
            rc -= 1
            if rc == 0:
                self._ref_counts.pop(slot_id, None)
                self._free_slots.append(slot_id)
                self._cond.notify()
                return True
            self._ref_counts[slot_id] = rc
            return False

    @property
    def free_count(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def close(self) -> None:
        self.region.close()
