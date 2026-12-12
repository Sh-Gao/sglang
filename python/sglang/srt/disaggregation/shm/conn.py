from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
import queue
import struct
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import numpy.typing as npt
import torch
import zmq

from sglang.srt.disaggregation.base.conn import (
    KVArgs,
    KVPoll,
    KVTransferDestination,
)
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.shm.kv_pack_ptr_kernel import (
    get_kv_pack_ptr_ext,
    kv_pack_ptr_head_outer,
    kv_unpack_ptr_head_outer,
)
from sglang.srt.disaggregation.shm.shm_channel import (
    ShmPinnedRegion,
    ShmSlotRingPool,
    detect_gpu_numa_node,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)


class ShmKVTransferError(Exception):
    def __init__(self, bootstrap_room: int, failure_reason: str):
        super().__init__(failure_reason)
        self.bootstrap_room = bootstrap_room
        self.failure_reason = failure_reason

    def __str__(self) -> str:
        return f"ShmKVTransferError(bootstrap_room={self.bootstrap_room}): {self.failure_reason}"


def _serialize_aux_buffers(kv_args: KVArgs, aux_index: int) -> bytes:
    """Pack all SGLang aux buffers for a request into a single compact binary blob."""
    num_bufs = len(kv_args.aux_data_ptrs)
    parts: List[bytes] = [struct.pack("<I", num_bufs)]
    for i in range(num_bufs):
        length = kv_args.aux_item_lens[i]
        src_addr = kv_args.aux_data_ptrs[i] + length * aux_index
        raw = bytes((ctypes.c_byte * length).from_address(src_addr))
        parts.append(struct.pack("<II", i, length))
        parts.append(raw)
    return b"".join(parts)


def _deserialize_aux_buffers(kv_args: KVArgs, aux_index: int, blob: bytes) -> None:
    """Unpack binary aux blob directly into Decode's aux_data_ptrs[i] at aux_index."""
    if not blob:
        return
    offset = 0
    (num_bufs,) = struct.unpack_from("<I", blob, offset)
    offset += 4
    for _ in range(num_bufs):
        buf_idx, length = struct.unpack_from("<II", blob, offset)
        offset += 8
        data = blob[offset : offset + length]
        offset += length
        dst_addr = (
            kv_args.aux_data_ptrs[buf_idx] + kv_args.aux_item_lens[buf_idx] * aux_index
        )
        dst_buf = (ctypes.c_byte * length).from_address(dst_addr)
        dst_buf[:] = data


@dataclasses.dataclass
class _ShmTransferKVChunk:
    room: int
    prefill_kv_indices: npt.NDArray[np.int32]
    index_slice: slice
    is_last: bool
    prefill_aux_index: Optional[int]
    ready_event: Optional[torch.cuda.Event]


@dataclasses.dataclass
class _ShmDecodeRegInfo:
    session_id: str
    endpoint: str
    dst_port: int
    dst_tp_rank: int
    dst_attn_tp_size: int
    dst_kv_head_num: int


@dataclasses.dataclass
class _ShmTransferInfo:
    room: int
    session_id: str
    endpoint: str
    dst_port: int
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: Optional[int]
    required_dst_info_num: int
    is_dummy: bool
    decode_prefix_len: Optional[int] = None


@dataclasses.dataclass
class _ShmRecvChunkTask:
    room: int
    prefill_tp_rank: int
    prefill_tp_size: int
    prefill_local_heads: int
    prefill_endpoint: str
    prefill_port: int
    shm_name: str
    slot_id: int
    shm_offset: int
    num_pages: int
    slice_start: int
    slice_end: int
    total_bytes: int
    is_final: bool
    aux_blob: bytes


class ShmKVManager(CommonKVManager):
    """Single-node NUMA-aware Host Pinned SHM + Hardware Copy Engine KV transfer manager.

    Enables zero-dependency single-node PD disaggregation on PCIe multi-GPU servers
    (without RDMA/Mooncake/NIXL or PCIe switches):
      - Head-Outer Canonical staging layout [slice_heads, num_layers, kv_count, tokens, head_bytes]
      - Fused pointer-array uint4 CUDA Gather/Scatter kernel (dtype-agnostic, page_size >= 1)
      - Dedicated non-blocking transfer_stream + Copy Engine DMA (zero SM contention)
      - Native heterogeneous TP support (TP_P == TP_D, TP_P > TP_D, TP_P < TP_D) & 1P-multi-D
    """

    HDR_REG = b"SHM_REG"
    HDR_REQ = b"SHM_REQ"
    HDR_CHUNK = b"SHM_CHUNK"
    HDR_SLOT_FREE = b"SHM_SLOT_FREE"
    HDR_STATUS = b"SHM_STATUS"

    supports_role_switch: bool = True

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

        self.gpu_id = int(self.kv_args.gpu_id)
        self.numa_node = detect_gpu_numa_node(self.gpu_id)
        self.page_size = int(getattr(self.kv_args, "page_size", 1) or 1)
        self.kv_count = 1 if self.is_mla_backend else 2
        self.num_layers = (
            len(self.kv_args.kv_data_ptrs)
            if self.is_mla_backend
            else len(self.kv_args.kv_data_ptrs) // 2
        )
        self.kv_item_bytes = int(self.kv_args.kv_item_lens[0])
        if self.is_mla_backend:
            self.local_heads = 1
        else:
            raw_heads = getattr(self.kv_args, "kv_head_num", None)
            if raw_heads and int(raw_heads) > 0:
                self.local_heads = int(raw_heads)
            else:
                self.local_heads = max(1, self.kv_item_bytes // (self.page_size * 256))
        self.head_bytes = self.kv_item_bytes // (self.page_size * self.local_heads)

        get_kv_pack_ptr_ext()

        with torch.cuda.device(self.gpu_id):
            self.kv_ptrs_dev = torch.tensor(
                self.kv_args.kv_data_ptrs,
                dtype=torch.int64,
                device=f"cuda:{self.gpu_id}",
            )
            self.transfer_stream = torch.cuda.Stream(device=self.gpu_id)

        self._zmq_ctx = zmq.Context()
        self._push_sockets: Dict[str, Tuple[zmq.Socket, threading.Lock]] = {}
        self._push_map_lock = threading.Lock()
        self.session_id = (
            f"shm_{os.getpid()}_r{self.kv_args.engine_rank}_{self.rank_port}"
        )
        self._stop_event = threading.Event()

        shm_mb = int(os.environ.get("SGLANG_DISAGGREGATION_SHM_SIZE_MB", "1024"))
        num_slots = int(os.environ.get("SGLANG_DISAGGREGATION_SHM_NUM_SLOTS", "16"))

        self.shm_pool: Optional[ShmSlotRingPool] = None
        self._remote_shm_cache: Dict[str, ShmPinnedRegion] = {}

        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.decode_reg_table: Dict[str, _ShmDecodeRegInfo] = {}
            self.transfer_infos: Dict[int, Dict[str, _ShmTransferInfo]] = {}
            self.transfer_info_lock = threading.Lock()
            self.transfer_queue: queue.Queue[_ShmTransferKVChunk] = queue.Queue()

            shm_name = (
                f"/sglang_pd_shm_{os.getpid()}_r{self.attn_tp_rank}_p{self.rank_port}"
            )
            self.shm_pool = ShmSlotRingPool(
                shm_name=shm_name,
                total_bytes=shm_mb * (1024**2),
                num_slots=num_slots,
                numa_node=self.numa_node,
                touch_threads=8,
            )
            with torch.cuda.device(self.gpu_id):
                self._staging_gpu = torch.empty(
                    self.shm_pool.slot_bytes,
                    dtype=torch.uint8,
                    device=f"cuda:{self.gpu_id}",
                )
            logger.info(
                f"[ShmKVManager PREFILL rank={self.attn_tp_rank} gpu={self.gpu_id} numa={self.numa_node}] "
                f"Created Pinned SHM ring {shm_name} ({shm_mb} MiB, {num_slots} slots x "
                f"{self.shm_pool.slot_bytes // (1024**2)} MiB)"
            )
            self._start_prefill_threads()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.decode_req_indices: Dict[int, npt.NDArray[np.int32]] = {}
            self.decode_req_aux_idx: Dict[int, Optional[int]] = {}
            self.decode_req_lock = threading.Lock()
            self.prefill_response_tracker: Dict[int, Set[int]] = defaultdict(set)
            self.recv_queue: queue.Queue[_ShmRecvChunkTask] = queue.Queue()
            self._staging_gpu: Optional[torch.Tensor] = None
            logger.info(
                f"[ShmKVManager DECODE rank={self.attn_tp_rank} gpu={self.gpu_id} numa={self.numa_node}] "
                f"Ready for zero-copy Pinned SHM Copy Engine H2D (local_heads={self.local_heads}, "
                f"head_bytes={self.head_bytes})"
            )
            self._start_decode_threads()

    def teardown(self) -> None:
        self._stop_event.set()
        if self.shm_pool is not None:
            self.shm_pool.close()
            self.shm_pool = None
        for region in list(self._remote_shm_cache.values()):
            region.close()
        self._remote_shm_cache.clear()

    def _send_zmq(self, remote_ip: str, remote_port: int, frames: List[bytes]) -> None:
        na = NetworkAddress(remote_ip, remote_port)
        endpoint = na.to_tcp()
        with self._push_map_lock:
            entry = self._push_sockets.get(endpoint)
            if entry is None:
                sock = self._zmq_ctx.socket(zmq.PUSH)
                if na.is_ipv6:
                    sock.setsockopt(zmq.IPV6, 1)
                sock.connect(endpoint)
                entry = (sock, threading.Lock())
                self._push_sockets[endpoint] = entry
        sock, lock = entry
        with lock:
            sock.send_multipart(frames)

    # ============================== CommonKVManager Hooks ==============================

    def build_receiver_registration_message(self) -> List[bytes]:
        return [
            self.HDR_REG,
            self.session_id.encode("ascii"),
            self.local_ip.encode("ascii"),
            str(self.rank_port).encode("ascii"),
            str(self.attn_tp_rank).encode("ascii"),
            str(self.attn_tp_size).encode("ascii"),
            str(self.local_heads).encode("ascii"),
        ]

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room: int,
        required_dst_info_num: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
        state_indices: Optional[List],
        decode_prefix_len: Optional[int],
        is_dummy: bool,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ) -> List[bytes]:
        kv_arr = np.asarray(kv_indices, dtype=np.int32)
        decode_prefix_bytes = (
            str(int(decode_prefix_len)).encode("ascii")
            if decode_prefix_len is not None and decode_prefix_len > 0
            else b""
        )
        return [
            self.HDR_REQ,
            str(bootstrap_room).encode("ascii"),
            self.session_id.encode("ascii"),
            self.local_ip.encode("ascii"),
            str(self.rank_port).encode("ascii"),
            kv_arr.tobytes() if not is_dummy else b"",
            str(aux_index).encode("ascii")
            if (not is_dummy and aux_index is not None)
            else b"",
            str(required_dst_info_num).encode("ascii"),
            b"1" if is_dummy else b"0",
            decode_prefix_bytes,
        ]

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
        trace_ctx: Optional[object] = None,
    ) -> None:
        if state_indices:
            raise NotImplementedError(
                "TransferBackend.SHM does not yet support hybrid Mamba/SWA extra state_indices."
            )
        ready_ev: Optional[torch.cuda.Event]
        if isinstance(wait_event, torch.cuda.Event):
            ready_ev = wait_event
        else:
            ready_ev = torch.cuda.Event()
            ready_ev.record(torch.cuda.current_stream(self.gpu_id))
        self.transfer_queue.put(
            _ShmTransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=np.array(kv_indices, dtype=np.int32, copy=True),
                index_slice=index_slice,
                is_last=is_last,
                prefill_aux_index=aux_index,
                ready_event=ready_ev,
            )
        )

    # ============================== Prefill Threads ==============================

    def _start_prefill_threads(self) -> None:
        def _bootstrap_and_ack_loop() -> None:
            assert self.shm_pool is not None
            while not self._stop_event.is_set():
                msg = self.server_socket.recv_multipart()
                hdr = msg[0]
                if hdr == self.HDR_SLOT_FREE:
                    slot_id = int(msg[1].decode("ascii"))
                    self.shm_pool.release_slot(slot_id)
                elif hdr == self.HDR_REG:
                    sid = msg[1].decode("ascii")
                    self.decode_reg_table[sid] = _ShmDecodeRegInfo(
                        session_id=sid,
                        endpoint=msg[2].decode("ascii"),
                        dst_port=int(msg[3].decode("ascii")),
                        dst_tp_rank=int(msg[4].decode("ascii")),
                        dst_attn_tp_size=int(msg[5].decode("ascii")),
                        dst_kv_head_num=int(msg[6].decode("ascii")),
                    )
                elif hdr == self.HDR_REQ:
                    room = int(msg[1].decode("ascii"))
                    sid = msg[2].decode("ascii")
                    endpoint = msg[3].decode("ascii")
                    dst_port = int(msg[4].decode("ascii"))
                    is_dummy = msg[8] == b"1"
                    decode_prefix_len = (
                        int(msg[9].decode("ascii")) if len(msg) > 9 and msg[9] else None
                    )
                    if is_dummy:
                        dst_kv_indices = np.empty(0, dtype=np.int32)
                        dst_aux_index = None
                    else:
                        dst_kv_indices = np.frombuffer(msg[5], dtype=np.int32).copy()
                        dst_aux_index = int(msg[6].decode("ascii")) if msg[6] else None
                    required_dst = int(msg[7].decode("ascii"))

                    with self.transfer_info_lock:
                        room_map = self.transfer_infos.setdefault(room, {})
                        room_map[sid] = _ShmTransferInfo(
                            room=room,
                            session_id=sid,
                            endpoint=endpoint,
                            dst_port=dst_port,
                            dst_kv_indices=dst_kv_indices,
                            dst_aux_index=dst_aux_index,
                            required_dst_info_num=required_dst,
                            is_dummy=is_dummy,
                            decode_prefix_len=decode_prefix_len,
                        )
                        ready = len(room_map) >= required_dst
                    if ready:
                        self.update_status(room, KVPoll.WaitingForInput)

        def _prefill_transfer_worker() -> None:
            assert self.shm_pool is not None
            torch.cuda.set_device(self.gpu_id)
            bytes_per_page_all_layers = (
                self.local_heads
                * self.num_layers
                * self.kv_count
                * self.page_size
                * self.head_bytes
            )
            max_pages_per_slot = max(
                1, self.shm_pool.slot_bytes // bytes_per_page_all_layers
            )

            while not self._stop_event.is_set():
                chunk = self.transfer_queue.get()
                room = chunk.room
                try:
                    with self.transfer_info_lock:
                        dst_reqs = list(self.transfer_infos.get(room, {}).values())

                    if not dst_reqs:
                        self.record_failure(
                            room, f"Missing decode transfer info for room {room}"
                        )
                        self.update_status(room, KVPoll.Failed)
                        continue

                    non_dummy_reqs = [r for r in dst_reqs if not r.is_dummy]
                    dummy_reqs = [r for r in dst_reqs if r.is_dummy]

                    if chunk.is_last:
                        for dreq in dummy_reqs:
                            self._send_zmq(
                                dreq.endpoint,
                                dreq.dst_port,
                                [
                                    self.HDR_STATUS,
                                    str(room).encode("ascii"),
                                    str(int(KVPoll.Success)).encode("ascii"),
                                    str(self.attn_tp_rank).encode("ascii"),
                                ],
                            )

                    if non_dummy_reqs:
                        slice_start = chunk.index_slice.start or 0
                        min_dst_len = min(
                            len(r.dst_kv_indices[chunk.index_slice])
                            for r in non_dummy_reqs
                        )
                        p_indices = chunk.prefill_kv_indices[:min_dst_len]
                        total_pages = len(p_indices)

                        aux_blob = b""
                        if (
                            chunk.is_last
                            and self.pp_group.is_last_rank
                            and chunk.prefill_aux_index is not None
                        ):
                            aux_blob = _serialize_aux_buffers(
                                self.kv_args, chunk.prefill_aux_index
                            )

                        if chunk.ready_event is not None:
                            self.transfer_stream.wait_event(chunk.ready_event)

                        sub_ranges: List[Tuple[int, int]] = []
                        if total_pages == 0:
                            sub_ranges.append((0, 0))
                        else:
                            for s in range(0, total_pages, max_pages_per_slot):
                                sub_ranges.append(
                                    (s, min(total_pages, s + max_pages_per_slot))
                                )

                        for sub_idx, (sub_s, sub_e) in enumerate(sub_ranges):
                            sub_is_final = chunk.is_last and (
                                sub_idx == len(sub_ranges) - 1
                            )
                            sub_pages = sub_e - sub_s
                            sub_bytes = sub_pages * bytes_per_page_all_layers

                            slot_id = -1
                            shm_off = 0
                            if sub_pages > 0:
                                slot_id = self.shm_pool.acquire_slot(
                                    ref_count=len(non_dummy_reqs)
                                )
                                shm_off = self.shm_pool.slot_offset(slot_id)
                                with torch.cuda.stream(self.transfer_stream):
                                    sub_idx_dev = torch.from_numpy(
                                        p_indices[sub_s:sub_e]
                                    ).to(
                                        device=f"cuda:{self.gpu_id}", non_blocking=True
                                    )
                                    kv_pack_ptr_head_outer(
                                        self.kv_ptrs_dev,
                                        sub_idx_dev,
                                        self._staging_gpu,
                                        num_layers=self.num_layers,
                                        kv_count=self.kv_count,
                                        page_size=self.page_size,
                                        local_heads=self.local_heads,
                                        head_offset=0,
                                        slice_heads=self.local_heads,
                                        kv_item_bytes=self.kv_item_bytes,
                                        head_bytes=self.head_bytes,
                                        stream=self.transfer_stream,
                                    )
                                    self.shm_pool.region.copy_d2h_async(
                                        shm_off,
                                        self._staging_gpu,
                                        sub_bytes,
                                        self.transfer_stream,
                                    )
                                self.transfer_stream.synchronize()

                            for dreq in non_dummy_reqs:
                                self._send_zmq(
                                    dreq.endpoint,
                                    dreq.dst_port,
                                    [
                                        self.HDR_CHUNK,
                                        str(room).encode("ascii"),
                                        str(self.attn_tp_rank).encode("ascii"),
                                        str(self.attn_tp_size).encode("ascii"),
                                        str(self.local_heads).encode("ascii"),
                                        self.local_ip.encode("ascii"),
                                        str(self.rank_port).encode("ascii"),
                                        self.shm_pool.shm_name.encode("ascii"),
                                        str(slot_id).encode("ascii"),
                                        str(shm_off).encode("ascii"),
                                        str(sub_pages).encode("ascii"),
                                        str(slice_start + sub_s).encode("ascii"),
                                        str(slice_start + sub_e).encode("ascii"),
                                        str(sub_bytes).encode("ascii"),
                                        b"1" if sub_is_final else b"0",
                                        aux_blob if sub_is_final else b"",
                                    ],
                                )

                    if chunk.is_last:
                        self.update_status(room, KVPoll.Success)
                        with self.transfer_info_lock:
                            self.transfer_infos.pop(room, None)

                except Exception as e:
                    logger.exception(
                        f"[ShmKVManager PREFILL] Transfer failed for room={room}: {e}"
                    )
                    self.record_failure(room, str(e))
                    self.update_status(room, KVPoll.Failed)
                    with self.transfer_info_lock:
                        dst_reqs = list(self.transfer_infos.pop(room, {}).values())
                    for dreq in dst_reqs:
                        try:
                            self._send_zmq(
                                dreq.endpoint,
                                dreq.dst_port,
                                [
                                    self.HDR_STATUS,
                                    str(room).encode("ascii"),
                                    str(int(KVPoll.Failed)).encode("ascii"),
                                    str(self.attn_tp_rank).encode("ascii"),
                                ],
                            )
                        except Exception:
                            pass

        threading.Thread(
            target=_bootstrap_and_ack_loop, daemon=True, name="shm-prefill-ctrl"
        ).start()
        threading.Thread(
            target=_prefill_transfer_worker, daemon=True, name="shm-prefill-dma"
        ).start()

    # ============================== Decode Threads ==============================

    def register_decode_request(
        self,
        room: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
    ) -> None:
        with self.decode_req_lock:
            self.decode_req_indices[room] = np.array(
                kv_indices, dtype=np.int32, copy=True
            )
            self.decode_req_aux_idx[room] = aux_index

    def clear_decode_request(self, room: int) -> None:
        with self.decode_req_lock:
            self.decode_req_indices.pop(room, None)
            self.decode_req_aux_idx.pop(room, None)
        self.prefill_response_tracker.pop(room, None)

    def _get_or_open_remote_shm(self, shm_name: str) -> ShmPinnedRegion:
        region = self._remote_shm_cache.get(shm_name)
        if region is None:
            region = ShmPinnedRegion(
                shm_name=shm_name,
                size_bytes=0,
                create=False,
                numa_node=self.numa_node,
                register_cuda=True,
            )
            self._remote_shm_cache[shm_name] = region
            logger.info(
                f"[ShmKVManager DECODE gpu={self.gpu_id}] Mapped & pinned remote SHM {shm_name} "
                f"({region.size_bytes // (1024**2)} MiB)"
            )
        return region

    def _start_decode_threads(self) -> None:
        def _decode_zmq_loop() -> None:
            while not self._stop_event.is_set():
                msg = self.server_socket.recv_multipart()
                hdr = msg[0]
                if hdr == self.HDR_CHUNK:
                    task = _ShmRecvChunkTask(
                        room=int(msg[1].decode("ascii")),
                        prefill_tp_rank=int(msg[2].decode("ascii")),
                        prefill_tp_size=int(msg[3].decode("ascii")),
                        prefill_local_heads=int(msg[4].decode("ascii")),
                        prefill_endpoint=msg[5].decode("ascii"),
                        prefill_port=int(msg[6].decode("ascii")),
                        shm_name=msg[7].decode("ascii"),
                        slot_id=int(msg[8].decode("ascii")),
                        shm_offset=int(msg[9].decode("ascii")),
                        num_pages=int(msg[10].decode("ascii")),
                        slice_start=int(msg[11].decode("ascii")),
                        slice_end=int(msg[12].decode("ascii")),
                        total_bytes=int(msg[13].decode("ascii")),
                        is_final=(msg[14] == b"1"),
                        aux_blob=msg[15],
                    )
                    self.recv_queue.put(task)
                elif hdr == self.HDR_STATUS:
                    room = int(msg[1].decode("ascii"))
                    status = int(msg[2].decode("ascii"))
                    prefill_rank = int(msg[3].decode("ascii"))
                    if status == KVPoll.Success:
                        self._mark_prefill_rank_done(room, prefill_rank)
                    else:
                        self.record_failure(
                            room, f"Prefill rank {prefill_rank} reported failure"
                        )
                        self.update_status(room, KVPoll.Failed)

        def _decode_gpu_worker() -> None:
            torch.cuda.set_device(self.gpu_id)
            while not self._stop_event.is_set():
                task = self.recv_queue.get()
                room = task.room
                try:
                    if task.num_pages > 0 and task.slot_id >= 0:
                        region = self._get_or_open_remote_shm(task.shm_name)

                        with self.decode_req_lock:
                            dst_indices_full = self.decode_req_indices.get(room)

                        if dst_indices_full is not None:
                            dst_sub = dst_indices_full[
                                task.slice_start : task.slice_end
                            ]
                            p_tp = task.prefill_tp_size
                            d_tp = self.attn_tp_size
                            p_heads = task.prefill_local_heads
                            d_heads = self.local_heads

                            if self.is_mla_backend or p_tp == d_tp:
                                src_byte_off = task.shm_offset
                                copy_bytes = task.total_bytes
                                dst_head_off = 0
                                slice_heads = d_heads
                            elif p_tp > d_tp:
                                ratio = p_tp // d_tp
                                src_byte_off = task.shm_offset
                                copy_bytes = task.total_bytes
                                dst_head_off = (task.prefill_tp_rank % ratio) * p_heads
                                slice_heads = p_heads
                            else:
                                ratio = d_tp // p_tp
                                src_head_off = (self.attn_tp_rank % ratio) * d_heads
                                bytes_per_head = task.total_bytes // p_heads
                                src_byte_off = (
                                    task.shm_offset + src_head_off * bytes_per_head
                                )
                                copy_bytes = d_heads * bytes_per_head
                                dst_head_off = 0
                                slice_heads = d_heads

                            if (
                                self._staging_gpu is None
                                or self._staging_gpu.numel() < copy_bytes
                            ):
                                self._staging_gpu = torch.empty(
                                    max(copy_bytes, 64 * (1024**2)),
                                    dtype=torch.uint8,
                                    device=f"cuda:{self.gpu_id}",
                                )

                            with torch.cuda.stream(self.transfer_stream):
                                dst_idx_dev = torch.from_numpy(dst_sub).to(
                                    device=f"cuda:{self.gpu_id}", non_blocking=True
                                )
                                region.copy_h2d_async(
                                    src_byte_off,
                                    self._staging_gpu,
                                    copy_bytes,
                                    self.transfer_stream,
                                )
                                kv_unpack_ptr_head_outer(
                                    self.kv_ptrs_dev,
                                    dst_idx_dev,
                                    self._staging_gpu,
                                    num_layers=self.num_layers,
                                    kv_count=self.kv_count,
                                    page_size=self.page_size,
                                    local_heads=d_heads,
                                    head_offset=dst_head_off,
                                    slice_heads=slice_heads,
                                    kv_item_bytes=self.kv_item_bytes,
                                    head_bytes=self.head_bytes,
                                    stream=self.transfer_stream,
                                )
                            self.transfer_stream.synchronize()

                        self._send_zmq(
                            task.prefill_endpoint,
                            task.prefill_port,
                            [self.HDR_SLOT_FREE, str(task.slot_id).encode("ascii")],
                        )

                    if task.is_final:
                        if task.aux_blob:
                            with self.decode_req_lock:
                                aux_idx = self.decode_req_aux_idx.get(room)
                            if aux_idx is not None:
                                _deserialize_aux_buffers(
                                    self.kv_args, aux_idx, task.aux_blob
                                )
                        self._mark_prefill_rank_done(room, task.prefill_tp_rank)

                except Exception as e:
                    logger.exception(
                        f"[ShmKVManager DECODE] Receive failed for room={room}: {e}"
                    )
                    if task.slot_id >= 0:
                        try:
                            self._send_zmq(
                                task.prefill_endpoint,
                                task.prefill_port,
                                [self.HDR_SLOT_FREE, str(task.slot_id).encode("ascii")],
                            )
                        except Exception:
                            pass
                    self.record_failure(room, str(e))
                    self.update_status(room, KVPoll.Failed)

        threading.Thread(
            target=_decode_zmq_loop, daemon=True, name="shm-decode-ctrl"
        ).start()
        threading.Thread(
            target=_decode_gpu_worker, daemon=True, name="shm-decode-dma"
        ).start()

    def _mark_prefill_rank_done(self, room: int, prefill_rank: int) -> None:
        self.prefill_response_tracker[room].add(prefill_rank)
        expected = self.required_prefill_response_num_table.get(room, 1)
        if len(self.prefill_response_tracker[room]) >= expected:
            self.update_status(room, KVPoll.Success)


class ShmKVSender(CommonKVSender):
    pass


class ShmKVReceiver(CommonKVReceiver):
    def send_metadata(
        self,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        decode_prefix_len: Optional[int] = None,
        destination: KVTransferDestination = KVTransferDestination.DEVICE,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ):
        assert isinstance(self.kv_mgr, ShmKVManager)
        self.kv_mgr.register_decode_request(
            self.bootstrap_room, np.asarray(kv_indices, dtype=np.int32), aux_index
        )
        super().send_metadata(
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=state_indices,
            decode_prefix_len=decode_prefix_len,
            destination=destination,
            device_kv_indices=device_kv_indices,
        )

    def clear(self) -> None:
        if isinstance(self.kv_mgr, ShmKVManager) and self.bootstrap_room is not None:
            self.kv_mgr.clear_decode_request(self.bootstrap_room)
        super().clear()


class ShmKVBootstrapServer(CommonKVBootstrapServer):
    pass
