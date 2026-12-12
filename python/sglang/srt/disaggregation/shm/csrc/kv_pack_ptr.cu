// Pointer-Array Head-Outer Fused Gather/Scatter CUDA Kernel for SGLang
// TransferBackend.SHM.
//
// Adapts the 128-bit (uint4) vectorized Head-Outer Canonical layout:
//   canon_buf: [slice_heads, num_layers, kv_count, num_pages, page_size,
//   head_bytes]
// to SGLang's per-layer MHATokenToKVPool / MLATokenToKVPool pointer table:
//   kv_ptrs[0 .. num_layers-1]              -> K layer base pointers (or MLA
//   latent pointers) kv_ptrs[num_layers .. 2*num_layers-1]   -> V layer base
//   pointers (when kv_count == 2)
// where each layer buffer has page stride `kv_item_bytes = page_size *
// local_heads * head_bytes`.
//
// Properties:
//   - Dtype-agnostic (BF16 / FP16 / FP8) as long as head_bytes % 16 == 0
//   - Supports arbitrary page_size >= 1
//   - Supports heterogeneous TP head slicing via (head_offset, slice_heads)
//   - 16 threads per (token, head) vector (256B = 16 x uint4 coalesced
//   transactions)
//   - Shared-memory caching of page_indices reduces global index loads by 16x

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

struct PtrKVPackParams {
  const int64_t
      *__restrict__ kv_ptrs;     // [kv_count * num_layers] raw device addresses
  uint4 *__restrict__ canon_buf; // [slice_heads, num_layers, kv_count,
                                 // num_tokens, head_vecs]
  const int32_t *__restrict__ page_indices; // [num_pages]
  int64_t num_layers;
  int64_t kv_count; // 2 for MHA/GQA, 1 for MLA
  int64_t num_pages;
  int64_t page_size;
  int64_t local_heads;  // total heads per token in this rank's KV pool
  int64_t head_offset;  // starting head index inside this rank's KV pool
  int64_t slice_heads;  // number of heads packed/unpacked into canon_buf
  int64_t kv_item_vecs; // kv_item_bytes / 16 (uint4 stride per page)
  int64_t head_vecs;    // head_bytes / 16 (16 for head_dim=128 BF16)
};

template <bool kIsPack>
__global__ __launch_bounds__(256) void kv_pack_ptr_head_outer_kernel(
    const PtrKVPackParams p) {
  constexpr int kThreadsPerTok = 16;
  constexpr int kToksPerBlock = 256 / kThreadsPerTok; // 16 tokens per block

  __shared__ int32_t s_pages[kToksPerBlock];
  __shared__ int32_t s_subtoks[kToksPerBlock];

  const int tid = threadIdx.x;
  const int64_t num_tokens = p.num_pages * p.page_size;
  const int64_t tok_base = static_cast<int64_t>(blockIdx.y) * kToksPerBlock;

  if (tid < kToksPerBlock) {
    const int64_t tok = tok_base + tid;
    if (tok < num_tokens) {
      const int64_t pg_idx = tok / p.page_size;
      s_pages[tid] = p.page_indices[pg_idx];
      s_subtoks[tid] = static_cast<int32_t>(tok - pg_idx * p.page_size);
    } else {
      s_pages[tid] = -1;
      s_subtoks[tid] = 0;
    }
  }
  __syncthreads();

  const int tok_in_blk = tid >> 4; // 0..15
  const int lane = tid & 15;       // 0..15
  const int64_t tok = tok_base + tok_in_blk;
  if (tok >= num_tokens) {
    return;
  }

  const int64_t page_id = static_cast<int64_t>(s_pages[tok_in_blk]);
  const int64_t sub_tok = static_cast<int64_t>(s_subtoks[tok_in_blk]);

  const int64_t bid_x = static_cast<int64_t>(blockIdx.x);
  const int64_t slice_h = bid_x % p.slice_heads;
  const int64_t tmp = bid_x / p.slice_heads;
  const int64_t kv = tmp % p.kv_count;
  const int64_t layer = tmp / p.kv_count;

  const int64_t local_h = p.head_offset + slice_h;

  // Per-layer KV buffer pointer: kv_ptrs[kv * num_layers + layer]
  uint4 *__restrict__ layer_base =
      reinterpret_cast<uint4 *>(p.kv_ptrs[kv * p.num_layers + layer]);

  // Offset inside layer buffer: page_id * kv_item_vecs + (sub_tok * local_heads
  // + local_h) * head_vecs
  const int64_t kv_vec_base = page_id * p.kv_item_vecs +
                              (sub_tok * p.local_heads + local_h) * p.head_vecs;

  // Head-Outer Canonical offset: [slice_heads, num_layers, kv_count,
  // num_tokens, head_vecs]
  const int64_t canon_vec_base =
      ((((slice_h * p.num_layers + layer) * p.kv_count + kv) * num_tokens) +
       tok) *
      p.head_vecs;

  uint4 *__restrict__ kv_ptr = layer_base + kv_vec_base;
  uint4 *__restrict__ canon_ptr = p.canon_buf + canon_vec_base;

  for (int64_t v = lane; v < p.head_vecs; v += kThreadsPerTok) {
    if constexpr (kIsPack) {
      canon_ptr[v] = kv_ptr[v];
    } else {
      kv_ptr[v] = canon_ptr[v];
    }
  }
}

void launch_kv_pack_ptr_impl(torch::Tensor kv_ptrs, torch::Tensor page_indices,
                             torch::Tensor canon_buf, int64_t num_layers,
                             int64_t kv_count, int64_t page_size,
                             int64_t local_heads, int64_t head_offset,
                             int64_t slice_heads, int64_t kv_item_bytes,
                             int64_t head_bytes, bool is_pack,
                             int64_t stream_ptr) {
  TORCH_CHECK(kv_ptrs.is_cuda() && kv_ptrs.is_contiguous(),
              "kv_ptrs must be contiguous CUDA int64");
  TORCH_CHECK(page_indices.is_cuda() && page_indices.is_contiguous(),
              "page_indices must be contiguous CUDA int32");
  TORCH_CHECK(canon_buf.is_cuda() && canon_buf.is_contiguous(),
              "canon_buf must be contiguous CUDA");
  TORCH_CHECK(kv_ptrs.scalar_type() == torch::kInt64, "kv_ptrs must be int64");
  TORCH_CHECK(page_indices.scalar_type() == torch::kInt32,
              "page_indices must be int32");
  TORCH_CHECK(head_bytes % 16 == 0,
              "head_bytes must be a multiple of 16 bytes");
  TORCH_CHECK(kv_item_bytes % 16 == 0,
              "kv_item_bytes must be a multiple of 16 bytes");
  TORCH_CHECK(head_offset >= 0 && head_offset + slice_heads <= local_heads,
              "head slice out of bounds");

  const int64_t num_pages = page_indices.numel();
  if (num_pages == 0 || slice_heads == 0 || num_layers == 0) {
    return;
  }

  const int64_t num_tokens = num_pages * page_size;
  const int64_t expected_bytes =
      slice_heads * num_layers * kv_count * num_tokens * head_bytes;
  TORCH_CHECK(canon_buf.nbytes() >= expected_bytes, "canon_buf too small: got ",
              canon_buf.nbytes(), " bytes, need ", expected_bytes);

  PtrKVPackParams params;
  params.kv_ptrs = kv_ptrs.data_ptr<int64_t>();
  params.canon_buf = reinterpret_cast<uint4 *>(canon_buf.data_ptr());
  params.page_indices = page_indices.data_ptr<int32_t>();
  params.num_layers = num_layers;
  params.kv_count = kv_count;
  params.num_pages = num_pages;
  params.page_size = page_size;
  params.local_heads = local_heads;
  params.head_offset = head_offset;
  params.slice_heads = slice_heads;
  params.kv_item_vecs = kv_item_bytes / 16;
  params.head_vecs = head_bytes / 16;

  constexpr int kToksPerBlock = 16;
  dim3 block(256);
  dim3 grid(static_cast<unsigned int>(num_layers * kv_count * slice_heads),
            static_cast<unsigned int>((num_tokens + kToksPerBlock - 1) /
                                      kToksPerBlock));

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (is_pack) {
    kv_pack_ptr_head_outer_kernel<true><<<grid, block, 0, stream>>>(params);
  } else {
    kv_pack_ptr_head_outer_kernel<false><<<grid, block, 0, stream>>>(params);
  }
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(
      err == cudaSuccess,
      "kv_pack_ptr_head_outer_kernel launch failed: ", cudaGetErrorString(err));
}

} // namespace

void kv_pack_ptr_head_outer(torch::Tensor kv_ptrs, torch::Tensor page_indices,
                            torch::Tensor canon_buf, int64_t num_layers,
                            int64_t kv_count, int64_t page_size,
                            int64_t local_heads, int64_t head_offset,
                            int64_t slice_heads, int64_t kv_item_bytes,
                            int64_t head_bytes, int64_t stream_ptr) {
  launch_kv_pack_ptr_impl(kv_ptrs, page_indices, canon_buf, num_layers,
                          kv_count, page_size, local_heads, head_offset,
                          slice_heads, kv_item_bytes, head_bytes, true,
                          stream_ptr);
}

void kv_unpack_ptr_head_outer(torch::Tensor kv_ptrs, torch::Tensor page_indices,
                              torch::Tensor canon_buf, int64_t num_layers,
                              int64_t kv_count, int64_t page_size,
                              int64_t local_heads, int64_t head_offset,
                              int64_t slice_heads, int64_t kv_item_bytes,
                              int64_t head_bytes, int64_t stream_ptr) {
  launch_kv_pack_ptr_impl(kv_ptrs, page_indices, canon_buf, num_layers,
                          kv_count, page_size, local_heads, head_offset,
                          slice_heads, kv_item_bytes, head_bytes, false,
                          stream_ptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kv_pack_ptr_head_outer", &kv_pack_ptr_head_outer,
        "Fused uint4 pointer-array KV pack (Head-Outer)");
  m.def("kv_unpack_ptr_head_outer", &kv_unpack_ptr_head_outer,
        "Fused uint4 pointer-array KV unpack (Head-Outer)");
}
