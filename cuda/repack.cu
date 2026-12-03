// Orbiq Engine — GPU Row-Major -> 32-Row Warp-Tile Repacker (`cuda/repack.cu`)
//
// Converts `.omoe` v1 row-major payloads & Q4 scales into coalesced `uint4`
// 32-row warp-interleaved GPU tiles matching `orbiq_moe.cuda.workspace` bit-for-bit:
//   - Q2 payload `[M, K/16]` u32 -> `[mt_cnt, n_b256, 4, 32]` uint4 (zero-padded rows)
//   - Q4 payload `[M, K/8]`  u32 -> `[mt_cnt, n_b256, 8, 32]` uint4 (zero-padded rows)
//   - Q4 scales  [M, K/256]  u16 -> `[mt_cnt, n_b256, 32]`    u16   (zero-padded rows)
//
// Header-free, `fast_math = false`, `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`.

#include "common.cuh"

// Grid: (mt_cnt, n_b256, 1), Block: (128, 1, 1) -> 4 warps = q in 0..3, lane in 0..31
extern "C" __global__ __launch_bounds__(128, 8)
void repack_q2_tiles_u32(
    const u32* __restrict__ in_row_major,
    uint4*     __restrict__ out_tiles,
    u32 m_orig,
    u32 k_dim
) {
    const u32 mt = blockIdx.x;
    const u32 b = blockIdx.y;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;
    const u32 n_b256 = k_dim >> 8u;
    if (mt >= mt_cnt || b >= n_b256) return;

    const u32 q = threadIdx.x >> 5u;    // 0..3
    const u32 lane = threadIdx.x & 31u; // 0..31
    const u32 row = mt * 32u + lane;
    const size_t tile_idx = (size_t)mt * n_b256 + b;

    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < m_orig) {
        const size_t n_words = (size_t)(k_dim >> 4u);
        const size_t base = (size_t)row * n_words + ((size_t)b << 4u) + ((size_t)q << 2u);
        v.x = in_row_major[base + 0u];
        v.y = in_row_major[base + 1u];
        v.z = in_row_major[base + 2u];
        v.w = in_row_major[base + 3u];
    }
    out_tiles[tile_idx * 128u + q * 32u + lane] = v;
}

// Grid: (mt_cnt, n_b256, 1), Block: (256, 1, 1) -> 8 warps = c in 0..7, lane in 0..31
extern "C" __global__ __launch_bounds__(256, 4)
void repack_q4_tiles_u32(
    const u32* __restrict__ in_row_major,
    uint4*     __restrict__ out_tiles,
    u32 m_orig,
    u32 k_dim
) {
    const u32 mt = blockIdx.x;
    const u32 b = blockIdx.y;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;
    const u32 n_b256 = k_dim >> 8u;
    if (mt >= mt_cnt || b >= n_b256) return;

    const u32 c = threadIdx.x >> 5u;    // 0..7
    const u32 lane = threadIdx.x & 31u; // 0..31
    const u32 row = mt * 32u + lane;
    const size_t tile_idx = (size_t)mt * n_b256 + b;

    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < m_orig) {
        const size_t n_words = (size_t)(k_dim >> 3u);
        const size_t base = (size_t)row * n_words + ((size_t)b << 5u) + ((size_t)c << 2u);
        v.x = in_row_major[base + 0u];
        v.y = in_row_major[base + 1u];
        v.z = in_row_major[base + 2u];
        v.w = in_row_major[base + 3u];
    }
    out_tiles[tile_idx * 256u + c * 32u + lane] = v;
}

// Grid: (mt_cnt, (n_b256 + 7) / 8, 1), Block: (256, 1, 1) -> 8 warps = 8 blocks per CTA
extern "C" __global__ __launch_bounds__(256, 4)
void repack_q4_scales_u16(
    const u16* __restrict__ in_row_major,
    u16*       __restrict__ out_tiled,
    u32 m_orig,
    u32 k_dim
) {
    const u32 mt = blockIdx.x;
    const u32 mt_cnt = (m_orig + 31u) >> 5u;
    const u32 n_b256 = k_dim >> 8u;
    const u32 wid = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 b = blockIdx.y * 8u + wid;
    if (mt >= mt_cnt || b >= n_b256) return;

    const u32 row = mt * 32u + lane;
    const size_t ti = (size_t)mt * n_b256 + b;
    out_tiled[ti * 32u + lane] = (row < m_orig) ? in_row_major[(size_t)row * n_b256 + b] : (u16)0u;
}
