// Orbiq Engine — Header-Free CUDA Tensor Core / MMA Primitives (`cuda/mma.cuh`)
//
// Strict invariants:
//   - Zero CUDA Toolkit headers (#include "common.cuh" only)
//   - Works universally on sm_75..sm_90+ (`mma.sync.aligned.m16n8k8` + `ldmatrix`)
//   - Optional sm_80+ `mma.sync.aligned.m16n8k16` guarded behind `__CUDA_ARCH__ >= 800`
//   - All kernels remain `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0` (`loc = 0 B`)

#ifndef ORBIQ_CUDA_MMA_CUH
#define ORBIQ_CUDA_MMA_CUH

#include "common.cuh"

__device__ __forceinline__ u32 cvta_to_shared_u32(const void* ptr) {
    u32 addr;
    asm("{ .reg .u64 u64a; cvta.to.shared.u64 u64a, %1; cvt.u32.u64 %0, u64a; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void ldmatrix_x1(u32& r0, u32 smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(r0) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, u32 smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Bit-exact fast byte->FP16 converters using FP16 exponent=25 (`1024.0f = 0x6400`).
// Converts 4 packed uint8 (`0..255`) or int8 (`-128..127`) bytes into two `half2` registers.
__device__ __forceinline__ void u8x4_to_h2_pair(u32 w, u32& h01, u32& h23) {
    const u32 lo_b = prmt_b32(w, 0x00000064u, 0x4140u);
    const u32 hi_b = prmt_b32(w, 0x00000064u, 0x4342u);
    const u32 bias = 0xE400E400u; // -1024.0f
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(lo_b), "r"(bias));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(hi_b), "r"(bias));
}

__device__ __forceinline__ void i8x4_to_h2_pair(u32 w, u32& h01, u32& h23) {
    const u32 u    = w ^ 0x80808080u;
    const u32 lo_b = prmt_b32(u, 0x00000064u, 0x4140u);
    const u32 hi_b = prmt_b32(u, 0x00000064u, 0x4342u);
    const u32 bias = 0xE480E480u; // -1152.0f = -(1024 + 128)
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(lo_b), "r"(bias));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(hi_b), "r"(bias));
}

#endif // ORBIQ_CUDA_MMA_CUH
