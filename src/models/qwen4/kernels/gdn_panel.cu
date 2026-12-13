#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace {
// 16 logical rows x 256 columns. Keep every GGUF bit. Place corresponding
// fragments from both halves of a tile next to each other for IMMA loads.
struct alignas(16) GdnPanel {
    uint4 lo[4][32];
    uint4 hi[32];
    uint4 scale[16];
};
static_assert(sizeof(GdnPanel) == 16 * 176);

__global__ void pack_gdn_panel(const uint32_t* __restrict__ weights,
                               const int32_t* __restrict__ map, GdnPanel* __restrict__ panels) {
    const int panel = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int j = lane & 3;
    const int logical = (panel >> 3) * 16 + (lane >> 2);
    const auto row = [&](int i) {
        const int physical = map ? map[i] : i;
        return weights + (physical * 8 + (panel & 7)) * 44;
    };
    const auto* a = row(logical);
    const auto* b = row(logical + 8);
    const auto fragment = [&](int offset) {
        const int i = offset + j;
        return make_uint4(a[i], b[i], a[i + 4], b[i + 4]);
    };
    auto& dst = panels[panel];
    if (!j) {
        dst.scale[lane >> 2] = *reinterpret_cast<const uint4*>(a);
        dst.scale[(lane >> 2) + 8] = *reinterpret_cast<const uint4*>(b);
    }
    dst.hi[lane] = fragment(4);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst.lo[i][lane] = fragment(12 + 8 * i);
}

__device__ __forceinline__ float2 gdn_scales(uint4 words, float2 dm, int sb) {
    const int shift = (sb & 3) * 8;
    const uint32_t y = words.y >> shift, z = words.z >> shift, w = words.w >> shift;
    const uint32_t s = sb < 4 ? (y & 63) : (w & 15) | ((y >> 2) & 48);
    const uint32_t m = sb < 4 ? (z & 63) : ((w >> 4) & 15) | ((z >> 2) & 48);
    return make_float2(dm.x * float(s), dm.y * float(m));
}

// Strided uses the original split and FP32 sum order. Contiguous lets a
// warp keep an entire superblock's headers and high bits in registers.
template<bool Strided>
__global__ void __launch_bounds__(256, 3)
gdn_project_kernel(const GdnPanel* __restrict__ panels, const uint32_t* __restrict__ x,
                   const float2* __restrict__ xd, __nv_bfloat16* __restrict__ out) {
    __shared__ float red[8][8][17];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, j = lane & 3;
    float sum[4] = {};
#pragma unroll
    for (int step = 0; step < (Strided ? 4 : 1); ++step) {
        const int blk = Strided ? 2 * step + (warp >> 2) : warp;
        const auto& tile = panels[blockIdx.x * 8 + blk];
        const uint4 a = tile.scale[r], b = tile.scale[r + 8];
        const auto da = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
        const auto db = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
        const uint4 hi = tile.hi[lane];
#pragma unroll
        for (int i = 0; i < (Strided ? 1 : 4); ++i) {
            const int group = Strided ? (warp & 3) : i;
            const uint4 lo = tile.lo[group][lane];
#pragma unroll
            for (int shift = 0; shift < 2; ++shift) {
                const int sb = group * 2 + shift;
                const int k = blk * 8 + sb;
                const auto unpack = [&](uint32_t l, uint32_t h) {
                    return ((l >> (4 * shift)) & 0x0f0f0f0fu) | (((h >> sb) << 4) & 0x10101010u);
                };
                const int off = (r * 64 + k) * 8 + j;
                int v[4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                             : "r"(unpack(lo.x, hi.x)), "r"(unpack(lo.y, hi.y)),
                               "r"(unpack(lo.z, hi.z)), "r"(unpack(lo.w, hi.w)),
                               "r"(x[off]), "r"(x[off + 4]), "r"(0));
                const float2 scales[2] = {gdn_scales(a, da, sb), gdn_scales(b, db, sb)};
                const float2 dx[2] = {xd[(2 * j) * 64 + k], xd[(2 * j + 1) * 64 + k]};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 s = scales[e >> 1], d = dx[e & 1];
                    sum[e] = fmaf(s.x * d.x, float(v[e]), fmaf(-s.y, d.y, sum[e]));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][2 * j + (i & 1)][r + 8 * (i >> 1)] = sum[i];
    __syncthreads();
    if (tid >= 128) return;
    const int token = tid >> 4, row = tid & 15;
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += red[i][token][row];
    out[(token * gridDim.x + blockIdx.x) * 16 + row] = __float2bfloat16(total);
}
} // namespace

void pack_gdn(const weights::Dense& w, void* dst, cudaStream_t stream) {
    pack_gdn_panel<<<w.rows / 8,128,0,stream>>>(static_cast<const uint32_t*>(w.data),
                                               w.row_map, static_cast<GdnPanel*>(dst));
    CUDA_CHECK(cudaGetLastError());
}

void project_gdn(const void* ptr, int rows, const int32_t* x, const float* ds,
                 __nv_bfloat16* y, bool strided, cudaStream_t stream) {
    const auto launch = [&](auto mode) {
        gdn_project_kernel<decltype(mode)::value><<<rows / 16,256,0,stream>>>(
            static_cast<const GdnPanel*>(ptr), reinterpret_cast<const uint32_t*>(x),
            reinterpret_cast<const float2*>(ds), y);
    };
    if (strided) launch(std::true_type{});
    else launch(std::false_type{});
    CUDA_CHECK(cudaGetLastError());
}
} // namespace seppia::models::qwen4::kernels_q4
