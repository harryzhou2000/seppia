#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "block_gemm_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using weights::DenseFormat;
using weights::DenseLayout;

constexpr int k_tn = 128;
constexpr int k_nt = 256;

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

// XOR spreads 8 consecutive 64B or 128B rows across distinct SMEM banks for ldmatrix_x4.
__device__ __forceinline__ uint32_t swizzle_64(int row, int chunk) {
    return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ uint32_t swizzle_128(int row, int chunk) {
    return static_cast<uint32_t>(row * 128 + ((chunk ^ (row & 7)) << 4));
}

__device__ __forceinline__ void cp_async16_z(uint32_t smem_dst, const void* gmem_src,
                                             int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async8_z(uint32_t smem_dst, const void* gmem_src,
                                            int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async4_z_u32(uint32_t smem_dst, const void* gmem_src,
                                                int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

#if SEPPIA_HAS_SM120_FAMILY
template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k32_mxfp8(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1, uint32_t sfa,
                                                   uint32_t sfb) {
    static_assert(kBidA >= 0 && kBidA <= 3 && (kTidA == 0 || kTidA == 1));
    static_assert(kBidB >= 0 && kBidB <= 3 && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}

template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1, uint32_t sfa,
                                                   uint32_t sfb) {
    static_assert(kBidA == 0 && (kTidA == 0 || kTidA == 1));
    static_assert(kBidB == 0 && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}
#endif

__global__ void __launch_bounds__(256)
quantize_mxfp8_bf16_kernel(const uint16_t* __restrict__ x_bf16, int rows, int cols,
                           uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                           uint32_t* __restrict__ done_cnt, int m_tiles) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub = tid & 3;
    const int n_blks = cols >> 5;
    const int kb = static_cast<int>(blockIdx.y) * 64 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (done_cnt != nullptr && blockIdx.y == 0 && tid == 0 && r < m_tiles) done_cnt[r] = 0u;
    pdl_wait();
    if (r >= rows || kb >= n_blks) {
        pdl_trigger();
        return;
    }

    const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                             static_cast<std::size_t>(kb) * 32u + static_cast<std::size_t>(sub) * 8u;
    const uint4 raw = pdl_load_gpu_relaxed_u4(x_bf16 + base);
    float v[8];
    unpack_bf16x8(raw, v);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = isfinite(v[i]) ? v[i] : 0.0f;
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const unsigned group_mask = 0xFu << ((tid & 31) & ~3);
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 2));

    uint8_t ue8m0 = 0x7Fu;
    float inv = 0.0f;
    fp8x::amax_to_ue8m0(amax, ue8m0, inv);

    const uint32_t p0 = fp8x::f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    const uint32_t p1 = fp8x::f32x4_to_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    *reinterpret_cast<uint2*>(out_codes + base) = make_uint2(p0, p1);
    if (sub == 0) {
        out_scales[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) + kb] = ue8m0;
    }
    pdl_trigger();
}

template <int k_tm>
struct Mxfp8GemmCfg {
    static constexpr int k_bk = 128;
    static constexpr int k_stages = k_tm <= 32 ? 3 : 2;
    static constexpr int k_min_blocks = 1;
    static constexpr int k_warp_m = k_tm / 2;
    static constexpr int k_mt = k_warp_m / 16;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_bk;
    static constexpr int k_w_sc_bytes = k_tn * 4;
    static constexpr int k_a_sc_bytes = k_tm * 4;
    static constexpr int k_off_w = k_a_bytes;
    static constexpr int k_off_w_sc = k_off_w + k_w_bytes;
    static constexpr int k_off_a_sc = k_off_w_sc + k_w_sc_bytes;
    static constexpr int k_stage_bytes = ((k_off_a_sc + k_a_sc_bytes + 255) / 256) * 256;
    static constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert(k_smem_bytes <= 81920);
    static_assert(k_tm * 136 * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
};

template <int k_tm>
struct Nvfp4GemmCfg {
    static constexpr int k_bk = 128;
    static constexpr int k_stages = k_tm <= 32 ? 3 : 4;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_warp_m = k_tm / 2;
    static constexpr int k_mt = k_warp_m / 16;
    static constexpr int k_a_bytes = k_tm * (k_bk / 2);
    static constexpr int k_w_bytes = k_tn * (k_bk / 2);
    static constexpr int k_w_sc_bytes = k_tn * (k_bk / 16);
    static constexpr int k_a_sc_bytes = k_tm * (k_bk / 16);
    static constexpr int k_off_w = k_a_bytes;
    static constexpr int k_off_w_sc = k_off_w + k_w_bytes;
    static constexpr int k_off_a_sc = k_off_w_sc + k_w_sc_bytes;
    static constexpr int k_stage_bytes = k_off_a_sc + k_a_sc_bytes;
    static constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert((k_stage_bytes % 256) == 0);
    static_assert(k_smem_bytes <= 81920);
    static_assert(k_tm * 136 * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
};

struct BlockGemmArgs {
    const uint8_t* w_codes = nullptr;
    const void* w_scales = nullptr;
    const uint8_t* a_codes = nullptr;
    const uint8_t* a_scales = nullptr;
    const float* a_factors = nullptr;
    uint16_t* out_bf16 = nullptr;
    uint32_t* done_cnt = nullptr;
    float global_scale = 1.0f;
    int m = 0;
    int n = 0;
    int k = 0;
    DenseEpilogue epi = {};
};

template <int k_bid, int k_tid_a>
__device__ __forceinline__ void mma_mxfp8_row_x4(float (&row_acc)[4][4], const uint32_t (&a)[4],
                                                 const uint32_t (&b0)[4], const uint32_t (&b1)[4],
                                                 uint32_t sfa, uint32_t sfb) {
#if SEPPIA_HAS_SM120_FAMILY
    mma_m16n8k32_mxfp8<k_bid, k_tid_a, k_bid, 0>(row_acc[0], a, b0[0], b0[1], sfa, sfb);
    mma_m16n8k32_mxfp8<k_bid, k_tid_a, k_bid, 1>(row_acc[1], a, b0[2], b0[3], sfa, sfb);
    mma_m16n8k32_mxfp8<k_bid, k_tid_a, k_bid, 2>(row_acc[2], a, b1[0], b1[1], sfa, sfb);
    mma_m16n8k32_mxfp8<k_bid, k_tid_a, k_bid, 3>(row_acc[3], a, b1[2], b1[3], sfa, sfb);
#else
    (void)row_acc;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

template <int k_bid, int k_mt>
__device__ __forceinline__ void mxfp8_mma_kstep(uint32_t rd_base, uint32_t w_off0, uint32_t a_off0,
                                                uint32_t off_w, uint32_t sfa0, uint32_t sfa1,
                                                uint32_t sfb, float (&dst_acc)[k_mt][4][4]) {
    const uint32_t k_xor = static_cast<uint32_t>(k_bid << 5);
    const uint32_t w_k = rd_base + off_w + (w_off0 ^ k_xor);
    const uint32_t a_k = rd_base + (a_off0 ^ k_xor);
    uint32_t b0[4];
    uint32_t b1[4];
    ldmatrix_x4(b0, w_k);
    ldmatrix_x4(b1, w_k + 2048u);
    uint32_t a0[4];
    ldmatrix_x4(a0, a_k);
    if constexpr (k_mt == 1) {
        (void)sfa1;
        mma_mxfp8_row_x4<k_bid, 0>(dst_acc[0], a0, b0, b1, sfa0, sfb);
    } else {
        uint32_t a1[4];
        ldmatrix_x4(a1, a_k + 2048u);
        mma_mxfp8_row_x4<k_bid, 0>(dst_acc[0], a0, b0, b1, sfa0, sfb);
        ldmatrix_x4(a0, a_k + 4096u);
        mma_mxfp8_row_x4<k_bid, 1>(dst_acc[1], a1, b0, b1, sfa0, sfb);
        ldmatrix_x4(a1, a_k + 6144u);
        mma_mxfp8_row_x4<k_bid, 0>(dst_acc[2], a0, b0, b1, sfa1, sfb);
        mma_mxfp8_row_x4<k_bid, 1>(dst_acc[3], a1, b0, b1, sfa1, sfb);
    }
}

template <int k_tid_a>
__device__ __forceinline__ void mma_nvfp4_row_x4(float (&row_acc)[4][4], const uint32_t (&a)[4],
                                                 const uint32_t (&b0)[4], const uint32_t (&b1)[4],
                                                 uint32_t sfa, uint32_t sfb) {
#if SEPPIA_HAS_SM120_FAMILY
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 0>(row_acc[0], a, b0[0], b0[1], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 1>(row_acc[1], a, b0[2], b0[3], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 2>(row_acc[2], a, b1[0], b1[1], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 3>(row_acc[3], a, b1[2], b1[3], sfa, sfb);
#else
    (void)row_acc;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t add_bf16x2_f32(uint32_t a, uint32_t b) {
    return pack_bf16x2(bf16_lo_to_f32(a) + bf16_lo_to_f32(b),
                       bf16_hi_to_f32(a) + bf16_hi_to_f32(b));
}

template <int k_tm, int k_mt, DenseEpilogueKind k_epi>
__device__ __forceinline__ void store_dense_epilogue(
    unsigned char* smem, const float (&acc)[k_mt][4][4], int m0, int n0, int m_total, int n_total,
    int tid, int warp_m, int warp_n, int lane, const float* row_scales, const float* col_scales,
    float scalar_scale, float act_clamp, uint16_t* out_bf16) {
    constexpr int k_epi_stride = 136;
    auto* epi = reinterpret_cast<uint16_t*>(smem);
    const int g_id = lane >> 2;
    const int c = lane & 3;
    const int m_base = warp_m * (k_tm / 2);
    const int n_base = warp_n * 32;
    const int m_lim = min(k_tm, m_total - m0);
    const int n_lim = min(k_tn, n_total - n0);

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r_loc = m_base + mt * 16 + g_id + half * 8;
            if (r_loc >= m_lim) continue;
            const float rs =
                (row_scales != nullptr ? pdl_load_gpu_relaxed_f32(row_scales + m0 + r_loc) : 1.0f) *
                scalar_scale;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cl = n_base + nt * 8 + c * 2;
                float c0 = acc[mt][nt][2 * half] * rs;
                float c1 = acc[mt][nt][2 * half + 1] * rs;
                if (col_scales != nullptr) {
                    const float cs0 = (cl < n_lim) ? ld_ro_weight_f32(col_scales + n0 + cl) : 0.0f;
                    const float cs1 =
                        (cl + 1 < n_lim) ? ld_ro_weight_f32(col_scales + n0 + cl + 1) : 0.0f;
                    c0 *= cs0;
                    c1 *= cs1;
                }
                if constexpr (k_epi == DenseEpilogueKind::squared_relu_tanh) {
                    c0 = squared_relu_tanh_act(c0, act_clamp);
                    c1 = squared_relu_tanh_act(c1, act_clamp);
                } else {
                    (void)act_clamp;
                }
                *reinterpret_cast<uint32_t*>(epi + r_loc * k_epi_stride + cl) = pack_bf16x2(c0, c1);
            }
        }
    }
    __syncthreads();
    if (n_lim == k_tn && (n_total & 7) == 0 && (reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u) {
        const int c8 = (tid & 15) * 8;
        for (int r = tid >> 4; r < m_lim; r += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * k_epi_stride + c8);
            auto* dst = reinterpret_cast<uint4*>(
                out_bf16 +
                static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(n_total) + n0 + c8);
            if constexpr (k_epi == DenseEpilogueKind::add_residual) {
                const uint4 cur = *dst;
                *dst = make_uint4(add_bf16x2_f32(cur.x, v.x), add_bf16x2_f32(cur.y, v.y),
                                  add_bf16x2_f32(cur.z, v.z), add_bf16x2_f32(cur.w, v.w));
            } else {
                *dst = v;
            }
        }
    } else {
        for (int idx = tid; idx < m_lim * n_lim; idx += k_nt) {
            const int r = idx / n_lim;
            const int cl = idx - r * n_lim;
            const std::size_t off =
                static_cast<std::size_t>(m0 + r) * static_cast<std::size_t>(n_total) + n0 + cl;
            const uint16_t v = epi[r * k_epi_stride + cl];
            if constexpr (k_epi == DenseEpilogueKind::add_residual) {
                out_bf16[off] =
                    f32_to_bf16_bits(bf16_bits_to_f32(out_bf16[off]) + bf16_bits_to_f32(v));
            } else {
                out_bf16[off] = v;
            }
        }
    }
}

template <DenseFormat k_fmt, int k_tm, DenseEpilogueKind k_epi>
__global__ void __launch_bounds__(k_nt, Mxfp8GemmCfg<k_tm>::k_min_blocks)
block_gemm_mxfp8_120a_kernel(const BlockGemmArgs g) {
    using C = Mxfp8GemmCfg<k_tm>;
    const int n0 = static_cast<int>(blockIdx.x) * k_tn;
    const int m0 = static_cast<int>(blockIdx.y) * k_tm;
    if (m0 >= g.m || n0 >= g.n) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int m_lim = min(k_tm, g.m - m0);
    const int n_lim = min(k_tn, g.n - n0);
    const int n_ks = g.k / C::k_bk;
    const int sc_cols = g.k >> 5;
    const int n_k128 = g.k >> 7;

    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t smem_base = smem_addr(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int g_id = lane >> 2;
    const int c = lane & 3;

    const int r_ld = tid >> 3;
    const int ch_ld = tid & 7;
    const uint32_t dst0 = swizzle_128(r_ld, ch_ld);

    auto load_w_stage = [&](int ks, uint32_t stage_off) {
        const uint32_t base = smem_base + stage_off;
        const std::size_t k_off = static_cast<std::size_t>(ks) * C::k_bk +
                                  static_cast<std::size_t>(ch_ld) * 16u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r_ld + i * 32;
            const int w_valid = r < n_lim ? 16 : 0;
            const int wr = r < n_lim ? (n0 + r) : n0;
            cp_async16_z(base + C::k_off_w + dst0 + static_cast<uint32_t>(i * 4096),
                         g.w_codes + static_cast<std::size_t>(wr) * static_cast<std::size_t>(g.k) +
                             k_off,
                         w_valid);
        }
        if (tid < k_tn) {
            if constexpr (k_fmt == DenseFormat::mxfp8) {
                const int wr = tid < n_lim ? (n0 + tid) : n0;
                const uint8_t* sp = static_cast<const uint8_t*>(g.w_scales) +
                                    static_cast<std::size_t>(wr) * static_cast<std::size_t>(sc_cols) +
                                    ks * 4;
                cp_async4_z_u32(base + C::k_off_w_sc + static_cast<uint32_t>(tid * 4), sp,
                                tid < n_lim ? 4 : 0);
            } else if constexpr (k_fmt == DenseFormat::mxfp8_block32) {
                const int wr = tid < n_lim ? ((n0 + tid) >> 5) : (n0 >> 5);
                const uint8_t* sp = static_cast<const uint8_t*>(g.w_scales) +
                                    static_cast<std::size_t>(wr) * static_cast<std::size_t>(sc_cols) +
                                    ks * 4;
                cp_async4_z_u32(base + C::k_off_w_sc + static_cast<uint32_t>(tid * 4), sp,
                                tid < n_lim ? 4 : 0);
            }
        }
    };
    auto load_a_stage = [&](int ks, uint32_t stage_off) {
        const uint32_t base = smem_base + stage_off;
        const std::size_t k_off = static_cast<std::size_t>(ks) * C::k_bk +
                                  static_cast<std::size_t>(ch_ld) * 16u;
        constexpr int k_a_iters = k_tm / 32;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int r = r_ld + i * 32;
            const int a_valid = r < m_lim ? 16 : 0;
            const int ar = r < m_lim ? (m0 + r) : m0;
            cp_async16_z(base + dst0 + static_cast<uint32_t>(i * 4096),
                         g.a_codes + static_cast<std::size_t>(ar) * static_cast<std::size_t>(g.k) +
                             k_off,
                         a_valid);
        }
        if (tid >= k_tn && tid < k_tn + k_tm) {
            const int r = tid - k_tn;
            const int ar = r < m_lim ? (m0 + r) : m0;
            const uint8_t* sp = g.a_scales +
                                static_cast<std::size_t>(ar) * static_cast<std::size_t>(sc_cols) +
                                ks * 4;
            cp_async4_z_u32(base + C::k_off_a_sc + static_cast<uint32_t>(r * 4), sp,
                            r < m_lim ? 4 : 0);
        }
    };
    auto load_stage = [&](int ks, uint32_t stage_off) {
        load_w_stage(ks, stage_off);
        load_a_stage(ks, stage_off);
    };

    if (0 < n_ks) load_w_stage(0, 0u);
    pdl_wait();
    pdl_trigger();
    if (0 < n_ks) load_a_stage(0, 0u);
    cp_async_commit();
#pragma unroll
    for (int s = 1; s < C::k_stages - 1; ++s) {
        if (s < n_ks) load_stage(s, static_cast<uint32_t>(s * C::k_stage_bytes));
        cp_async_commit();
    }

    const uint32_t a_off0 = swizzle_128(warp_m * C::k_warp_m + (lane & 15), lane >> 4);
    const int mat = lane >> 3;
    const int w_row_ld = warp_n * 32 + (mat >> 1) * 8 + (lane & 7);
    const uint32_t w_off0 = swizzle_128(w_row_ld, mat & 1);
    const uint32_t w_sc_off = static_cast<uint32_t>((warp_n * 32 + c * 8 + g_id) * 4);
    const uint32_t a_sc_off0 =
        k_tm == 32
            ? static_cast<uint32_t>((warp_m * 16 + (c & 1) * 8 + g_id) * 4)
            : static_cast<uint32_t>((warp_m * 64 + (c >> 1) * 16 + (c & 1) * 8 + g_id) * 4);

    float acc[C::k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const bool warp_active = (warp_m * C::k_warp_m) < m_lim;
    uint32_t rd_off = 0u;
    uint32_t wr_off = static_cast<uint32_t>((C::k_stages - 1) * C::k_stage_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        cp_async_wait<C::k_stages - 2>();
        __syncthreads();
        if (ks + (C::k_stages - 1) < n_ks) {
            load_stage(ks + (C::k_stages - 1), wr_off);
            wr_off = ring_step(wr_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
        }
        cp_async_commit();

        if (warp_active) {
            const uint32_t rd_base = smem_base + rd_off;
            const unsigned char* rd_ptr = smem + rd_off;
            const uint32_t sfb =
                (k_fmt == DenseFormat::mxfp8 || k_fmt == DenseFormat::mxfp8_block32)
                    ? *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_w_sc + w_sc_off)
                    : 0x7F7F7F7Fu;
            const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_a_sc + a_sc_off0);
            const uint32_t sfa1 =
                (C::k_mt == 4)
                    ? *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_a_sc + a_sc_off0 + 128u)
                    : 0u;

            float blk_acc[C::k_mt][4][4];
            if constexpr (k_fmt == DenseFormat::fp8_block) {
#pragma unroll
                for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        blk_acc[mt][nt][0] = blk_acc[mt][nt][1] = blk_acc[mt][nt][2] =
                            blk_acc[mt][nt][3] = 0.0f;
                    }
                }
            }
            if constexpr (k_fmt == DenseFormat::fp8_block) {
                mxfp8_mma_kstep<0, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            blk_acc);
                mxfp8_mma_kstep<1, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            blk_acc);
                mxfp8_mma_kstep<2, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            blk_acc);
                mxfp8_mma_kstep<3, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            blk_acc);
            } else {
                mxfp8_mma_kstep<0, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            acc);
                mxfp8_mma_kstep<1, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            acc);
                mxfp8_mma_kstep<2, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            acc);
                mxfp8_mma_kstep<3, C::k_mt>(rd_base, w_off0, a_off0, C::k_off_w, sfa0, sfa1, sfb,
                                            acc);
            }

            if constexpr (k_fmt == DenseFormat::fp8_block) {
                const float ws = ld_ro_weight_f32(static_cast<const float*>(g.w_scales) +
                                       static_cast<std::size_t>(n0 >> 7) *
                                           static_cast<std::size_t>(n_k128) +
                                       ks);
#pragma unroll
                for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            acc[mt][nt][q] = fmaf(blk_acc[mt][nt][q], ws, acc[mt][nt][q]);
                        }
                    }
                }
            }
        }
        rd_off = ring_step(rd_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
    }

    cp_async_wait<0>();
    __syncthreads();

    const float* col_scales =
        (k_fmt == DenseFormat::fp8) ? static_cast<const float*>(g.w_scales) : nullptr;
    store_dense_epilogue<k_tm, C::k_mt, k_epi>(smem, acc, m0, n0, g.m, g.n, tid, warp_m, warp_n,
                                               lane, nullptr, col_scales, 1.0f, g.epi.act_clamp,
                                               g.out_bf16);
    if constexpr (k_tm == 128) {
        if (g.done_cnt != nullptr) {
            __syncthreads();
            auto* s_last = reinterpret_cast<uint32_t*>(smem);
            if (tid == 0) {
                s_last[0] = (atomicAdd(g.done_cnt + blockIdx.y, 1u) + 1u == gridDim.x) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last[0] != 0u) {
                const std::size_t row_bytes = static_cast<std::size_t>(g.k);
                l2::discard_range_128b(g.a_codes + static_cast<std::size_t>(m0) * row_bytes,
                                       static_cast<std::size_t>(m_lim) * row_bytes, tid, k_nt);
            }
        }
    }
}

template <int k_tm, DenseEpilogueKind k_epi>
__global__ void __launch_bounds__(k_nt, Nvfp4GemmCfg<k_tm>::k_min_blocks)
block_gemm_nvfp4_120a_kernel(const BlockGemmArgs g) {
    using C = Nvfp4GemmCfg<k_tm>;
    const int n0 = static_cast<int>(blockIdx.x) * k_tn;
    const int m0 = static_cast<int>(blockIdx.y) * k_tm;
    if (m0 >= g.m || n0 >= g.n) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int m_lim = min(k_tm, g.m - m0);
    const int n_lim = min(k_tn, g.n - n0);
    const int n_ks = g.k / C::k_bk;
    const int code_row_bytes = g.k >> 1;
    const int scale_row_bytes = g.k >> 4;

    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t smem_base = smem_addr(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int g_id = lane >> 2;
    const int c = lane & 3;

    const int r_ld = tid >> 2;
    const int ch_ld = tid & 3;
    const uint32_t dst0 = swizzle_64(r_ld, ch_ld);

    auto load_w_stage = [&](int ks, uint32_t stage_off) {
        const uint32_t base = smem_base + stage_off;
        const std::size_t k_off = static_cast<std::size_t>(ks) * 64u +
                                  static_cast<std::size_t>(ch_ld) * 16u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r_ld + i * 64;
            const int wr = r < n_lim ? (n0 + r) : n0;
            cp_async16_z(base + C::k_off_w + dst0 + static_cast<uint32_t>(i * 4096),
                         g.w_codes +
                             static_cast<std::size_t>(wr) * static_cast<std::size_t>(code_row_bytes) +
                             k_off,
                         r < n_lim ? 16 : 0);
        }
        if (tid < k_tn) {
            const int wr = tid < n_lim ? (n0 + tid) : n0;
            const uint8_t* sp = static_cast<const uint8_t*>(g.w_scales) +
                                static_cast<std::size_t>(wr) *
                                    static_cast<std::size_t>(scale_row_bytes) +
                                ks * 8;
            cp_async8_z(base + C::k_off_w_sc + static_cast<uint32_t>(tid * 8), sp,
                        tid < n_lim ? 8 : 0);
        }
    };
    auto load_a_stage = [&](int ks, uint32_t stage_off) {
        const uint32_t base = smem_base + stage_off;
        const std::size_t k_off = static_cast<std::size_t>(ks) * 64u +
                                  static_cast<std::size_t>(ch_ld) * 16u;
        if constexpr (k_tm == 32) {
            if (tid < 128) {
                const int ar = r_ld < m_lim ? (m0 + r_ld) : m0;
                cp_async16_z(
                    base + dst0,
                    g.a_codes +
                        static_cast<std::size_t>(ar) * static_cast<std::size_t>(code_row_bytes) +
                        k_off,
                    r_ld < m_lim ? 16 : 0);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = r_ld + i * 64;
                const int ar = r < m_lim ? (m0 + r) : m0;
                cp_async16_z(
                    base + dst0 + static_cast<uint32_t>(i * 4096),
                    g.a_codes +
                        static_cast<std::size_t>(ar) * static_cast<std::size_t>(code_row_bytes) +
                        k_off,
                    r < m_lim ? 16 : 0);
            }
        }
        if (tid >= k_tn && tid < k_tn + k_tm) {
            const int r = tid - k_tn;
            const int ar = r < m_lim ? (m0 + r) : m0;
            const uint8_t* sp = g.a_scales +
                                static_cast<std::size_t>(ar) *
                                    static_cast<std::size_t>(scale_row_bytes) +
                                ks * 8;
            cp_async8_z(base + C::k_off_a_sc + static_cast<uint32_t>(r * 8), sp,
                        r < m_lim ? 8 : 0);
        }
    };
    auto load_stage = [&](int ks, uint32_t stage_off) {
        load_w_stage(ks, stage_off);
        load_a_stage(ks, stage_off);
    };

    if (0 < n_ks) load_w_stage(0, 0u);
    pdl_wait();
    pdl_trigger();
    if (0 < n_ks) load_a_stage(0, 0u);
    cp_async_commit();
#pragma unroll
    for (int s = 1; s < C::k_stages - 1; ++s) {
        if (s < n_ks) load_stage(s, static_cast<uint32_t>(s * C::k_stage_bytes));
        cp_async_commit();
    }

    const uint32_t a_off0 = swizzle_64(warp_m * C::k_warp_m + (lane & 15), lane >> 4);
    const int mat = lane >> 3;
    const int w_row_ld = warp_n * 32 + (mat >> 1) * 8 + (lane & 7);
    const uint32_t w_off0 = swizzle_64(w_row_ld, mat & 1);
    const uint32_t w_sc_off = static_cast<uint32_t>((warp_n * 32 + c * 8 + g_id) * 8);
    const uint32_t a_sc_off0 =
        k_tm == 32
            ? static_cast<uint32_t>((warp_m * 16 + (c & 1) * 8 + g_id) * 8)
            : static_cast<uint32_t>((warp_m * 64 + (c >> 1) * 16 + (c & 1) * 8 + g_id) * 8);

    float acc[C::k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const bool warp_active = (warp_m * C::k_warp_m) < m_lim;
    uint32_t rd_off = 0u;
    uint32_t wr_off = static_cast<uint32_t>((C::k_stages - 1) * C::k_stage_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        cp_async_wait<C::k_stages - 2>();
        __syncthreads();
        if (ks + (C::k_stages - 1) < n_ks) {
            load_stage(ks + (C::k_stages - 1), wr_off);
            wr_off = ring_step(wr_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
        }
        cp_async_commit();

        if (warp_active) {
            const uint32_t rd_base = smem_base + rd_off;
            const unsigned char* rd_ptr = smem + rd_off;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint32_t k_xor = static_cast<uint32_t>(kk << 5);
                const uint32_t w_k = rd_base + C::k_off_w + (w_off0 ^ k_xor);
                const uint32_t a_k = rd_base + (a_off0 ^ k_xor);
                const uint32_t sfb_k =
                    *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_w_sc + w_sc_off + kk * 4);
                const uint32_t sfa0_k =
                    *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_a_sc + a_sc_off0 + kk * 4);

                uint32_t b0[4];
                uint32_t b1[4];
                ldmatrix_x4(b0, w_k);
                ldmatrix_x4(b1, w_k + 1024u);

                uint32_t a0[4];
                ldmatrix_x4(a0, a_k);
                if constexpr (C::k_mt == 1) {
                    mma_nvfp4_row_x4<0>(acc[0], a0, b0, b1, sfa0_k, sfb_k);
                } else {
                    const uint32_t sfa1_k = *reinterpret_cast<const uint32_t*>(
                        rd_ptr + C::k_off_a_sc + a_sc_off0 + 256u + kk * 4);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, a_k + 1024u);
                    mma_nvfp4_row_x4<0>(acc[0], a0, b0, b1, sfa0_k, sfb_k);
                    ldmatrix_x4(a0, a_k + 2048u);
                    mma_nvfp4_row_x4<1>(acc[1], a1, b0, b1, sfa0_k, sfb_k);
                    ldmatrix_x4(a1, a_k + 3072u);
                    mma_nvfp4_row_x4<0>(acc[2], a0, b0, b1, sfa1_k, sfb_k);
                    mma_nvfp4_row_x4<1>(acc[3], a1, b0, b1, sfa1_k, sfb_k);
                }
            }
        }
        rd_off = ring_step(rd_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
    }

    cp_async_wait<0>();
    __syncthreads();

    store_dense_epilogue<k_tm, C::k_mt, k_epi>(smem, acc, m0, n0, g.m, g.n, tid, warp_m, warp_n,
                                               lane, g.a_factors, nullptr, g.global_scale,
                                               g.epi.act_clamp, g.out_bf16);
    if constexpr (k_tm == 128) {
        if (g.done_cnt != nullptr) {
            __syncthreads();
            auto* s_last = reinterpret_cast<uint32_t*>(smem);
            if (tid == 0) {
                s_last[0] = (atomicAdd(g.done_cnt + blockIdx.y, 1u) + 1u == gridDim.x) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last[0] != 0u) {
                const std::size_t row_bytes = static_cast<std::size_t>(g.k >> 1);
                l2::discard_range_128b(g.a_codes + static_cast<std::size_t>(m0) * row_bytes,
                                       static_cast<std::size_t>(m_lim) * row_bytes, tid, k_nt);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
quantize_nvfp4_pt_kernel(const uint16_t* __restrict__ x, int rows, int n_blks, int ht,
                         uint2* __restrict__ out_codes_pt, uint32_t* __restrict__ out_scales_pt,
                         float* __restrict__ out_factors) {
    __shared__ float sm[8];
    const int r = static_cast<int>(blockIdx.x);
    const int h = r >> 3;
    const int g_id = r & 7;
    const int grp = h >> 2;
    const int h_sub = h & 3;
    const int sfb_groups = (ht + 3) >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid & 3;
    const int quad_base = (tid & 31) & ~3;
    const unsigned quad_mask = 0xFu << quad_base;

    pdl_wait();
    if (r >= rows) {
        for (int blk = tid; blk < n_blks; blk += 256) {
            const int ks = blk >> 2;
            out_codes_pt[(ks * ht + h) * 32 + g_id * 4 + sub] = make_uint2(0u, 0u);
            if (sub == 0) {
                out_scales_pt[(ks * sfb_groups + grp) * 32 + g_id * 4 + h_sub] = 0u;
            }
        }
        pdl_trigger();
        return;
    }

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks * 16));
    float local_amax = 0.0f;
    uint4 v0_cached = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1_cached = make_uint4(0u, 0u, 0u, 0u);
    float blk_amax_cached = 0.0f;
    if (n_blks <= 256) {
        if (tid < n_blks) {
            v0_cached = pdl_load_gpu_relaxed_u4(xr + 2 * tid);
            v1_cached = pdl_load_gpu_relaxed_u4(xr + 2 * tid + 1);
            blk_amax_cached =
                fmaxf(nvfp4::bf16x8_finite_amax(v0_cached), nvfp4::bf16x8_finite_amax(v1_cached));
            local_amax = blk_amax_cached;
        }
    } else {
        for (int blk = tid; blk < n_blks; blk += 256) {
            const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
            const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
            local_amax = fmaxf(
                local_amax, fmaxf(nvfp4::bf16x8_finite_amax(v0), nvfp4::bf16x8_finite_amax(v1)));
        }
    }
    const float row_amax = block_reduce_max_256(local_amax, sm, 0.0f);
    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    nvfp4::compute_row_factors(row_amax, row_factor, inv_row_factor);
    if (tid == 0) out_factors[r] = row_factor;

    auto emit_pt = [&](int blk, const uint4& v0, const uint4& v1, float blk_amax) {
        uint2 code16 = make_uint2(0u, 0u);
        uint8_t sc = 0u;
        nvfp4::emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, &code16, &sc);
        const uint32_t x0 = __shfl_sync(quad_mask, code16.x, quad_base + (sub >> 1));
        const uint32_t y0 = __shfl_sync(quad_mask, code16.y, quad_base + (sub >> 1));
        const uint32_t x1 = __shfl_sync(quad_mask, code16.x, quad_base + 2 + (sub >> 1));
        const uint32_t y1 = __shfl_sync(quad_mask, code16.y, quad_base + 2 + (sub >> 1));
        const int ks = blk >> 2;
        out_codes_pt[(ks * ht + h) * 32 + g_id * 4 + sub] =
            make_uint2((sub & 1) ? y0 : x0, (sub & 1) ? y1 : x1);
        const uint32_t s0 = __shfl_sync(quad_mask, static_cast<uint32_t>(sc), quad_base + 0);
        const uint32_t s1 = __shfl_sync(quad_mask, static_cast<uint32_t>(sc), quad_base + 1);
        const uint32_t s2 = __shfl_sync(quad_mask, static_cast<uint32_t>(sc), quad_base + 2);
        const uint32_t s3 = __shfl_sync(quad_mask, static_cast<uint32_t>(sc), quad_base + 3);
        if (sub == 0) {
            out_scales_pt[(ks * sfb_groups + grp) * 32 + g_id * 4 + h_sub] =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    };

    if (n_blks <= 256) {
        if (tid < n_blks) emit_pt(tid, v0_cached, v1_cached, blk_amax_cached);
    } else {
        for (int blk = tid; blk < n_blks; blk += 256) {
            const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
            const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
            const float blk_amax =
                fmaxf(nvfp4::bf16x8_finite_amax(v0), nvfp4::bf16x8_finite_amax(v1));
            emit_pt(blk, v0, v1, blk_amax);
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ void transpose_w_u4_to_mma_a(const uint4& v, int c,
                                                        uint32_t (&a)[4]) {
    const uint32_t p0 = (c & 1) ? v.x : v.y;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
    const uint32_t p1 = (c & 1) ? v.z : v.w;
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
    const uint32_t t0 = (c & 1) ? q0 : v.x;
    const uint32_t t1 = (c & 1) ? v.y : q0;
    const uint32_t t2 = (c & 1) ? q1 : v.z;
    const uint32_t t3 = (c & 1) ? v.w : q1;
    const uint32_t r0 = (c & 2) ? t0 : t2;
    const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, r0, 2);
    const uint32_t r1 = (c & 2) ? t1 : t3;
    const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, r1, 2);
    a[0] = (c & 2) ? s0 : t0;
    a[2] = (c & 2) ? s1 : t1;
    a[1] = (c & 2) ? t2 : s0;
    a[3] = (c & 2) ? t3 : s1;
}

template <int k_h, int k_ht>
__device__ __forceinline__ void nvfp4_narrow_mma_h(float (&acc)[k_ht][4], const uint32_t (&a)[4],
                                                   uint32_t sfa, uint32_t sfb,
                                                   const uint2* a_codes_pt, int ks, int lane) {
    if constexpr (k_h < k_ht) {
        const uint2 b = pdl_load_gpu_relaxed_u2(a_codes_pt + (ks * k_ht + k_h) * 32 + lane);
#if SEPPIA_HAS_SM120_FAMILY
        mma_m16n8k64_nvfp4<0, 0, 0, k_h & 3>(acc[k_h], a, b.x, b.y, sfa, sfb);
#else
        (void)acc;
        (void)a;
        (void)sfa;
        (void)sfb;
        (void)b;
#endif
    } else {
        (void)acc;
        (void)a;
        (void)sfa;
        (void)sfb;
        (void)a_codes_pt;
        (void)ks;
        (void)lane;
    }
}

template <int k_ht, DenseEpilogueKind k_epi>
__global__ void __launch_bounds__(128, k_ht <= 4 ? 4 : 2)
block_gemm_nvfp4_narrow_120a_kernel(const BlockGemmArgs g) {
    static_assert(k_ht >= 1 && k_ht <= 8);
    constexpr int k_nt_narrow = 16;
    constexpr int k_kw = 4;
    constexpr int k_sfb_groups = (k_ht + 3) >> 2;
    constexpr bool k_prefetch = (k_ht <= 7);

    const int n0 = static_cast<int>(blockIdx.x) * k_nt_narrow;
    if (n0 >= g.n) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    const int n_lim = min(k_nt_narrow, g.n - n0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int c = lane & 3;
    const int n_k64 = g.k >> 6;
    const std::size_t code_row_bytes = static_cast<std::size_t>(g.k >> 1);
    const std::size_t scale_row_bytes = static_cast<std::size_t>(g.k >> 4);
    const uint64_t evict_pol = l2::policy<l2::Evict::first>();

    const int w_ld_row = n0 + (c >> 1) * 8 + g_id;
    const int w_ld_half = c & 1;
    const bool w_ld_ok = w_ld_row < g.n;
    const uint8_t* w_row_ptr =
        w_ld_ok ? (g.w_codes + static_cast<std::size_t>(w_ld_row) * code_row_bytes +
                   static_cast<std::size_t>(w_ld_half) * 16u)
                : nullptr;

    const int w_sc_row = n0 + c * 8 + g_id;
    const bool w_sc_ok = (c < 2) && (w_sc_row < g.n);
    const uint8_t* w_sc_ptr =
        w_sc_ok ? (static_cast<const uint8_t*>(g.w_scales) +
                   static_cast<std::size_t>(w_sc_row) * scale_row_bytes)
                : nullptr;

    auto load_w_u4 = [&](int ks) -> uint4 {
        if (!w_ld_ok) return make_uint4(0u, 0u, 0u, 0u);
        return l2::ld_stream<l2::Evict::first>(w_row_ptr + static_cast<std::size_t>(ks) * 32u,
                                               evict_pol);
    };
    auto load_w_sc = [&](int ks) -> uint32_t {
        if (!w_sc_ok) return 0u;
        return l2::ld_stream_u32<l2::Evict::first>(w_sc_ptr + static_cast<std::size_t>(ks) * 4u,
                                                   evict_pol);
    };

    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_cur = 0u;
    if (warp < n_k64) {
        w_cur = load_w_u4(warp);
        sfa_cur = load_w_sc(warp);
    }

    pdl_wait();
    pdl_trigger();

    const auto* a_codes_pt = reinterpret_cast<const uint2*>(g.a_codes);
    const auto* a_scales_pt = reinterpret_cast<const uint32_t*>(g.a_scales);

    float acc[k_ht][4];
#pragma unroll
    for (int h = 0; h < k_ht; ++h) {
        acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
    }

#pragma unroll 1
    for (int ks = warp; ks < n_k64; ks += k_kw) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfa_nxt = 0u;
        if constexpr (k_prefetch) {
            if (ks + k_kw < n_k64) {
                w_nxt = load_w_u4(ks + k_kw);
                sfa_nxt = load_w_sc(ks + k_kw);
            }
        } else {
            if (ks > warp) {
                w_cur = load_w_u4(ks);
                sfa_cur = load_w_sc(ks);
            }
        }

        uint32_t a[4];
        transpose_w_u4_to_mma_a(w_cur, c, a);

        const uint32_t sfb0 =
            (c < k_ht) ? pdl_load_gpu_relaxed_u32(a_scales_pt + (ks * k_sfb_groups) * 32 + lane)
                       : 0u;
        uint32_t sfb1 = 0u;
        if constexpr (k_ht > 4) {
            sfb1 = ((4 + c) < k_ht)
                       ? pdl_load_gpu_relaxed_u32(a_scales_pt + (ks * k_sfb_groups + 1) * 32 + lane)
                       : 0u;
        }

        nvfp4_narrow_mma_h<0, k_ht>(acc, a, sfa_cur, sfb0, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<1, k_ht>(acc, a, sfa_cur, sfb0, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<2, k_ht>(acc, a, sfa_cur, sfb0, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<3, k_ht>(acc, a, sfa_cur, sfb0, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<4, k_ht>(acc, a, sfa_cur, sfb1, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<5, k_ht>(acc, a, sfa_cur, sfb1, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<6, k_ht>(acc, a, sfa_cur, sfb1, a_codes_pt, ks, lane);
        nvfp4_narrow_mma_h<7, k_ht>(acc, a, sfa_cur, sfb1, a_codes_pt, ks, lane);

        if constexpr (k_prefetch) {
            w_cur = w_nxt;
            sfa_cur = sfa_nxt;
        }
    }

    __shared__ float s_red[k_kw][k_ht][4][32];
    __shared__ uint16_t s_out[k_ht * 8][k_nt_narrow];

#pragma unroll
    for (int h = 0; h < k_ht; ++h) {
        s_red[warp][h][0][lane] = acc[h][0];
        s_red[warp][h][1][lane] = acc[h][1];
        s_red[warp][h][2][lane] = acc[h][2];
        s_red[warp][h][3][lane] = acc[h][3];
    }
    __syncthreads();

    for (int h = warp; h < k_ht; h += k_kw) {
        float v0 = s_red[0][h][0][lane] + s_red[1][h][0][lane] + s_red[2][h][0][lane] +
                   s_red[3][h][0][lane];
        float v1 = s_red[0][h][1][lane] + s_red[1][h][1][lane] + s_red[2][h][1][lane] +
                   s_red[3][h][1][lane];
        float v2 = s_red[0][h][2][lane] + s_red[1][h][2][lane] + s_red[2][h][2][lane] +
                   s_red[3][h][2][lane];
        float v3 = s_red[0][h][3][lane] + s_red[1][h][3][lane] + s_red[2][h][3][lane] +
                   s_red[3][h][3][lane];
        const int t0 = h * 8 + c * 2;
        const int t1 = t0 + 1;
        const float sc0 =
            (t0 < g.m) ? pdl_load_gpu_relaxed_f32(g.a_factors + t0) * g.global_scale : 0.0f;
        const float sc1 =
            (t1 < g.m) ? pdl_load_gpu_relaxed_f32(g.a_factors + t1) * g.global_scale : 0.0f;
        v0 *= sc0;
        v1 *= sc1;
        v2 *= sc0;
        v3 *= sc1;
        if constexpr (k_epi == DenseEpilogueKind::squared_relu_tanh) {
            v0 = squared_relu_tanh_act(v0, g.epi.act_clamp);
            v1 = squared_relu_tanh_act(v1, g.epi.act_clamp);
            v2 = squared_relu_tanh_act(v2, g.epi.act_clamp);
            v3 = squared_relu_tanh_act(v3, g.epi.act_clamp);
        }
        if (t0 < g.m) {
            s_out[t0][g_id] = f32_to_bf16_bits(v0);
            s_out[t0][g_id + 8] = f32_to_bf16_bits(v2);
        }
        if (t1 < g.m) {
            s_out[t1][g_id] = f32_to_bf16_bits(v1);
            s_out[t1][g_id + 8] = f32_to_bf16_bits(v3);
        }
    }
    __syncthreads();

    if (n_lim == k_nt_narrow && (g.n & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(g.out_bf16) & 15u) == 0u) {
        if (tid < g.m * 2) {
            const int t = tid >> 1;
            const int half8 = (tid & 1) * 8;
            const uint4 v = *reinterpret_cast<const uint4*>(&s_out[t][half8]);
            auto* dst = reinterpret_cast<uint4*>(
                g.out_bf16 + static_cast<std::size_t>(t) * static_cast<std::size_t>(g.n) + n0 +
                half8);
            if constexpr (k_epi == DenseEpilogueKind::add_residual) {
                const uint4 cur = *dst;
                *dst = make_uint4(add_bf16x2_f32(cur.x, v.x), add_bf16x2_f32(cur.y, v.y),
                                  add_bf16x2_f32(cur.z, v.z), add_bf16x2_f32(cur.w, v.w));
            } else {
                *dst = v;
            }
        }
    } else {
        for (int idx = tid; idx < g.m * n_lim; idx += 128) {
            const int t = idx / n_lim;
            const int cl = idx - t * n_lim;
            const std::size_t off =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(g.n) + n0 + cl;
            const uint16_t v = s_out[t][cl];
            if constexpr (k_epi == DenseEpilogueKind::add_residual) {
                g.out_bf16[off] =
                    f32_to_bf16_bits(bf16_bits_to_f32(g.out_bf16[off]) + bf16_bits_to_f32(v));
            } else {
                g.out_bf16[off] = v;
            }
        }
    }
}

template <DenseEpilogueKind k_epi>
void launch_nvfp4_narrow_epi(int m, int n, bool use_pdl, cudaStream_t stream,
                             const BlockGemmArgs& g) {
    const int ht = (m + 7) / 8;
    const dim3 grid(static_cast<unsigned>((n + 15) / 16));
    switch (ht) {
        case 1:
            CUDA_CHECK(pdl_launch(block_gemm_nvfp4_narrow_120a_kernel<1, k_epi>, grid, dim3(128), 0,
                                  stream, use_pdl, g));
            break;
        case 2:
            CUDA_CHECK(pdl_launch(block_gemm_nvfp4_narrow_120a_kernel<2, k_epi>, grid, dim3(128), 0,
                                  stream, use_pdl, g));
            break;
        default:
            SEPPIA_UNREACHABLE();
    }
}

template <DenseFormat k_fmt, DenseEpilogueKind k_epi>
void launch_mxfp8_gemm_epi(int m, int n, bool use_pdl, cudaStream_t stream,
                           const BlockGemmArgs& g) {
    if (m <= 32) {
        constexpr std::size_t k_smem = static_cast<std::size_t>(Mxfp8GemmCfg<32>::k_smem_bytes);
        const dim3 grid(static_cast<unsigned>((n + k_tn - 1) / k_tn),
                        static_cast<unsigned>((m + 31) / 32));
        set_dynamic_smem_once(block_gemm_mxfp8_120a_kernel<k_fmt, 32, k_epi>, k_smem);
        CUDA_CHECK(pdl_launch(block_gemm_mxfp8_120a_kernel<k_fmt, 32, k_epi>, grid, dim3(k_nt),
                              k_smem, stream, use_pdl, g));
    } else {
        constexpr std::size_t k_smem = static_cast<std::size_t>(Mxfp8GemmCfg<128>::k_smem_bytes);
        const dim3 grid(static_cast<unsigned>((n + k_tn - 1) / k_tn),
                        static_cast<unsigned>((m + 127) / 128));
        set_dynamic_smem_once(block_gemm_mxfp8_120a_kernel<k_fmt, 128, k_epi>, k_smem);
        CUDA_CHECK(pdl_launch(block_gemm_mxfp8_120a_kernel<k_fmt, 128, k_epi>, grid, dim3(k_nt),
                              k_smem, stream, use_pdl, g));
    }
}

template <DenseFormat k_fmt>
void launch_mxfp8_gemm(int m, int n, bool use_pdl, cudaStream_t stream, const BlockGemmArgs& g) {
    if (g.epi.kind == DenseEpilogueKind::add_residual) {
        launch_mxfp8_gemm_epi<k_fmt, DenseEpilogueKind::add_residual>(m, n, use_pdl, stream, g);
    } else if (g.epi.kind == DenseEpilogueKind::squared_relu_tanh) {
        launch_mxfp8_gemm_epi<k_fmt, DenseEpilogueKind::squared_relu_tanh>(m, n, use_pdl, stream,
                                                                           g);
    } else {
        launch_mxfp8_gemm_epi<k_fmt, DenseEpilogueKind::none>(m, n, use_pdl, stream, g);
    }
}

template <DenseEpilogueKind k_epi>
void launch_nvfp4_gemm_epi(int m, int n, bool use_pdl, cudaStream_t stream,
                           const BlockGemmArgs& g) {
    if (m <= 32) {
        constexpr std::size_t k_smem = static_cast<std::size_t>(Nvfp4GemmCfg<32>::k_smem_bytes);
        const dim3 grid(static_cast<unsigned>((n + k_tn - 1) / k_tn),
                        static_cast<unsigned>((m + 31) / 32));
        set_dynamic_smem_once(block_gemm_nvfp4_120a_kernel<32, k_epi>, k_smem);
        CUDA_CHECK(pdl_launch(block_gemm_nvfp4_120a_kernel<32, k_epi>, grid, dim3(k_nt), k_smem,
                              stream, use_pdl, g));
    } else {
        constexpr std::size_t k_smem = static_cast<std::size_t>(Nvfp4GemmCfg<128>::k_smem_bytes);
        const dim3 grid(static_cast<unsigned>((n + k_tn - 1) / k_tn),
                        static_cast<unsigned>((m + 127) / 128));
        set_dynamic_smem_once(block_gemm_nvfp4_120a_kernel<128, k_epi>, k_smem);
        CUDA_CHECK(pdl_launch(block_gemm_nvfp4_120a_kernel<128, k_epi>, grid, dim3(k_nt), k_smem,
                              stream, use_pdl, g));
    }
}

bool is_block_gemm_120a_format(DenseFormat fmt) noexcept {
    return fmt == DenseFormat::mxfp8 || fmt == DenseFormat::mxfp8_block32 ||
           fmt == DenseFormat::fp8_block || fmt == DenseFormat::fp8 || fmt == DenseFormat::nvfp4;
}

bool nvfp4_prefers_mx_decode(int rows, int m, int sms) noexcept {
    if (m <= 1) return true;
    if (m > k_max_decode_m) return false;
    const int grid_n = (rows + k_tn - 1) / k_tn;
    const int sm_count = sms > 0 ? sms : 128;
    return grid_n < sm_count;
}

bool use_narrow_nvfp4(int rows, int m, int sms) noexcept {
    if (m < 2 || m > 16) return false;
    const int grid_n = (rows + k_tn - 1) / k_tn;
    const int sm_count = sms > 0 ? sms : 128;
    return grid_n < sm_count;
}

}  // namespace

bool supports_block_gemm_120a(const weights::Dense& w, int m, const gpu::Facts& facts,
                              const gpu::Paths& paths) noexcept {
    if (!facts.has_block_scaled_mma || paths.dense_mma != gpu::DenseMmaPath::block_scaled_120a) {
        return false;
    }
    if (m <= 0 || !is_block_gemm_120a_format(w.format)) return false;
    if (w.layout != DenseLayout::row_major || w.row_map != nullptr || w.data == nullptr ||
        w.scales == nullptr) {
        return false;
    }
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 128) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) return false;
    if (w.format == DenseFormat::nvfp4) {
        if ((reinterpret_cast<std::uintptr_t>(w.scales) & 7u) != 0u) return false;
        if (nvfp4_prefers_mx_decode(w.rows, m, facts.sms)) return false;
    } else if (w.format == DenseFormat::mxfp8 || w.format == DenseFormat::mxfp8_block32) {
        if ((reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) return false;
        if (m <= k_max_decode_m) return false;
        if (supports_mxfp8_cublaslt_shape(w, m, facts)) return false;
    } else if (w.format == DenseFormat::fp8_block) {
        if (m <= k_max_decode_m) return false;
    } else {
        if (m <= k_fp8_a16_max_m || m >= 64) return false;
    }
    const int limit_bytes =
        facts.smem_block_optin_bytes > 0 ? facts.smem_block_optin_bytes : 101376;
    const int need_smem = (w.format == DenseFormat::nvfp4) ? Nvfp4GemmCfg<128>::k_smem_bytes
                                                           : Mxfp8GemmCfg<128>::k_smem_bytes;
    return need_smem <= limit_bytes;
}

std::size_t block_gemm_120a_scratch_bytes(const weights::Dense& w, int m) noexcept {
    if (m <= 0 || w.cols <= 0 || (w.cols % 128) != 0 || !is_block_gemm_120a_format(w.format)) {
        return 0;
    }
    const std::size_t m_tiles = static_cast<std::size_t>((m + 127) / 128);
    const std::size_t done_bytes =
        (m >= 128) ? math::align_up(m_tiles * sizeof(uint32_t), std::size_t{256}) : 0u;
    if (w.format == DenseFormat::nvfp4) {
        const std::size_t code_rows =
            (m >= 2 && m <= 16) ? static_cast<std::size_t>(((m + 7) / 8) * 8)
                                : static_cast<std::size_t>(m);
        const std::size_t scale_rows =
            (m >= 2 && m <= 16) ? static_cast<std::size_t>(32)
                                : static_cast<std::size_t>(m);
        const std::size_t code_bytes = math::align_up(
            code_rows * static_cast<std::size_t>(w.cols >> 1), std::size_t{256});
        const std::size_t scale_bytes = math::align_up(
            scale_rows * static_cast<std::size_t>(w.cols >> 4), std::size_t{256});
        const std::size_t factor_bytes =
            math::align_up(static_cast<std::size_t>(m) * sizeof(float), std::size_t{256});
        return code_bytes + scale_bytes + factor_bytes + done_bytes;
    }
    const std::size_t code_bytes = math::align_up(
        static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols), std::size_t{256});
    const std::size_t scale_bytes = math::align_up(
        static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols >> 5), std::size_t{256});
    return code_bytes + scale_bytes + done_bytes;
}

void block_gemm_120a(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16, void* ws,
                     std::size_t ws_bytes, const gpu::Facts& facts, const gpu::Paths& paths,
                     Stream stream, DenseEpilogue epi) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr && ws != nullptr,
                 "dense::block_gemm_120a: null pointer");
    SEPPIA_CHECK(supports_block_gemm_120a(w, m, facts, paths),
                 "dense::block_gemm_120a: unsupported arguments");
    weights::validate_dense(w, w.cols, false);
    const std::size_t need = block_gemm_120a_scratch_bytes(w, m);
    SEPPIA_CHECK(ws_bytes >= need, "dense::block_gemm_120a: workspace too small");

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_discard = !use_pdl && m >= 128;
    const int m_tiles = (m + 127) / 128;
    auto* base = static_cast<std::byte*>(ws);
    if (w.format == DenseFormat::nvfp4) {
        if (use_narrow_nvfp4(w.rows, m, facts.sms)) {
            SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u,
                         "dense::block_gemm_120a: nvfp4 narrow unaligned x_bf16");
            const int ht = (m + 7) / 8;
            const std::size_t code_bytes = math::align_up(
                static_cast<std::size_t>(ht * 8) * static_cast<std::size_t>(w.cols >> 1),
                std::size_t{256});
            const std::size_t scale_bytes = math::align_up(
                static_cast<std::size_t>(((ht + 3) / 4) * 32) *
                    static_cast<std::size_t>(w.cols >> 4),
                std::size_t{256});
            auto* a_codes_pt = reinterpret_cast<uint2*>(base);
            auto* a_scales_pt = reinterpret_cast<uint32_t*>(base + code_bytes);
            auto* a_factors = reinterpret_cast<float*>(base + code_bytes + scale_bytes);
            CUDA_CHECK(pdl_launch(quantize_nvfp4_pt_kernel, dim3(static_cast<unsigned>(ht * 8)),
                                  dim3(256), 0, stream, use_pdl,
                                  static_cast<const uint16_t*>(x_bf16), m, w.cols >> 4, ht,
                                  a_codes_pt, a_scales_pt, a_factors));
            const BlockGemmArgs g{static_cast<const uint8_t*>(w.data),
                                  w.scales,
                                  reinterpret_cast<const uint8_t*>(a_codes_pt),
                                  reinterpret_cast<const uint8_t*>(a_scales_pt),
                                  a_factors,
                                  static_cast<uint16_t*>(out_bf16),
                                  nullptr,
                                  w.global_scale,
                                  m,
                                  w.rows,
                                  w.cols,
                                  epi};
            if (epi.kind == DenseEpilogueKind::add_residual) {
                launch_nvfp4_narrow_epi<DenseEpilogueKind::add_residual>(m, w.rows, use_pdl, stream,
                                                                         g);
            } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
                launch_nvfp4_narrow_epi<DenseEpilogueKind::squared_relu_tanh>(m, w.rows, use_pdl,
                                                                              stream, g);
            } else {
                launch_nvfp4_narrow_epi<DenseEpilogueKind::none>(m, w.rows, use_pdl, stream, g);
            }
            return;
        }
        const std::size_t code_bytes = math::align_up(
            static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols >> 1), std::size_t{256});
        const std::size_t scale_bytes = math::align_up(
            static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols >> 4), std::size_t{256});
        const std::size_t factor_bytes =
            math::align_up(static_cast<std::size_t>(m) * sizeof(float), std::size_t{256});
        auto* a_codes = reinterpret_cast<uint8_t*>(base);
        auto* a_scales = reinterpret_cast<uint8_t*>(base + code_bytes);
        auto* a_factors = reinterpret_cast<float*>(base + code_bytes + scale_bytes);
        uint32_t* done_cnt =
            use_discard ? reinterpret_cast<uint32_t*>(base + code_bytes + scale_bytes + factor_bytes)
                        : nullptr;
        if (done_cnt != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(done_cnt, 0, static_cast<std::size_t>(m_tiles) * sizeof(uint32_t),
                                       stream));
        }
        nvfp4::launch_quantize_bf16(static_cast<const uint16_t*>(x_bf16), m, w.cols, a_codes,
                                    a_scales, a_factors, stream,
                                    "dense::block_gemm_120a: nvfp4 quantize");
        const BlockGemmArgs g{static_cast<const uint8_t*>(w.data),
                              w.scales,
                              a_codes,
                              a_scales,
                              a_factors,
                              static_cast<uint16_t*>(out_bf16),
                              done_cnt,
                              w.global_scale,
                              m,
                              w.rows,
                              w.cols,
                              epi};
        if (epi.kind == DenseEpilogueKind::add_residual) {
            launch_nvfp4_gemm_epi<DenseEpilogueKind::add_residual>(m, w.rows, use_pdl, stream, g);
        } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
            launch_nvfp4_gemm_epi<DenseEpilogueKind::squared_relu_tanh>(m, w.rows, use_pdl, stream,
                                                                        g);
        } else {
            launch_nvfp4_gemm_epi<DenseEpilogueKind::none>(m, w.rows, use_pdl, stream, g);
        }
        return;
    }

    const std::size_t code_bytes = math::align_up(
        static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols), std::size_t{256});
    const std::size_t scale_bytes = math::align_up(
        static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols >> 5), std::size_t{256});
    auto* a_codes = reinterpret_cast<uint8_t*>(base);
    auto* a_scales = reinterpret_cast<uint8_t*>(base + code_bytes);
    uint32_t* done_cnt =
        use_discard ? reinterpret_cast<uint32_t*>(base + code_bytes + scale_bytes) : nullptr;
    const int n_blks = w.cols >> 5;
    const dim3 qgrid(static_cast<unsigned>(m), static_cast<unsigned>((n_blks + 63) / 64));
    CUDA_CHECK(pdl_launch(quantize_mxfp8_bf16_kernel, qgrid, dim3(256), 0, stream, use_pdl,
                          static_cast<const uint16_t*>(x_bf16), m, w.cols, a_codes, a_scales,
                          done_cnt, m_tiles));

    const BlockGemmArgs g{static_cast<const uint8_t*>(w.data),
                          w.scales,
                          a_codes,
                          a_scales,
                          nullptr,
                          static_cast<uint16_t*>(out_bf16),
                          done_cnt,
                          1.0f,
                          m,
                          w.rows,
                          w.cols,
                          epi};
    switch (w.format) {
        case DenseFormat::mxfp8:
            launch_mxfp8_gemm<DenseFormat::mxfp8>(m, w.rows, use_pdl, stream, g);
            break;
        case DenseFormat::mxfp8_block32:
            launch_mxfp8_gemm<DenseFormat::mxfp8_block32>(m, w.rows, use_pdl, stream, g);
            break;
        case DenseFormat::fp8_block:
            launch_mxfp8_gemm<DenseFormat::fp8_block>(m, w.rows, use_pdl, stream, g);
            break;
        case DenseFormat::fp8:
            launch_mxfp8_gemm<DenseFormat::fp8>(m, w.rows, use_pdl, stream, g);
            break;
        default:
            SEPPIA_UNREACHABLE();
    }
}

}  // namespace seppia::kernels::dense
