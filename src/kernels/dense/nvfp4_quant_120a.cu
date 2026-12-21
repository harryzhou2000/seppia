#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "nvfp4_quant_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/dense/dense.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

__global__ void __launch_bounds__(256)
quantize_bf16_to_nvfp4_swz_kernel(const uint16_t* __restrict__ x_bf16, int m, int m_pad16,
                                  int n_blks, int k_sf_tiles, float inv_act_scale,
                                  uint8_t* __restrict__ out_fp4,
                                  uint8_t* __restrict__ out_scales_swz) {
    const int n_blks_pad = k_sf_tiles << 2;
    const int kb = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    if (kb >= n_blks_pad) return;

    const std::size_t sf_idx = fp8x::sf_128x4_swizzle_idx(r, kb, k_sf_tiles);
    if (r >= m) {
        if (r < m_pad16 && kb < n_blks) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) +
                 static_cast<std::size_t>(kb)) *
                8u;
            *reinterpret_cast<uint2*>(out_fp4 + dst_off) = make_uint2(0u, 0u);
        }
        out_scales_swz[sf_idx] = 0u;
        return;
    }
    if (kb >= n_blks) {
        out_scales_swz[sf_idx] = 0u;
        return;
    }

    const auto* xr = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) * 16u);
    const uint4 v0 = __ldg(xr + 2 * kb);
    const uint4 v1 = __ldg(xr + 2 * kb + 1);
    const float blk_amax = fmaxf(nvfp4::bf16x8_finite_amax(v0), nvfp4::bf16x8_finite_amax(v1));
    const float raw_sc = (blk_amax * inv_act_scale) * (1.0f / nvfp4::k_e2m1_max);
    const uint8_t sc = nvfp4::f32_to_ue4m3_rn(raw_sc);
    const float sc_f = fp8x::e4m3_pos_to_f32(sc);
    const float raw_inv_q = (sc > 0u && sc_f > 0.0f) ? (inv_act_scale * __frcp_rn(sc_f)) : 0.0f;
    const float inv_q = isfinite(raw_inv_q) ? raw_inv_q : 0.0f;

    const std::size_t dst_off =
        (static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) +
         static_cast<std::size_t>(kb)) *
        8u;
    *reinterpret_cast<uint2*>(out_fp4 + dst_off) =
        make_uint2(nvfp4::quantize_bf16x8_to_e2m1x8(v0, inv_q),
                   nvfp4::quantize_bf16x8_to_e2m1x8(v1, inv_q));
    out_scales_swz[sf_idx] = sc;
}

}  // namespace

void quantize_bf16_to_nvfp4_swz(const void* x_bf16, int m, int k, float inv_act_scale,
                                void* out_fp4, uint8_t* out_scales_swz, Stream stream) {
    SEPPIA_CHECK(m >= 0 && k > 0 && (k % 16) == 0 && std::isfinite(inv_act_scale) &&
                     inv_act_scale > 0.0f,
                 "dense::quantize_bf16_to_nvfp4_swz: invalid arguments");
    if (m == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_fp4 != nullptr && out_scales_swz != nullptr,
                 "dense::quantize_bf16_to_nvfp4_swz: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_fp4) & 7u) == 0u,
                 "dense::quantize_bf16_to_nvfp4_swz: misaligned buffer");
    const int n_blks = k >> 4;
    const int k_sf_tiles = (n_blks + 3) >> 2;
    const int n_blks_pad = k_sf_tiles << 2;
    const int m_pad16 = (m + 15) & ~15;
    const int m_pad128 = (m + 127) & ~127;
    const dim3 grid(static_cast<unsigned>(m_pad128),
                    static_cast<unsigned>((n_blks_pad + 255) / 256));
    quantize_bf16_to_nvfp4_swz_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), m, m_pad16, n_blks, k_sf_tiles, inv_act_scale,
        static_cast<uint8_t*>(out_fp4), out_scales_swz);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
