#pragma once

namespace seppia::models::qwen4::kernels_q4 {
namespace {
// Each warp consumes the eight non-adjacent Q8 blocks of one split-K stripe.
struct alignas(16) HcPanel {
    uint4 op[8][32];
    uint4 scales[16];
};
static_assert(sizeof(HcPanel) == 4352);

struct HcWork {
    float part[9][8][8][32];
    unsigned count[9];
    int qs[64 * 8];
    float2 ds[64];
    float tail[32];
};
static_assert(sizeof(HcWork) <= 81920);

__global__ void pack_hc_down(const uint32_t* weights, const uint16_t* scales, const int* map,
                             HcPanel* panels) {
    const int stripe = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31, r = lane >> 2, j = lane & 3;
    const int start = (stripe >> 5) * 16;
    const int first = ((stripe >> 2) & 7) * 16 + (stripe & 3) * 4;
    HcPanel& tile = panels[stripe];
    auto physical = [&](int i) { return i < 260 ? (map ? map[i] : i) : -1; };
    const int a = physical(start + r), b = physical(start + r + 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = first + (i >> 2) * 128 + (i & 3);
        auto read = [&](int row, int sub) {
            return row < 0 ? 0u : weights[(row * 256 + k) * 8 + j + sub];
        };
        tile.op[i][lane] = make_uint4(read(a,0), read(b,0), read(a,4), read(b,4));
        if (j == 0) {
            reinterpret_cast<uint16_t*>(&tile.scales[r])[i] = a < 0 ? 0 : scales[a * 256 + k];
            reinterpret_cast<uint16_t*>(&tile.scales[r+8])[i] = b < 0 ? 0 : scales[b * 256 + k];
        }
    }
}

__global__ void __launch_bounds__(128, 4)
panel_silu_kernel(const HcPanel* __restrict__ panels, const uint32_t* __restrict__ x,
                  const float2* __restrict__ xd, HcWork* work,
                  int* __restrict__ out, float2* __restrict__ ds, float* __restrict__ tail) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, j = lane & 3, bx = blockIdx.x, sk = blockIdx.y;
    const HcPanel& tile = panels[(bx * 8 + sk) * 4 + warp];
    const uint4 a = tile.scales[r], b = tile.scales[r+8];
    float sum[4] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = sk * 16 + warp * 4 + (i >> 2) * 128 + (i & 3);
        const uint4 w = tile.op[i][lane];
        const int off = (r * 256 + k) * 8 + j;
        int v[4];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                     : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                     : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x[off]), "r"(x[off+4]), "r"(0));
        const float dw[2] = {__half2float(reinterpret_cast<const __half*>(&a)[i]),
                             __half2float(reinterpret_cast<const __half*>(&b)[i])};
        const float dx[2] = {xd[2*j*256+k].x, xd[(2*j+1)*256+k].x};
#pragma unroll
        for (int e = 0; e < 4; ++e)
            sum[e] = fmaf(dw[e >> 1] * dx[e & 1], float(v[e]), sum[e]);
    }
    __shared__ float red[4][8][17];
    __shared__ bool last;
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][2*j+(i&1)][r+8*(i>>1)] = sum[i];
    __syncthreads();
    const int m = tid >> 4, pr = tid & 15, block = bx >> 1;
    work->part[block][sk][m][(bx & 1)*16+pr] =
        red[0][m][pr] + red[1][m][pr] + red[2][m][pr] + red[3][m][pr];
    __syncthreads();
    if (!tid) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                     : "=r"(old) : "l"(work->count + block), "r"(1u) : "memory");
        last = old == (block == 8 ? 7u : 15u);
    }
    __syncthreads();
    if (!last) return;
#pragma unroll
    for (int t = warp; t < 8; t += 4) {
        if (block == 8 && lane >= 4) continue;
        float total = 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float value;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value)
                         : "l"(&work->part[block][s][t][lane]) : "memory");
            total += value;
        }
        const float scaled = __bfloat162float(__float2bfloat16(total)) * 0.25f;
        if (block == 8) tail[t*4+lane] = 2.f / (1.f + expf(-scaled));
        else {
            const int i = t * 8 + block;
            const float sv = __bfloat162float(__float2bfloat16(silu_f32(scaled)));
            emit_q8_1_warp32(sv, out + i*8, ds + i, lane);
        }
    }
    if (!tid) work->count[block] = 0;
}

__global__ void audit_hc_panel(const HcWork* work, const int* out, const float2* ds,
                               const float* tail) {
    const int i = threadIdx.x;
    if (work->qs[i] != out[i] ||
        (i < 128 && reinterpret_cast<const int*>(work->ds)[i] != reinterpret_cast<const int*>(ds)[i]) ||
        (i < 32 && __float_as_uint(work->tail[i]) != __float_as_uint(tail[i]))) asm volatile("trap;");
}
} // namespace

void init_panel(const weights::Dense& w, void* ptr, cudaStream_t stream) {
    pack_hc_down<<<136,128,0,stream>>>(static_cast<const uint32_t*>(w.data),
        static_cast<const uint16_t*>(w.scales), w.row_map, static_cast<HcPanel*>(ptr));
    CUDA_CHECK(cudaGetLastError());
}

void panel_down(const void* ptr, void* scratch, const int* x, const float* xd,
                int* y, float* yd, float* tail, bool audit, cudaStream_t stream) {
    auto* work = static_cast<HcWork*>(scratch);
    auto* ds = reinterpret_cast<float2*>(yd);
    panel_silu_kernel<<<dim3(17,8),128,0,stream>>>(static_cast<const HcPanel*>(ptr),
        reinterpret_cast<const uint32_t*>(x), reinterpret_cast<const float2*>(xd), work,
        audit ? work->qs : y, audit ? work->ds : ds, audit ? work->tail : tail);
    if (audit) audit_hc_panel<<<1,512,0,stream>>>(work, y, ds, tail);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace seppia::models::qwen4::kernels_q4
