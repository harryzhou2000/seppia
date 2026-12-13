#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/check.h"

namespace seppia::models::qwen4::kernels_q4 {
namespace {

__device__ __forceinline__ unsigned ple_row(const TreePleView& view, const int32_t* tokens,
                                            uint32_t path, int node, int head) {
    const int depth = (path >> 24) & 7;
    int last = depth ? tokens[(path >> (3 * (depth - 1))) & 7] : view.prior[0];
    int older = depth >= 2 ? tokens[(path >> (3 * (depth - 2))) & 7] :
                view.prior[1 - depth];
    if (last < 0) last = view.eos;
    if (last == view.eos || older < 0) older = view.eos;
    uint64_t hash = static_cast<uint64_t>(tokens[node]) * view.multipliers[0];
    hash ^= static_cast<uint64_t>(last) * view.multipliers[1];
    if (head >= 8) hash ^= static_cast<uint64_t>(older) * view.multipliers[2];
    return static_cast<unsigned>(hash % view.sizes[head]) + view.offsets[head];
}

template<bool Cached>
__global__ void gather_tree_ple_kernel(const __grid_constant__ TreePleView view,
                                       const int32_t* tokens, const uint32_t* paths,
                                       uint32_t* dst) {
    constexpr int words = TreePleView::words;
    constexpr int slots = TreePleView::slots;
    constexpr int heads = TreePleView::heads;
    const int head = static_cast<int>(blockIdx.x);
    const int node = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const auto row = ple_row(view, tokens, paths[node], node, head);
    const auto slot = row % slots;
    const auto* src = view.table + static_cast<std::size_t>(row) * words;
    __shared__ unsigned keys[8];
    uint32_t* entry = nullptr;
    bool hit = false;
    if constexpr (Cached) {
        entry = view.cache + heads + (head * slots + slot) * (words + 1);
        hit = entry[0] == row + 1;
        if (lane == 0) keys[node] = slot;
        if (hit) src = entry + 1;
    }
    const auto value = lane < words ? src[lane] : 0;
    if (lane < words) dst[(node * heads + head) * words + lane] = value;
    if constexpr (Cached) {
        __syncthreads();
        if (hit && lane == 0) atomicAdd(view.cache + head, 1);
        for (int i = 0; i < node; ++i)
            if (keys[i] == slot) return;
        if (!hit && lane < words) entry[lane + 1] = value;
        if (!hit && lane == 0) entry[0] = row + 1;
    }
}

}  // namespace

void gather_tree_ple(const TreePleView& view, const int32_t* tokens, const uint32_t* paths,
                     int count, void* output, cudaStream_t stream) {
    const dim3 grid(TreePleView::heads);
    auto* dst = static_cast<uint32_t*>(output);
    if (view.cache)
        gather_tree_ple_kernel<true><<<grid, 32 * count, 0, stream>>>(view, tokens, paths, dst);
    else
        gather_tree_ple_kernel<false><<<grid, 32 * count, 0, stream>>>(view, tokens, paths, dst);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
