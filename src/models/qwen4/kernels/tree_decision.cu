#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/check.h"

namespace seppia::models::qwen4::kernels_q4 {
namespace {

__global__ void decide_tree_kernel(const int32_t* tokens, const uint32_t* paths,
                                   const int32_t* targets, const __grid_constant__ TreeLimits limits,
                                   TreeResult* results) {
    const int lane = static_cast<int>(threadIdx.x);
    const int index = static_cast<int>(blockIdx.x) * 8 + lane;
    const int token = tokens[index];
    const auto path = paths[index];
    const int parent = (path >> 27) & 7;
    const int target = targets[index];
    TreeResult& out = results[blockIdx.x];
    constexpr unsigned mask = 0xffu;
    int row = 0;
    int emitted = 0;
    int winner = 0;
    int anchor = 0;
    int accepted = 0;
    bool stop = false;
    for (; accepted < 8; ++accepted) {
        const int next = __shfl_sync(mask, target, row);
        if (!stop) {
            winner = row;
            anchor = next;
            ++emitted;
            stop = __any_sync(mask, lane < limits.stop_count && next == limits.stops[lane]);
        }
        if (lane == 0) out.tokens[accepted] = next;
        const auto children = __ballot_sync(mask, lane > row && parent == row && token == next);
        if (!children) break;
        row = __ffs(children) - 1;
    }
    const auto retained = __shfl_sync(mask, path, winner);
    if (lane == 0) {
        out.accepted = accepted;
        out.emitted = emitted;
        out.winner = winner;
        out.path = retained | (path & 0x80000000u);
        out.anchor = anchor;
        out.next_pos = limits.position + emitted;
        out.stop = stop;
        out.length = emitted >= limits.remaining;
        out.ctx_limit = emitted >= limits.context;
        out.carry = winner != 7;
    }
}

}  // namespace

void decide_tree(const int32_t* tokens, const uint32_t* paths, const int32_t* targets,
                 TreeLimits limits, TreeResult* result, cudaStream_t stream, int batches) {
    decide_tree_kernel<<<batches, 8, 0, stream>>>(tokens, paths, targets, limits, result);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
