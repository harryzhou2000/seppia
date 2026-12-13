#include "models/qwen4/kernels/tree_walk.cuh"

#include "core/cuda/check.h"

namespace seppia::models::qwen4::kernels_q4 {
namespace {

__global__ void decide_tree_kernel(const int32_t* tokens, const uint32_t* paths,
                                   const int32_t* targets, const __grid_constant__ TreeLimits limits,
                                   TreeResult* results) {
    const int offset = static_cast<int>(blockIdx.x) * 8;
    const int lane = static_cast<int>(threadIdx.x);
    walk_tree(tokens + offset, paths + offset, targets + offset, limits.position, limits.remaining,
              limits.context, lane < limits.stop_count, limits.stops[lane], results[blockIdx.x]);
}

}  // namespace

void decide_tree(const int32_t* tokens, const uint32_t* paths, const int32_t* targets,
                 TreeLimits limits, TreeResult* result, cudaStream_t stream, int batches) {
    decide_tree_kernel<<<batches, 8, 0, stream>>>(tokens, paths, targets, limits, result);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
