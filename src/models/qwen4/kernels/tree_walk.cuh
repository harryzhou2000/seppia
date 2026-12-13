#pragma once

#include "models/qwen4/qwen4_kernels.h"

namespace seppia::models::qwen4::kernels_q4 {

__device__ __forceinline__ void walk_tree(const int32_t* tokens, const uint32_t* paths,
                                           const int32_t* targets, int position, int remaining,
                                           int context, bool watch_stop, int stop_token,
                                           TreeResult& out) {
    const int lane = static_cast<int>(threadIdx.x);
    const int token = tokens[lane];
    const auto path = paths[lane];
    const int parent = (path >> 27) & 7;
    const int target = targets[lane];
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
            stop = __any_sync(mask, watch_stop && next == stop_token);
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
        out.next_pos = position + emitted;
        out.stop = stop;
        out.length = emitted >= remaining;
        out.ctx_limit = emitted >= context;
        out.carry = winner != 7;
    }
}

}  // namespace seppia::models::qwen4::kernels_q4
