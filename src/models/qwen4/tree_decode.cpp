#include "kernels/dense/hybrid_head.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "models/qwen4/history_lookup.h"

#include <algorithm>
#include <array>
#include <chrono>

#ifdef SEPPIA_TREE_REPLAY_HEADER
#include SEPPIA_TREE_REPLAY_HEADER
#endif

namespace seppia::models::qwen4 {

Qwen4Runtime::WideVerifyOut Qwen4Runtime::verify_history(
    std::span<const int32_t> batch_tokens, int round_pos,
    const nn::Sampler& sampler, const kernels::head::Workspace& hws,
    draft::Drafter& drafter) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    copy_wide_checkpoint(true);
    SEPPIA_CHECK(m <= 64, "wide tape limited to 64 rows");
    state_->saving_wide = wide_tape();
    const WidePassOut wp = run_wide_layers(batch_tokens, round_pos, 0, true, true);
    state_->saving_wide = nullptr;

    WideVerifyOut out{0, 0, wp.taps_ptr};
    const nn::LmHead lm_head = make_lm_head();
    const auto offset = wide_ckpt_bytes() + sizeof(kernels_q4::WideTape);
    const auto bytes = static_cast<std::size_t>(m) * model_.vocab_size * sizeof(float);
    SEPPIA_CHECK(offset + bytes + 256 <= state_->snap_scratch_bytes, "wide logits scratch");
    auto* const logits = reinterpret_cast<float*>(state_->snap_arena.at(offset));
    auto* const ids = reinterpret_cast<int32_t*>(state_->snap_arena.at(offset + bytes));
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    kernels::dense::hybrid_head(wp.final_h.data, m, lm_head.w, logits, stream_.get());
    for (int i = 0; i < m; i += k_max_decode_m) {
        const auto n = std::min(k_max_decode_m, m - i);
        sampler.argmax(c, {logits + i * model_.vocab_size, n, model_.vocab_size},
                       ids + i, model_.vocab_size, hws);
    }
    auto* answers = state_->host_wide_tokens_pinned[1];
    CUDA_CHECK(cudaMemcpyAsync(answers, ids, m * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream_.get()));
    cuda::sync_download(stream_.get());
    for (int r = 0; r < m; ++r) {
        const int32_t target = answers[r];
        if (r == k_draft || target != batch_tokens[r + 1]) {
            out.accepted = r;
            out.next_tok = target;
            break;
        }
    }

    drafter.on_wide_round(k_draft, out.accepted);
    return out;
}

SpecStats Qwen4Runtime::run_tree_decode(
    int32_t anchor, int start_pos, int max_new_tokens, std::span<const int32_t> stop_ids,
    draft::Drafter& drafter, const nn::Sampler& sampler, uint64_t draft_seed,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SpecStats stats{};
    stats.generated_tokens = 1;
    int pos = start_pos;
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    const uint16_t* const taps_dev = state_->dev_taps;
    const int wide_chunk_cap = prefill_chunk_cap();
    const bool can_wide_verify = wide_chunk_cap > k_max_decode_m &&
        wide_ckpt_bytes() + sizeof(kernels_q4::WideTape) +
            64 * (sizeof(int32_t) + model_.vocab_size * sizeof(float)) <= state_->snap_scratch_bytes;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
#ifdef SEPPIA_TREE_REPLAY_HEADER
    ReplayIds replay(max_new_tokens, model_.vocab_size);
    anchor = replay.choose(0, anchor);
    replay.produced.push_back(anchor);
#endif
    kernels_q4::TreeCommit commit{};
    SEPPIA_CHECK(state_->num_full == kernels_q4::TreeCommit::k_layers &&
                 state_->kv_fmt == kv::Format::fp8, "Tree build requires Qwen4 FP8 KV");
    commit.kv_bytes = model_.kv_heads * model_.head_dim;
    commit.tap_bytes = num_taps_ * model_.hidden * static_cast<int>(sizeof(uint16_t));
    commit.taps = state_->dev_taps;
    for (int i = 0; i < state_->num_full; ++i) {
        commit.k[i] = state_->kv_k[i];
        commit.v[i] = state_->kv_v[i];
        commit.pool[i] = state_->qsa_k_pool[i];
        commit.candidates[i] = state_->tree_pool[i];
    }

    const auto materialize = [&]() {
        if (!state_->keep_half) return;
        kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
            state_->rollback_regions_count, state_->rollback_total_ctas,
            1, stream_.get(), 0xfffffffeu);
        state_->keep_half = false;
    };
    HistoryLookup history(start_pos + std::min(max_new_tokens, state_->max_ctx - start_pos));
    const auto prepare_lookup = [&]() {
        const int cap = can_wide_verify ? std::min({wide_chunk_cap, state_->max_ctx - pos,
                                                     max_new_tokens - stats.generated_tokens}) : 0;
        if (history.prepare(state_->token_history, anchor, cap)) {
            drafter.set_suffix(history.hint.data(), stream_.get());
        }
    };
    prepare_lookup();
    drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> batch_tokens{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int round_pos = pos;

        const int wide_k = history.width > 0 ? history.width - 1 : 0;
        if (wide_k) history.fill(batch_tokens.data() + 1);
        const bool is_wide = wide_k >= k_max_decode_m;
        int k_draft = 0;
        int accepted = 0;
        int chosen[8]{};
        int32_t next_tok = 0;
        const uint16_t* round_taps_ptr = taps_dev;

        if (is_wide) {
            materialize();
            const auto begin_wide = HistoryLookup::Clock::now();
            k_draft = wide_k;
            batch_tokens[0] = anchor;
            const WideVerifyOut wv = verify_history(
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(k_draft + 1)),
                round_pos, sampler, hws, drafter);
            accepted = wv.accepted;
            next_tok = wv.next_tok;
            round_taps_ptr = wv.taps_ptr;
#ifdef SEPPIA_TREE_REPLAY_HEADER
            replay.count(k_draft + 1, true);
#endif
            history.wide_ms += std::chrono::duration<double, std::milli>(
                HistoryLookup::Clock::now() - begin_wide).count();
        } else {
            const int max_k =
                std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
            if (history.width == 8) {
                SEPPIA_CHECK(max_k == 0 && rem_gen >= 8 && rem_ctx >= 8, "invalid direct copy");
                k_draft = 7;
                for (int i = 0; i < 7; ++i)
                    state_->host_draft_tokens_pinned[i] = ((16 + i) << 24) | batch_tokens[i + 1];
            } else {
                if (max_k > 0 && prop.count_dev && prop.tokens_dev && prop.host_count < 0 &&
                    reinterpret_cast<std::uintptr_t>(prop.tokens_dev) ==
                        reinterpret_cast<std::uintptr_t>(prop.count_dev) + sizeof(int32_t)) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned, prop.count_dev,
                                               (max_k + 1) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream_.get()));
                    cuda::sync_download(stream_.get());
                    k_draft = std::clamp(*state_->host_draft_count_pinned, 0, max_k);
                } else {
                    k_draft = download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                                    state_->host_draft_tokens_pinned, stream_.get());
                }
            }

            int parent[8]{};
            [[maybe_unused]] bool branched = false;
            for (int i = 1; i <= k_draft; ++i) {
                auto& token = state_->host_draft_tokens_pinned[i - 1];
                parent[i] = (token >> 24) - 16;
                token &= 0xffffff;
                branched |= parent[i] != i - 1;
                SEPPIA_CHECK(parent[i] >= 0 && parent[i] < i && token < model_.vocab_size,
                             "Invalid DFlash2 tree proposal");
            }
            if (k_draft != 7) materialize();
            if (k_draft == 0) {
                const float* logits = decode_logits(anchor, round_pos);
                pos = round_pos + 1;
                nn::Ctx single = nn::Ctx::over(state_->decode_scratch.data(),
                                               state_->decode_scratch.capacity_bytes(), stream_.get());
                sampler.argmax(single, {logits, 1, model_.vocab_size}, state_->dev_argmax,
                               model_.vocab_size, hws);
                CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
                cuda::sync_download(stream_.get());
                int32_t single_tok = *state_->host_out_token_pinned;
#ifdef SEPPIA_TREE_REPLAY_HEADER
                single_tok = replay.choose(replay.produced.size(), single_tok);
                replay.produced.push_back(single_tok);
                replay.count(1);
#endif
                ++stats.generated_tokens;
                ++stats.rounds;
                bool hit_cancel = false;
                if (on_tokens) {
                    const std::array<int32_t, 1> emitted{single_tok};
                    if (!on_tokens(emitted)) hit_cancel = true;
                }
                const bool hit_stop = is_stop_token(single_tok, stop_ids);
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= state_->max_ctx;
                if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                    drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                    stats.finish =
                        finish_reason_of(hit_cancel || cancel.is_requested(), hit_stop, hit_len);
                    break;
                }
                const std::array<int32_t, 1> verified{single_tok};
                anchor = single_tok;
                history.observe(0, anchor);
                prepare_lookup();
                prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                       sampler.params.temperature, next_draft_seed(),
                                       stream_.get());
                continue;
            }

            const int m = k_draft + 1;
            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_draft_tokens_pinned[i];
            }

            set_tree_inputs({batch_tokens.data(), static_cast<std::size_t>(m)}, round_pos, parent);
            const float* logits = run_decode_impl(m, true, true);
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            sampler.argmax(c, {logits, m, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
            CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());

            int row = 0;
            while (true) {
                next_tok = state_->host_draft_tokens_pinned[row];
#ifdef SEPPIA_TREE_REPLAY_HEADER
                next_tok = replay.choose(replay.produced.size() + accepted, next_tok);
#endif
                int child = 0;
                for (int i = row + 1; i < m; ++i) {
                    if (parent[i] == row && batch_tokens[static_cast<std::size_t>(i)] == next_tok) {
                        child = i;
                        break;
                    }
                }
                if (!child) break;
                chosen[++accepted] = child;
                batch_tokens[static_cast<std::size_t>(accepted)] = next_tok;
                row = child;
            }
#ifdef SEPPIA_TREE_REPLAY_HEADER
            replay.count(m, false, branched);
#endif
        }

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = batch_tokens[static_cast<std::size_t>(i + 1)];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        history.observe(accepted, committed[0]);
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
#ifdef SEPPIA_TREE_REPLAY_HEADER
        replay.produced.insert(replay.produced.end(), emit_span.begin(), emit_span.end());
#endif
        bool hit_cancel = cancel.is_requested();
        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            hit_cancel = true;
        }
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;

        if (!is_wide) {
            const int winner = chosen[keep_acc];
            if (k_draft == 7) {
                kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                    state_->rollback_regions_count, state_->rollback_total_ctas,
                    winner, stream_.get(), state_->host_paths[winner] |
                    (state_->keep_half ? 0x80000000u : 0u));
                state_->keep_half = winner != 7;
            } else if (winner < k_draft) rollback_recurrent_to(winner);
            commit.pos = round_pos;
            commit.path = state_->host_paths[winner];
            kernels_q4::commit_tree(commit, stream_.get());
        } else if (keep_acc < k_draft) {
            const auto begin_repair = HistoryLookup::Clock::now();
            ++history.repairs;
            history.retained += keep_acc + 1;
            restore_wide_prefix(round_pos, keep_acc + 1);
            history.repair_ms += std::chrono::duration<double, std::milli>(
                HistoryLookup::Clock::now() - begin_repair).count();
        }
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;

        if (terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, round_taps_ptr, round_pos + 1, stream_.get());
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        anchor = next_tok;
        prepare_lookup();
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, round_taps_ptr, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());
    }

    materialize();
#ifdef SEPPIA_TREE_REPLAY_HEADER
    replay.save();
#endif
    history.report(stats.generated_tokens);
    report_graphs();
    return stats;
}

}  // namespace seppia::models::qwen4
