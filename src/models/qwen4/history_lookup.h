#pragma once

#include "core/host/check.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

class HistoryLookup {
    struct Bucket {
        std::array<int, 4> ends{};
        int count = 0;
    };
    std::vector<Bucket> index_;
    std::vector<int32_t> ids_;
    int indexed_ = 3;
    int window_ = 8;
    int source_ = -1;
    bool sent_ = false;
    int last_mode_ = -2;
    // Beta prior for the probability of extending the same run by one more token.
    // A complete match is right-censored, so only a rejection increments misses.
    struct Runs {
        int hits;
        int misses;
    };
    std::array<Runs, 3> runs_{{{47, 3}, {96, 4}, {147, 3}}};
    int group_ = -1;
    bool guard_ = false;
    bool probe_ = false;
    bool expert_cache_ = false;
    int confirmed_rows_ = 0;
    static constexpr int k_confirm_rows = 32;
    int response_start_ = -1;
    int confirmed_ = -1;
    int probes_ = 0;
    static constexpr int k_local_tokens = 2048;
    int misses_ = 0;
    int complete_copies_ = 0;
    int deferred_ = 0;
    int resumed_ = 0;
    static constexpr int k_miss_limit = 2;
    static constexpr int k_copy_goal = 4;

    int choose_width(int max_rows) {
        if (match < 12) return 0;
        group_ = match < 16 ? 0 : match < 24 ? 1 : 2;
        const auto [hits, misses] = runs_[group_];
        const double p = double(hits) / double(hits + misses);
        // A strong hint already earns about 5-6 tokens in one 10 ms tree step.
        // Prefer it unless the expected retained prefix pays for the wide pass.
        double best = 0.55;
        double survival = 1.0;
        double advance = 1.0;
        int selected = 0;
        for (int m = 2; m <= std::min({64, max_rows, available + 1}); ++m) {
            survival *= p;
            advance += survival;
            if (m != 16 && m != 32 && m != 64) continue;
            const double rate = advance / (m == 16 ? 26.0 : m == 32 ? 30.0 : 36.0);
            if (rate > best) {
                best = rate;
                selected = m;
            }
        }
        return selected;
    }

    std::size_t bucket(int end) const noexcept {
        uint32_t h = 2166136261u;
        for (int j = end - 3; j <= end; ++j) {
            h = (h ^ static_cast<uint32_t>(ids_[j])) * 16777619u;
        }
        return (h ^ (h >> 16)) & (index_.size() - 1);
    }

public:
    std::array<int32_t, 8> hint{};
    int width = 0;
    int match = 0;
    int available = 0;
    int grafts = 0;
    int direct = 0;
    int wide = 0;
    int proposed = 0;
    int accepted = 0;
    int repairs = 0;
    int retained = 0;
    int short_hits = 0;
    double wide_ms = 0;
    double repair_ms = 0;
    using Clock = std::chrono::steady_clock;

    explicit HistoryLookup(int capacity, bool guard = false, bool probe = false,
                           bool expert_cache = false) :
        index_(capacity > 65536 ? 262144 : capacity > 8192 ? 65536 : 8192),
        guard_(guard), probe_(probe), expert_cache_(expert_cache) {
        ids_.reserve(static_cast<std::size_t>(capacity));
    }

    bool prepare(std::span<const int32_t> history, int32_t anchor, int max_rows) {
        const int n = static_cast<int>(history.size());
        if (response_start_ < 0) response_start_ = n;
        const int old = static_cast<int>(ids_.size());
        SEPPIA_CHECK(old <= n && (!old || ids_.back() == history[old - 1]),
                     "inconsistent committed lookup history");
        ids_.insert(ids_.end(), history.begin() + old, history.end());
        ids_.push_back(anchor);
        for (; indexed_ < n; ++indexed_) {
            auto& b = index_[bucket(indexed_)];
            b.ends[b.count++ & 3] = indexed_;
        }
        match = width = available = 0;
        group_ = -1;
        source_ = -1;
        if (n >= 3) {
            const auto& b = index_[bucket(n)];
            for (int i = 0; i < std::min(b.count, 4); ++i) {
                const int e = b.ends[(b.count - 1 - i) & 3];
                const int avail = n - e;
                if (avail < 4) continue;
                int ctx = 0;
                while (ctx < 32 && ctx <= e && ids_[n - ctx] == ids_[e - ctx]) ++ctx;
                if (ctx < 6) continue;
                if (ctx > match || (ctx == match && available < window_ && avail > available)) {
                    source_ = e;
                    match = ctx;
                    available = avail;
                }
            }
        }
        width = choose_width(max_rows);
        if (width && misses_ == k_miss_limit) {
            width = 0;
            ++deferred_;
        }
        if (probe_ && source_ != confirmed_) confirmed_rows_ = 0;
        if (width && probe_ && (source_ >= response_start_ || available > k_local_tokens) &&
            (expert_cache_ || width < 64 || confirmed_rows_ < k_confirm_rows)) {
            width = 0;
            ++probes_;
        }
        if (!width && match >= 12 && max_rows >= 8 && available >= 7) {
            width = 8;
            ++direct;
        }
        hint[0] = width ? -1 : std::min(16, match);
        if (match && !width) {
            for (int i = 1; i <= 7; ++i) hint[i] = i <= available ? ids_[source_ + i] : -1;
            ++grafts;
        }
        const bool send = !sent_ || hint[0] != last_mode_ || hint[0] > 0;
        sent_ = true;
        last_mode_ = hint[0];
        return send;
    }

    void fill(int32_t* dst) const {
        std::copy_n(ids_.begin() + source_ + 1, width - 1, dst);
    }

    void observe(int count, int32_t first) {
        if (probe_) {
            const bool full = width && count == width - 1;
            confirmed_ = full ? source_ + width : -1;
            confirmed_rows_ = full ? std::min(k_confirm_rows, confirmed_rows_ + width) : 0;
        }
        if (width == 8) {
            window_ = count == 7 ? 16 : 8;
            if (misses_ == k_miss_limit) {
                complete_copies_ = count == 7 ? complete_copies_ + 1 : 0;
                if (complete_copies_ == k_copy_goal) {
                    misses_ = complete_copies_ = 0;
                    ++resumed_;
                }
            }
            return;
        }
        if (!width) {
            complete_copies_ = 0;
            if (match && first == hint[1]) ++short_hits;
            window_ = 8;
            return;
        }
        if (guard_) misses_ = (count + 1) * 2 < width ? misses_ + 1 : 0;
        ++wide;
        proposed += width - 1;
        accepted += count;
        if (group_ >= 0) {
            runs_[group_].hits += count;
            runs_[group_].misses += count + 1 < width;
        }
        if (count + 1 == width) window_ = std::min(64, 2 * width);
        else if ((count + 1) * 2 < width) window_ = std::max(8, width / 2);
    }

    void report(int tokens) const {
        if (probe_) std::fprintf(stderr, "[tree-history] probes=%d\n", probes_);
        if (guard_)
            std::fprintf(stderr, "[tree-history] deferred=%d resumed=%d\n", deferred_, resumed_);
        std::fprintf(stderr, "[direct] %d %d\n", tokens, direct);
        std::fprintf(stderr, "[hybrid] %d %d %d %d %d %d %d %d %.3f %.3f\n",
                     tokens, grafts, short_hits, wide, proposed, accepted, repairs, retained,
                     wide_ms, repair_ms);
    }
};

}  // namespace seppia::models::qwen4
