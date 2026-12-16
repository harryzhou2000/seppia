#include "models/qwen4/offload.h"

#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <functional>

namespace seppia::models::qwen4::moe_host {

Schedule parse_schedule(std::string_view value) {
    if (value.empty() || value == "off") return Schedule::off;
    if (value == "prefill") return Schedule::prefill;
    if (value == "overlap") return Schedule::overlap;
    if (value == "frequency") return Schedule::frequency;
    if (value == "adaptive") return Schedule::adaptive;
    parse::fail("SEPPIA_QWEN4_OFFLOAD", value,
                "expected off, prefill, overlap, frequency or adaptive");
}

std::size_t CacheBudget::bytes(int slots) const noexcept {
    const auto n = static_cast<std::size_t>(fetch + slots);
    return math::align_up(n * gate_stride, page) + math::align_up(n * down_stride, page);
}

std::vector<int> CacheBudget::distribute(std::span<int32_t> counts, std::size_t limit) const {
    if (experts <= 0 || uniform <= radius || radius <= 0 || fetch < 0 ||
        fetch + uniform + radius >= experts ||
        gate_stride == 0 || down_stride == 0 || page == 0 || counts.empty()) {
        return {};
    }
    const auto e = static_cast<std::size_t>(experts);
    const auto layers = counts.size() / e;
    if (counts.size() % e != 0 || bytes(uniform - radius) > limit / layers) return {};
    for (std::size_t i = 0; i < layers; ++i) {
        auto row = counts.subspan(i * e, e);
        std::sort(row.begin(), row.end(), std::greater<>());
    }

    std::vector<int> slots(layers, uniform - radius);
    std::size_t remaining = limit - layers * bytes(uniform - radius);
    for (std::size_t n = 0; n < layers * static_cast<std::size_t>(radius); ++n) {
        std::size_t best = layers;
        int32_t highest = -1;
        for (std::size_t i = 0; i < layers; ++i) {
            const int s = slots[i];
            if (s == uniform + radius || bytes(s + 1) - bytes(s) > remaining) continue;
            const auto hits = counts[i * e + static_cast<std::size_t>(s)];
            if (best == layers || hits > highest || (hits == highest && s < slots[best])) {
                best = i;
                highest = hits;
            }
        }
        if (best == layers) break;
        const int s = slots[best]++;
        remaining -= bytes(s + 1) - bytes(s);
    }

    if (bytes(uniform) <= limit / layers) {
        int64_t gain = 0;
        for (std::size_t i = 0; i < layers; ++i) {
            const auto row = counts.subspan(i * e, e);
            for (int j = uniform; j < slots[i]; ++j) gain += row[static_cast<std::size_t>(j)];
            for (int j = slots[i]; j < uniform; ++j) gain -= row[static_cast<std::size_t>(j)];
        }
        if (gain <= 0) std::fill(slots.begin(), slots.end(), uniform);
    }
    return slots;
}

}  // namespace seppia::models::qwen4::moe_host
