#pragma once

#include "models/common/suffix.h"

#include <algorithm>

namespace seppia::draft {

struct CopyWindow {
    enum class Mode { stock, fit, guard, backoff };
    Mode mode = Mode::stock;
    int misses = 0;
    int complete = 0;

    constexpr bool use_fitted_width() const noexcept {
        return mode == Mode::fit || mode == Mode::guard || (mode == Mode::backoff && misses >= 2);
    }

    constexpr int select(const SuffixWideMatch& match, int cap) const noexcept {
        if (match.match_len < 12) return 0;
        const int available = std::min(cap, match.count);
        if (misses < 2) {
            for (int k : {63, 31, 15}) {
                if (available >= k) return k;
            }
        }
        return available >= 7 ? 7 : 0;
    }

    constexpr void observe(int proposed, int accepted) noexcept {
        if (mode != Mode::guard && mode != Mode::backoff) return;
        if (proposed >= 15) {
            misses = 2 * (accepted + 1) < proposed + 1 ? std::min(2, misses + 1) : 0;
        }
        if (misses < 2) return;
        complete = proposed == 7 && accepted == 7 ? complete + 1 : 0;
        if (complete == 4) *this = CopyWindow{mode};
    }
};

}  // namespace seppia::draft
