#pragma once

#include "core/parse.h"

#include <string_view>

namespace seppia::models::qwen4 {

struct TreeRank {
    float temperature = 1.25f;
    float decay = 0.95f;
    int width = 4;

    static TreeRank greedy(std::string_view value) {
        if (value.empty()) return {};
        constexpr auto key = "SEPPIA_QWEN4_TREE_RANK";
        const auto fields = parse::split(value);
        if (fields.size() != 3) parse::fail(key, value, "expected temperature,decay,width");
        TreeRank rank{parse::number<float>(key, value, fields[0]),
                      parse::number<float>(key, value, fields[1]),
                      parse::number<int>(key, value, fields[2])};
        if (rank.temperature < 0.25f || rank.temperature > 3.0f ||
            rank.decay < 0.25f || rank.decay > 1.5f || rank.width < 2 || rank.width > 7) {
            parse::fail(key, value, "expected temperature 0.25..3, decay 0.25..1.5, width 2..7");
        }
        return rank;
    }
};

}  // namespace seppia::models::qwen4
