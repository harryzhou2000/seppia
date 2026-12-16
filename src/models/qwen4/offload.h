#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::qwen4::moe_host {

enum class Schedule : std::uint8_t { off, prefill, overlap, frequency, adaptive };

Schedule parse_schedule(std::string_view value);
inline constexpr int k_pipeline_min_rows = 512;

struct CacheBudget {
    int experts;
    int uniform;
    int radius;
    std::size_t gate_stride;
    std::size_t down_stride;
    std::size_t page;
    int fetch = 0;

    std::size_t bytes(int slots) const noexcept;
    std::vector<int> distribute(std::span<int32_t> counts, std::size_t limit) const;
};

constexpr int layer_slots(int target, int floor, int uniform, int cap) noexcept {
    return uniform > floor ? floor + (cap - floor) * (target - floor) / (uniform - floor) : floor;
}

}  // namespace seppia::models::qwen4::moe_host
