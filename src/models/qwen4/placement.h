#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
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

    std::size_t bytes(int slots) const noexcept;
    std::vector<int> distribute(std::span<int32_t> counts, std::size_t limit) const;
};

constexpr int layer_slots(int target, int floor, int uniform, int cap) noexcept {
    return uniform > floor ? floor + (cap - floor) * (target - floor) / (uniform - floor) : floor;
}

struct Plan {
    std::vector<int> slots;
    std::size_t host_bytes = 0;
    std::size_t backed_bytes = 0;
    std::size_t target_bytes = 0;
    int experts = 0;
    int host_layers = 0;
    int cache_layers = 0;
    bool infeasible = false;

    int slots_of(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < slots.size()
                   ? slots[static_cast<std::size_t>(layer)]
                   : experts;
    }
    bool is_host(int layer) const noexcept { return slots_of(layer) == 0; }
    bool is_cached(int layer) const noexcept {
        const int s = slots_of(layer);
        return s > 0 && s < experts;
    }
};

inline constexpr std::size_t k_runtime_reserve_bytes = std::size_t{768} << 20;
inline constexpr std::size_t k_spec_reserve_bytes = std::size_t{768} << 20;
inline constexpr std::size_t k_vmm_plane_overhead_per_layer_bytes = std::size_t{10} << 20;

constexpr std::size_t reserve_bytes(std::size_t non_expert_bytes, std::size_t kv_bytes,
                                    bool has_spec) noexcept {
    return non_expert_bytes + kv_bytes + k_runtime_reserve_bytes +
           (has_spec ? k_spec_reserve_bytes : std::size_t{0});
}

Plan plan(std::span<const std::size_t> expert_bytes, int experts, int min_slots,
          std::size_t resident_bytes, std::size_t budget_bytes,
          std::optional<std::size_t> host_request_bytes,
          std::size_t max_host_pin_bytes = std::numeric_limits<std::size_t>::max());

}  // namespace seppia::models::qwen4::moe_host
