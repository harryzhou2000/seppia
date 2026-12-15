#include "kernels/common/quant_blocks.cuh"
#include "l0_common.h"
#include "nn/moe.h"
#include "weights/repack_moe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = kernels::moe;
namespace cache = kernels::moe::cache;

void check_decode(GpuContext& gpu, const nn::MoE& mod, const nn::MoE& resident,
                  const cache::Table& t, const uint16_t* x) {
    if (gpu.facts.cc() != 89) return;
    const auto stream = gpu.stream.get();
    auto aux = cuda::OwnedStream::create(false);
    auto start = cuda::Event::create();
    auto done = cuda::Event::create();
    const auto policy = nn::moe_policy(gpu.facts, gpu.paths);
    const auto shape = mod.shape;
    constexpr int m = 8;
    const int n = m * shape.top_k;
    const auto wb = moe::workspace_bytes(policy, m, 0, shape);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    const moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    DeviceArray<int32_t> idx(n), slot(n), hits(n), misses(n);
    DeviceArray<uint16_t> act(n * shape.inter);
    DeviceArray<float> out(m * shape.hidden), terms(n * shape.hidden);
    std::vector<float> weights(n);
    for (int i = 0; i < n; ++i) weights[i] = static_cast<float>(i % 8 + 1) / 36.0f;
    DeviceArray<float> wt(weights);
    const moe::CachedDown cached{hits.get(), terms.get()};
    auto down = [&](const int32_t* routes, const kernels::Expert& ex) {
        moe::down(act.get(), m, routes, wt.get(), ex, nullptr, nullptr, out.get(), nullptr,
                  ws, policy, stream, shape);
    };
    auto step = [&](bool stage) {
        cache::remap(t, idx.get(), n, slot.get(), stream, {hits.get(), misses.get()});
        start.record(stream);
        start.wait(aux.get());
        auto plane = t;
        plane.plane_count = 1;
        cache::fill(plane, policy.sms, stream);
        moe::up(x, m, hits.get(), mod.experts, act.get(), policy, aux.get(), shape);
        if (stage) {
            moe::down_cached(moe::CachePass::stage, act.get(), m, slot.get(), wt.get(),
                             mod.experts, cached, out.get(), ws, policy, aux.get(), shape);
            act.poison_nan(aux.get());
        }
        start.record(stream);
        start.wait(aux.get());
        plane.planes[0] = t.planes[1];
        cache::fill(plane, policy.sms, stream);
        moe::up(x, m, misses.get(), mod.experts, act.get(), policy, aux.get(), shape);
        done.record(aux.get());
        done.wait(stream);
        if (stage) {
            moe::down_cached(moe::CachePass::merge, act.get(), m, slot.get(), wt.get(),
                             mod.experts, cached, out.get(), ws, policy, stream, shape);
        } else {
            down(slot.get(), mod.experts);
        }
    };
    auto bad = mod.experts;
    bad.w2_layout = kernels::ExpertLayout::row_major;
    SEPPIA_TEST_THROWS(moe::down_cached(moe::CachePass::stage, act.get(), m, idx.get(), wt.get(),
                                         bad, cached, out.get(), ws, policy, stream, shape),
                         std::runtime_error);
    for (bool stage : {false, true}) {
        cuda::Graph graph;
        for (int cut : {48, 23, 0, 7, 48}) {
            std::vector<int32_t> route(n);
            for (int i = 0; i < n; ++i) {
                const int e = i % 48;
                route[i] = e < cut ? e : t.slots + e;
            }
            idx.upload(route);
            counters.zero(stream);
            act.poison_nan(stream);
            moe::up(x, m, idx.get(), resident.experts, act.get(), policy, stream, shape);
            down(idx.get(), resident.experts);
            gpu.sync();
            const auto ref = out.download();
            SEPPIA_TEST_CHECK(std::all_of(ref.begin(), ref.end(), [](float v) {
                return std::isfinite(v);
            }));
            for (bool capture : {false, true}) {
                cache::seed(t, stream);
                act.poison_nan(stream);
                out.poison_nan(stream);
                terms.poison_nan(stream);
                scratch.poison_nan(stream);
                if (!capture) {
                    step(stage);
                } else {
                    if (!graph.is_ready()) {
                        graph.capture(stream, [&] { step(stage); });
                        graph.instantiate(stream);
                    }
                    graph.launch(stream);
                }
                gpu.sync();
                const auto got = out.download();
                SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got.data(), out.bytes()) == 0);
                const auto counts = counters.download();
                SEPPIA_TEST_CHECK(std::all_of(counts.begin(), counts.end(),
                                               [](auto v) { return v == 0; }));
                const auto mask = hits.download();
                const auto saved = terms.download();
                for (int i = 0; i < n; ++i) {
                    const bool hit = route[i] < t.slots;
                    SEPPIA_TEST_EQ(mask[i] >= 0, hit);
                    for (int j = 0; j < shape.hidden; ++j) {
                        SEPPIA_TEST_EQ(std::isfinite(saved[i * shape.hidden + j]), stage && hit);
                    }
                }
            }
        }
    }
    cache::seed(t, stream);
    gpu.sync();
}

void compare_prefill(GpuContext& gpu, bool packed) {
    constexpr int tokens = 512;
    const int hidden = packed ? 2048 : 512;
    const int inter = packed ? 512 : 256;
    const int experts = packed ? 256 : 128;
    const int slots = packed ? 64 : 24;
    const int blocks = hidden * inter / 256;
    const auto stream = gpu.stream.get();
    auto aux = cuda::OwnedStream::create(false);
    auto consumed = cuda::Event::create();
    auto ready = cuda::Event::create();
    const nn::MoE::PrefillStream pipeline{aux.get(), consumed, ready};

    Rng rng{171};
    std::vector<kernels::BlockIQ4_XS> up(experts * 2 * blocks);
    std::vector<kernels::BlockQ4_K> down(experts * blocks);
    for (auto& b : up) {
        b.d = f32_to_f16(0.00002f);
        b.scales_h = static_cast<uint16_t>(rng.next());
        for (auto& s : b.scales_l) s = static_cast<uint8_t>(rng.next());
        for (auto& q : b.qs) q = static_cast<uint8_t>(rng.next());
    }
    for (auto& b : down) {
        b.d = f32_to_f16(0.00008f);
        b.dmin = f32_to_f16(0.0005f);
        for (auto& s : b.scales) s = static_cast<uint8_t>(rng.next());
        for (auto& q : b.qs) q = static_cast<uint8_t>(rng.next());
    }
    if (packed) {
        weights::repack_moe_s8tc_host_inplace(up.data(), experts, 2 * inter, hidden,
                                               weights::ExpertFormat::iq4_xs);
        weights::repack_moe_s8tc_host_inplace(down.data(), experts, hidden, inter,
                                               weights::ExpertFormat::q4_k);
    }
    DeviceArray<kernels::BlockIQ4_XS> all_up(up), cached_up(slots * 2 * blocks);
    DeviceArray<kernels::BlockQ4_K> all_down(down), cached_down(slots * blocks);
    auto host_up = cuda::try_map(all_up.bytes());
    auto host_down = cuda::try_map(all_down.bytes());
    SEPPIA_TEST_CHECK(host_up && host_down);
    std::memcpy(host_up->data(), up.data(), all_up.bytes());
    std::memcpy(host_down->data(), down.data(), all_down.bytes());
    cuda::DeviceBuffer table(cache::bytes(experts, slots));
    auto t = cache::bind(table.data(), experts, slots);
    t.planes[0] = {static_cast<const std::byte*>(host_up->device_ptr()),
                   reinterpret_cast<std::byte*>(cached_up.get()), all_up.bytes() / experts};
    t.planes[1] = {static_cast<const std::byte*>(host_down->device_ptr()),
                   reinterpret_cast<std::byte*>(cached_down.get()), all_down.bytes() / experts};
    t.plane_count = 2;
    cache::seed(t, stream);

    nn::MoE mod{};
    mod.facts = &gpu.facts;
    mod.paths = &gpu.paths;
    mod.shape = {hidden, inter, experts, 8, false};
    mod.experts.w13 = cached_up.get();
    mod.experts.w2 = cached_down.get();
    mod.experts.w13_format = weights::ExpertFormat::iq4_xs;
    mod.experts.w2_format = weights::ExpertFormat::q4_k;
    mod.experts.gate_up = weights::GateUpLayout::split;
    if (packed) {
        mod.experts.w13_layout = weights::ExpertLayout::s8tc_16x256;
        mod.experts.w2_layout = weights::ExpertLayout::s8tc_16x256;
    }

    std::vector<uint16_t> x(tokens * hidden);
    for (auto& v : x) v = f32_to_bf16(static_cast<float>(rng.uniform(-0.5, 0.5)));
    DeviceArray<uint16_t> in(x), out(x.size());
    DeviceArray<float> router(tokens * experts);
    const nn::Tensor<const __nv_bfloat16> input{reinterpret_cast<const __nv_bfloat16*>(in.get()),
                                              tokens, hidden};
    const nn::Tensor<__nv_bfloat16> output{reinterpret_cast<__nv_bfloat16*>(out.get()), tokens,
                                         hidden};
    auto run = [&](nn::Ctx& c, const nn::MoE::PrefillStream* pipe) {
        mod.prefill(c, input, router.get(), output, {}, &t, true, pipe);
    };
    auto serial = nn::Ctx::measure();
    auto parallel = nn::Ctx::measure();
    run(serial, nullptr);
    run(parallel, &pipeline);
    SEPPIA_TEST_CHECK(parallel.peak_bytes > serial.peak_bytes);
    cuda::DeviceBuffer arena(parallel.peak_bytes);
    auto resident = mod;
    resident.experts.w13 = all_up.get();
    resident.experts.w2 = all_down.get();
    if (packed) check_decode(gpu, mod, resident, t, in.get());
    auto compute = [&](const nn::MoE::PrefillStream* pipe) {
        const auto bytes = pipe ? parallel.peak_bytes : serial.peak_bytes;
        auto c = nn::Ctx::over(arena.data(), bytes, stream);
        for (int i = 0; i < 3; ++i) {
            CUDA_CHECK(cudaMemsetAsync(arena.data(), 0xff, bytes, stream));
            out.poison_nan(stream);
            run(c, pipe);
        }
        gpu.sync();
        return out.download();
    };
    for (int active : {slots, slots + 1, slots + 32, slots + 65, experts, -1}) {
        const int start = active < 0 ? slots : 0;
        const int span = active < 0 ? experts - slots : active;
        std::vector<float> scores(tokens * experts, -20.0f);
        for (int i = 0; i < tokens; ++i) {
            for (int j = 0; j < 8; ++j) {
                scores[i * experts + start + (i + j) % span] = 0.1f * static_cast<float>(j);
            }
        }
        router.upload(scores);
        auto c = nn::Ctx::over(arena.data(), arena.bytes(), stream);
        out.poison_nan(stream);
        resident.prefill(c, input, router.get(), output, {}, nullptr, true);
        gpu.sync();
        const auto ref = out.download();
        SEPPIA_TEST_CHECK(std::all_of(ref.begin(), ref.end(), [](uint16_t v) {
            return std::isfinite(bf16_to_f32(v));
        }));
        SEPPIA_TEST_CHECK(std::any_of(ref.begin(), ref.end(), [](uint16_t v) { return v != 0; }));
        SEPPIA_TEST_CHECK(ref == compute(nullptr));
        SEPPIA_TEST_CHECK(ref == compute(&pipeline));
        if (packed && active == experts) {
            cuda::Graph graph;
            for (int live : {slots, slots - 33, slots}) {
                cache::resize(t, live, stream);
                auto captured = nn::Ctx::over(arena.data(), arena.bytes(), stream);
                if (!graph.is_ready() || live < slots) {
                    graph.reset();
                    graph.capture(stream, [&] { run(captured, &pipeline); });
                    graph.instantiate(stream);
                }
                out.poison_nan(stream);
                graph.launch(stream);
                gpu.sync();
                SEPPIA_TEST_CHECK(ref == out.download());
            }
        }
    }
}

}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nn_moe_prefill", [] {
        GpuContext gpu;
        compare_prefill(gpu, false);
        compare_prefill(gpu, true);
    });
}
