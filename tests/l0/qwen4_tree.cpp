#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/hybrid_head.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/ple.h"

#include <array>
#include <chrono>
#include <fstream>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
using namespace seppia::models::qwen4::kernels_q4;

void test_decisions(GpuContext& ctx) {
    constexpr int trees = 5040;
    constexpr int batches = trees * 8;
    std::vector<int32_t> tokens(8 * batches), targets(8 * batches);
    std::vector<uint32_t> paths(8 * batches);
    for (int i = 0; i < batches; ++i) {
        const int base = 8 * i;
        int shape = i / 8;
        tokens[base] = 100;
        for (int j = 1; j < 8; ++j) {
            const int parent = shape % j;
            shape /= j;
            const auto depth = ((paths[base + parent] >> 24) & 7) + 1;
            paths[base + j] = (paths[base + parent] & 0xffffffu) |
                (static_cast<unsigned>(j) << (3 * depth)) | (depth << 24) |
                (static_cast<unsigned>(parent) << 27);
            if (parent != j - 1) paths[base + parent] |= 1u << 30;
            tokens[base + j] = 100 + j;
        }
        if (i & 1) paths[base] |= 1u << 31;
        for (int child = i % 8; child != 0;) {
            const int parent = (paths[base + child] >> 27) & 7;
            targets[base + parent] = tokens[base + child];
            child = parent;
        }
    }
    DeviceArray<int32_t> ids(tokens), argmax(targets);
    DeviceArray<uint32_t> packed(paths);
    DeviceArray<TreeResult> results(batches);
    for (int stop = 0; stop <= 8; ++stop) {
        TreeLimits limits{};
        limits.stop_count = stop ? 1 : 0;
        limits.stops[0] = stop == 8 ? 0 : 100 + stop;
        limits.position = 105;
        limits.remaining = 8;
        limits.context = 8;
        decide_tree(ids.get(), packed.get(), argmax.get(), limits, results.get(),
                    ctx.stream.get(), batches);
        ctx.sync();
        const auto host = results.download();
        for (int i = 0; i < batches; ++i) {
            const auto& result = host[i];
            const auto path = paths[8 * i + i % 8];
            const int depth = (path >> 24) & 7;
            int d = 0;
            for (; d < depth; ++d) {
                const int expected = 100 + ((path >> (3 * (d + 1))) & 7);
                SEPPIA_TEST_CHECK(result.tokens[d] == expected);
                if (stop && expected == limits.stops[0]) break;
            }
            const int winner = (path >> (3 * d)) & 7;
            SEPPIA_TEST_CHECK(result.accepted == depth && result.emitted == d + 1);
            SEPPIA_TEST_CHECK(result.winner == winner && result.carry == (winner != 7));
            SEPPIA_TEST_CHECK(result.path == (paths[8 * i + winner] | ((static_cast<unsigned>(i) & 1u) << 31u)));
            SEPPIA_TEST_CHECK(result.anchor == targets[8 * i + winner]);
            SEPPIA_TEST_CHECK(result.next_pos == 106 + d);
            SEPPIA_TEST_CHECK(result.stop == (d < depth || stop == 8));
            SEPPIA_TEST_CHECK(result.length == (d == 7) && result.ctx_limit == (d == 7));
        }
    }
}

void test_head(GpuContext& ctx) {
    constexpr int rows = 248320;
    constexpr int cols = 2048;
    constexpr int period = 257;
    constexpr int chunks = cols / 256;
    LockGen gen(173);
    std::vector<kernels::BlockQ6_K> pattern(period * chunks);
    for (auto& block : pattern) {
        block.d = f32_to_f16(0.002f + 0.001f * gen.unit());
        for (auto& v : block.ql) v = static_cast<uint8_t>(gen.next());
        for (auto& v : block.qh) v = static_cast<uint8_t>(gen.next());
        for (auto& v : block.scales) v = static_cast<int8_t>(static_cast<int>(gen.next() % 127) - 63);
    }
    auto input = gen.vec(8 * cols, 0.5f);
    std::fill_n(input.begin() + 7 * cols, cols, 0.0f);
    DeviceArray<uint16_t> x(to_bf16(input));
    DeviceArray<kernels::BlockQ6_K> blocks(rows * chunks);
    DeviceArray<float> logits(8 * rows), workspace(2 * rows);
    DeviceArray<int32_t> ids(8);
    const auto stream = ctx.stream.get();
    CUDA_CHECK(cudaMemcpyAsync(blocks.get(), pattern.data(), pattern.size() * sizeof(pattern[0]),
                               cudaMemcpyHostToDevice, stream));
    for (std::size_t n = pattern.size(); n < blocks.count(); n *= 2) {
        const auto bytes = std::min(n, blocks.count() - n) * sizeof(pattern[0]);
        CUDA_CHECK(cudaMemcpyAsync(blocks.get() + n, blocks.get(), bytes, cudaMemcpyDeviceToDevice,
                                   stream));
    }
    const weights::Dense head{blocks.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::q6_k};
    kernels::dense::gemv(x.get(), 8, cols, head, logits.get(), ctx.facts, ctx.paths, stream);
    kernels::dense::tree_head_argmax(x.get(), head, workspace.get(), ids.get(), stream);
    ctx.sync();
    const auto ref = logits.download();
    const auto fused = workspace.download();
    const auto got = ids.download();
    SEPPIA_TEST_CHECK(std::equal(ref.begin(), ref.begin() + rows, fused.begin()));
    for (int i = 0; i < 8; ++i) {
        const auto begin = ref.begin() + i * rows;
        const auto best = std::max_element(begin, begin + rows);
        SEPPIA_TEST_CHECK(best - begin < period && *best == best[period]);
        SEPPIA_TEST_CHECK(got[i] == best - begin);
    }
    SEPPIA_TEST_CHECK(got[7] == 0);
}

void test_ple(GpuContext& ctx, const char* model, const char* tape) {
    namespace q4 = seppia::models::qwen4;
    auto params = q4::PleParams::from_config(ModelConfig::qwen4_35b_a3b());
    q4::PleHostTable table;
    cuda::ReadOnlyRegistration registration;
    TreePleView view{};
    std::vector<uint32_t> fake;
    DeviceArray<uint32_t> synthetic;
    if (model) {
        const checkpoint::Bundle bundle(model);
        params = q4::PleParams::from_bundle(ModelConfig::qwen4_35b_a3b(), bundle);
        SEPPIA_TEST_CHECK(table.load_from_bundle(params, bundle));
        table.wait_prefault();
        SEPPIA_TEST_CHECK(table.contiguous_data() && table.row_bytes() == 72);
        std::string error;
        if (!registration.try_register(table.contiguous_data(), table.total_rows() * 72,
                                       std::size_t{4} << 30, error)) throw std::runtime_error(error);
        view.table = static_cast<const uint32_t*>(registration.device_ptr());
    } else {
        fake.resize(16 * 8192 * 18);
        std::iota(fake.begin(), fake.end(), 1u);
        synthetic = DeviceArray<uint32_t>(fake);
        view.table = synthetic.get();
        for (int h = 0; h < 16; ++h) {
            params.head_offsets[h] = 8192 * h;
            params.head_vocab_sizes[h] = 8192;
        }
    }
    view.mapped_heads = 16;
    view.eos = params.eos_token_id;
    std::copy_n(params.multipliers.begin(), 3, view.multipliers);
    std::copy_n(params.head_offsets.begin(), 16, view.offsets);
    std::copy_n(params.head_vocab_sizes.begin(), 16, view.sizes);
    for (int h = 0; h < 16; ++h) {
        SEPPIA_TEST_CHECK(view.sizes[h] > 0);
        if (model) SEPPIA_TEST_CHECK(static_cast<uint64_t>(view.offsets[h]) + view.sizes[h]
                                      <= table.total_rows());
    }

    const int batches = tape ? 512 : 64;
    std::vector<int32_t> ids(8 * batches);
    std::vector<uint32_t> paths(ids.size());
    std::ifstream input;
    if (tape) input.open(tape);
    std::vector<int32_t> row_ids(ids.size() * 16);
    std::vector<uint32_t> reference(row_ids.size() * 18);
    std::array<int32_t, 10> ancestors{};
    for (int b = 0; b < batches; ++b) {
        const int base = 8 * b;
        int shape = (b * 137) % 5040;
        ancestors[0] = b ? ids[base - 2] : -1;
        ancestors[1] = b ? ids[base - 1] : view.eos;
        for (int i = 0; i < 8; ++i) {
            if (tape) {
                input >> ids[base + i];
                SEPPIA_TEST_CHECK(input && ids[base+i] >= 0 && ids[base+i] < 248320);
            } else {
                ids[base + i] = i == 2 ? view.eos : (b * 311 + i * 4096) % 248000;
            }
            const int parent = i ? shape % i : 0;
            if (i) shape /= i;
            const int depth = i ? ((paths[base + parent] >> 24) & 7) + 1 : 0;
            const uint32_t path = (paths[base + parent] & 0xffffffu) |
                (static_cast<unsigned>(i) << (3 * depth)) | (depth << 24) | (parent << 27);
            paths[base + i] = path;
            for (int d = 0; d < depth; ++d) ancestors[2 + d] = ids[base + ((path >> (3*d)) & 7)];
            q4::hash_tokens(params, {ids.data() + base + i, 1},
                {ancestors.data(), static_cast<std::size_t>(2 + depth)},
                {row_ids.data() + (base + i) * 16, 16});
        }
    }
    DeviceArray<int32_t> tokens(ids);
    DeviceArray<uint32_t> packed(paths), out(reference.size());
    DeviceArray<uint32_t> cache(TreePleView::cache_bytes / 4);
    const auto gather = [&](int b) {
        const int base = 8 * b;
        view.prior[0] = b ? ids[base - 1] : view.eos;
        view.prior[1] = b ? ids[base - 2] : -1;
        gather_tree_ple(view, tokens.get() + base, packed.get() + base, 8,
                        out.get() + base * 16 * 18, ctx.stream.get());
    };
    if (model) {
        table.gather_rows_raw(row_ids, reinterpret_cast<std::byte*>(reference.data()));
    } else {
        for (std::size_t i = 0; i < row_ids.size(); ++i)
            std::copy_n(fake.data() + row_ids[i] * 18, 18, reference.data() + i * 18);
    }
    for (int mode = 0; mode < 2; ++mode) {
        view.cache = mode ? cache.get() : nullptr;
        for (int b = 0; b < batches; ++b) gather(b);
        ctx.sync();
        SEPPIA_TEST_CHECK(out.download() == reference);
        if (!model) continue;
        if (mode) CUDA_CHECK(cudaMemsetAsync(cache.get(), 0, 16 * 4, ctx.stream.get()));
        constexpr int reps = 16;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i)
            for (int b = 0; b < batches; ++b) gather(b);
        ctx.sync();
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / (batches * reps);
        SEPPIA_TEST_CHECK(out.download() == reference);
        const auto data = cache.download();
        const auto hits = std::accumulate(data.begin(), data.begin() + 16, 0u);
        std::printf("PLE cache=%d groups=%d rows=%d hits=%u us/group=%.3f\n",
                    mode, batches * reps, batches * reps * 128, hits, us);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return 77;
    GpuContext ctx;
    return seppia::test::run("qwen4_tree", [&] {
        test_decisions(ctx);
        test_head(ctx);
        test_ple(ctx, argc > 1 ? argv[1] : nullptr, argc > 2 ? argv[2] : nullptr);
    });
}
