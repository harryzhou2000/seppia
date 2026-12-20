#include "core/convert.h"
#include "core/memory.h"
#include "kernels/common/slot_input.h"
#include "l0_common.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/ple.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

constexpr int8_t k_iq4nl_vals[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

float fp8_e4m3_to_f32_ref(uint8_t b) noexcept {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

uint16_t ref_dequant_elem_bf16(weights::Storage st, const uint8_t* bp, int off,
                               float fp8_scale) noexcept {
    auto load_u16 = [](const uint8_t* p) noexcept {
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    auto load_u32 = [](const uint8_t* p) noexcept {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    switch (st) {
        case weights::Storage::f32: {
            float v = 0.0f;
            std::memcpy(&v, bp + off * 4, sizeof(v));
            return seppia::f32_to_bf16(v);
        }
        case weights::Storage::f16:
            return seppia::f32_to_bf16(seppia::f16_to_f32(load_u16(bp + off * 2)));
        case weights::Storage::bf16:
            return load_u16(bp + off * 2);
        case weights::Storage::fp8_e4m3:
            return seppia::f32_to_bf16(fp8_e4m3_to_f32_ref(bp[off]) * fp8_scale);
        case weights::Storage::q4_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int>(nib) - 8) * d);
        }
        case weights::Storage::q4_1: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const float m = seppia::f16_to_f32(load_u16(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(std::fmaf(static_cast<float>(nib), d, m));
        }
        case weights::Storage::q5_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint32_t qh = load_u32(bp + 2);
            const uint8_t qb = bp[6 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int>(nib | xh) - 16) * d);
        }
        case weights::Storage::q5_1: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const float m = seppia::f16_to_f32(load_u16(bp + 2));
            const uint32_t qh = load_u32(bp + 4);
            const uint8_t qb = bp[8 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return seppia::f32_to_bf16(std::fmaf(static_cast<float>(nib | xh), d, m));
        }
        case weights::Storage::q8_0: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            return seppia::f32_to_bf16(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        }
        case weights::Storage::iq4_nl: {
            const float d = seppia::f16_to_f32(load_u16(bp));
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return seppia::f32_to_bf16(static_cast<float>(k_iq4nl_vals[nib]) * d);
        }
        default:
            return 0u;
    }
}

std::vector<uint8_t> build_random_ple_table(weights::Storage st, int total_rows, int head_dim,
                                            Rng& rng) {
    const std::size_t row_bytes = *weights::storage_bytes(st, static_cast<std::size_t>(head_dim));
    const int n_blocks = head_dim / 32;
    const std::size_t blk_bytes = row_bytes / static_cast<std::size_t>(n_blocks);
    std::vector<uint8_t> raw(static_cast<std::size_t>(total_rows) * row_bytes, 0u);

    auto write_u16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); };

    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* bp = raw.data() + static_cast<std::size_t>(r) * row_bytes +
                          static_cast<std::size_t>(b) * blk_bytes;
            const float d = static_cast<float>(0.02 + 0.05 * std::fabs(rng.normal()));
            const float m = static_cast<float>(0.15 * rng.normal());
            switch (st) {
                case weights::Storage::f32:
                    for (int i = 0; i < 32; ++i) {
                        const float v = static_cast<float>(rng.normal());
                        std::memcpy(bp + i * 4, &v, sizeof(v));
                    }
                    break;
                case weights::Storage::f16:
                    for (int i = 0; i < 32; ++i) {
                        write_u16(bp + i * 2, seppia::f32_to_f16(static_cast<float>(rng.normal())));
                    }
                    break;
                case weights::Storage::bf16:
                    for (int i = 0; i < 32; ++i) {
                        write_u16(bp + i * 2, seppia::f32_to_bf16(static_cast<float>(rng.normal())));
                    }
                    break;
                case weights::Storage::fp8_e4m3:
                    for (int i = 0; i < 32; ++i) {
                        uint8_t byte = static_cast<uint8_t>(rng.next() & 0xFFu);
                        if ((byte & 0x7Fu) == 0x7Fu) byte = 0x38u;
                        bp[i] = byte;
                    }
                    break;
                case weights::Storage::q4_0:
                case weights::Storage::iq4_nl:
                    write_u16(bp, seppia::f32_to_f16(d));
                    for (int i = 0; i < 16; ++i) bp[2 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q4_1:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u16(bp + 2, seppia::f32_to_f16(m));
                    for (int i = 0; i < 16; ++i) bp[4 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q5_0:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u32(bp + 2, static_cast<uint32_t>(rng.next()));
                    for (int i = 0; i < 16; ++i) bp[6 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q5_1:
                    write_u16(bp, seppia::f32_to_f16(d));
                    write_u16(bp + 2, seppia::f32_to_f16(m));
                    write_u32(bp + 4, static_cast<uint32_t>(rng.next()));
                    for (int i = 0; i < 16; ++i) bp[8 + i] = static_cast<uint8_t>(rng.next());
                    break;
                case weights::Storage::q8_0:
                    write_u16(bp, seppia::f32_to_f16(d));
                    for (int i = 0; i < 32; ++i) bp[2 + i] = static_cast<uint8_t>(rng.next());
                    break;
                default:
                    break;
            }
        }
    }
    return raw;
}

void test_ple_uva_storage_matrix(Stream stream) {
    constexpr std::array<weights::Storage, 10> k_storages = {
        weights::Storage::f32,      weights::Storage::f16,  weights::Storage::bf16,
        weights::Storage::fp8_e4m3, weights::Storage::q4_0, weights::Storage::q4_1,
        weights::Storage::q5_0,     weights::Storage::q5_1, weights::Storage::q8_0,
        weights::Storage::iq4_nl,
    };

    Rng rng(440);
    for (int head_dim : {128, 64}) {
        q4::PleParams pp{};
        pp.layer_idx = 0;
        pp.ngram_size = 3;
        pp.heads_per_ngram = 4;
        pp.n_heads = 8;
        pp.embed_dim = pp.n_heads * head_dim;
        pp.head_dim = head_dim;
        pp.conv_k = 4;
        pp.eos_token_id = 2;
        pp.image_token_id = 3;
        pp.multipliers[0] = 0x9E3779B97F4A7C15ULL | 1ULL;
        pp.multipliers[1] = 0xBF58476D1CE4E5B9ULL | 1ULL;
        pp.multipliers[2] = 0x94D049BB133111EBULL | 1ULL;
        uint32_t offset = 0;
        const std::array<uint32_t, 8> primes = {17, 19, 23, 29, 31, 37, 41, 43};
        for (int h = 0; h < pp.n_heads; ++h) {
            pp.head_offsets[static_cast<std::size_t>(h)] = offset;
            pp.head_vocab_sizes[static_cast<std::size_t>(h)] = primes[static_cast<std::size_t>(h)];
            offset += primes[static_cast<std::size_t>(h)];
        }
        pp.total_rows = offset;

        q4k::PleDeviceParams dp{};
        for (int i = 0; i < q4::k_max_ple_ngram; ++i) {
            dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
        }
        for (int h = 0; h < q4::k_max_ple_heads; ++h) {
            dp.head_vocab_sizes[h] = pp.head_vocab_sizes[static_cast<std::size_t>(h)];
            dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
        }
        dp.total_rows = pp.total_rows;
        dp.ngram_size = pp.ngram_size;
        dp.heads_per_ngram = pp.heads_per_ngram;
        dp.n_heads = pp.n_heads;
        dp.head_dim = pp.head_dim;
        dp.eos_token_id = pp.eos_token_id;
        dp.fallback_token_id = pp.image_token_id;
        dp.fp8_scale = 0.75f;

        const std::vector<int32_t> tokens = {11, 27, 2, 42, -1, 99};
        const std::vector<int32_t> prev = {5, 8};
        std::vector<int32_t> cpu_rows(tokens.size() * static_cast<std::size_t>(pp.n_heads));
        q4::hash_tokens(pp, tokens, prev, cpu_rows);

        DeviceArray<int32_t> d_tokens(tokens);
        DeviceArray<int32_t> d_prev(prev);

        const std::vector<int32_t> batch_tokens = {11, 27, 42, 99, 77};
        const std::vector<int32_t> slot_prev = {
            5, 8, 0, 0,
            13, 17, 0, 0,
        };
        const std::array<kernels::SlotInput, 2> slot_inputs{{
            {.slot_id = 0, .seq_tokens = 2, .draft_tokens = 2, .offset_rows = 0},
            {.slot_id = 1, .seq_tokens = 2, .draft_tokens = 1, .offset_rows = 3},
        }};
        std::vector<int32_t> slot_cpu_rows(batch_tokens.size() *
                                           static_cast<std::size_t>(pp.n_heads));
        q4::hash_tokens(pp, std::span<const int32_t>(batch_tokens.data(), 3),
                        std::span<const int32_t>(slot_prev.data(), 2),
                        std::span<int32_t>(slot_cpu_rows.data(), 3u * pp.n_heads));
        q4::hash_tokens(pp, std::span<const int32_t>(batch_tokens.data() + 3, 2),
                        std::span<const int32_t>(slot_prev.data() + 4, 2),
                        std::span<int32_t>(slot_cpu_rows.data() + 3u * pp.n_heads, 2u * pp.n_heads));

        DeviceArray<int32_t> d_batch_tokens(batch_tokens);
        DeviceArray<int32_t> d_slot_prev(slot_prev);
        DeviceArray<kernels::SlotInput> d_slots{std::span<const kernels::SlotInput>(slot_inputs)};

        for (weights::Storage st : k_storages) {
            SEPPIA_TEST_CHECK(q4k::supports_ple_uva_storage(st));
            const std::size_t row_bytes = q4::storage_row_bytes(st, head_dim);
            SEPPIA_TEST_EQ(row_bytes, *weights::storage_bytes(st, static_cast<std::size_t>(head_dim)));

            const std::vector<uint8_t> table =
                build_random_ple_table(st, static_cast<int>(pp.total_rows), head_dim, rng);
            DeviceArray<uint8_t> d_table(table);

            const int n_blocks = head_dim / 32;
            const std::size_t blk_bytes = row_bytes / static_cast<std::size_t>(n_blocks);

            const std::size_t solo_elems = tokens.size() * static_cast<std::size_t>(pp.embed_dim);
            DeviceArray<uint16_t> d_out(solo_elems);
            q4k::ple_uva_gather_dequant(st, d_table.get(), dp, d_tokens.get(), d_prev.get(),
                                        nullptr, static_cast<int>(tokens.size()),
                                        reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                        static_cast<cudaStream_t>(stream));
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
            const std::vector<uint16_t> got = d_out.download();

            for (std::size_t t = 0; t < tokens.size(); ++t) {
                for (int h = 0; h < pp.n_heads; ++h) {
                    const int32_t row = cpu_rows[t * static_cast<std::size_t>(pp.n_heads) + h];
                    const uint8_t* row_ptr = table.data() + static_cast<std::size_t>(row) * row_bytes;
                    for (int blk = 0; blk < n_blocks; ++blk) {
                        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * blk_bytes;
                        for (int off = 0; off < 32; ++off) {
                            const uint16_t exp = ref_dequant_elem_bf16(st, bp, off, dp.fp8_scale);
                            const std::size_t idx =
                                (t * static_cast<std::size_t>(pp.n_heads) + static_cast<std::size_t>(h)) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(blk * 32 + off);
                            SEPPIA_TEST_EQ(got[idx], exp);
                        }
                    }
                }
            }

            const std::size_t slot_elems =
                batch_tokens.size() * static_cast<std::size_t>(pp.embed_dim);
            DeviceArray<uint16_t> d_slot_out(slot_elems);
            q4k::ple_uva_gather_dequant_slots(
                st, d_table.get(), dp, d_batch_tokens.get(), d_slot_prev.get(), 4, d_slots.get(),
                static_cast<int>(slot_inputs.size()), static_cast<int>(batch_tokens.size()),
                reinterpret_cast<__nv_bfloat16*>(d_slot_out.get()),
                static_cast<cudaStream_t>(stream));
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
            const std::vector<uint16_t> got_slots = d_slot_out.download();

            for (std::size_t r = 0; r < batch_tokens.size(); ++r) {
                for (int h = 0; h < pp.n_heads; ++h) {
                    const int32_t row = slot_cpu_rows[r * static_cast<std::size_t>(pp.n_heads) + h];
                    const uint8_t* row_ptr = table.data() + static_cast<std::size_t>(row) * row_bytes;
                    for (int blk = 0; blk < n_blocks; ++blk) {
                        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * blk_bytes;
                        for (int off = 0; off < 32; ++off) {
                            const uint16_t exp = ref_dequant_elem_bf16(st, bp, off, dp.fp8_scale);
                            const std::size_t idx =
                                (r * static_cast<std::size_t>(pp.n_heads) + static_cast<std::size_t>(h)) *
                                    static_cast<std::size_t>(head_dim) +
                                static_cast<std::size_t>(blk * 32 + off);
                            SEPPIA_TEST_EQ(got_slots[idx], exp);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_ple", [] {
        GpuContext gpu;
        test_ple_uva_storage_matrix(gpu.stream.get());
    });
}
