#include "core/checkpoint.h"
#include "gguf_writer.h"
#include "models/qwen4/ple.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

void test_ple_storage_row_bytes_matrix() {
    constexpr std::array<weights::Storage, 10> k_storages = {
        weights::Storage::f32,      weights::Storage::f16,  weights::Storage::bf16,
        weights::Storage::fp8_e4m3, weights::Storage::q4_0, weights::Storage::q4_1,
        weights::Storage::q5_0,     weights::Storage::q5_1, weights::Storage::q8_0,
        weights::Storage::iq4_nl,
    };
    for (int cols : {32, 64, 128}) {
        for (weights::Storage st : k_storages) {
            const auto expected = weights::storage_bytes(st, static_cast<std::size_t>(cols));
            SEPPIA_TEST_CHECK(expected.has_value());
            SEPPIA_TEST_EQ(q4::storage_row_bytes(st, cols), *expected);
        }
    }
    SEPPIA_TEST_THROWS((void)q4::storage_row_bytes(weights::Storage::q5_1, 31), std::runtime_error);
}

void test_ple_host_table_loads_q5_1_gguf() {
    test::TempDir tmp("seppia_qwen4_ple_q5_1");
    const std::filesystem::path gguf_path = tmp.child("ple_q5_1.gguf");
    constexpr uint32_t k_ggml_q5_1 = 7u;
    constexpr int k_head_dim = 128;
    constexpr int k_rows = 8;
    const std::size_t row_bytes = *weights::storage_bytes(weights::Storage::q5_1, k_head_dim);
    std::vector<std::byte> payload(row_bytes * static_cast<std::size_t>(k_rows), std::byte{0x5A});

    test::GgufWriter w;
    w.header(1, 0);
    const std::array<uint64_t, 2> dims = {static_cast<uint64_t>(k_head_dim),
                                          static_cast<uint64_t>(k_rows)};
    w.add_tensor("per_layer_token_embd.weight", dims, k_ggml_q5_1, payload);
    w.emit_tensors(32);
    w.write_to(gguf_path);

    const checkpoint::Bundle bundle(gguf_path);
    q4::PleParams pp{};
    pp.layer_idx = 0;
    pp.ngram_size = 3;
    pp.heads_per_ngram = 4;
    pp.n_heads = 8;
    pp.embed_dim = 8 * k_head_dim;
    pp.head_dim = k_head_dim;
    pp.conv_k = 4;
    pp.total_rows = k_rows;

    q4::PleHostTable tbl;
    SEPPIA_TEST_CHECK(tbl.load_from_bundle(pp, bundle, false));
    SEPPIA_TEST_EQ(tbl.storage(), weights::Storage::q5_1);
    SEPPIA_TEST_EQ(tbl.row_bytes(), row_bytes);
    SEPPIA_TEST_EQ(tbl.total_rows(), static_cast<std::size_t>(k_rows));
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4_ple", [] {
        test_ple_storage_row_bytes_matrix();
        test_ple_host_table_loads_q5_1_gguf();
    });
}
