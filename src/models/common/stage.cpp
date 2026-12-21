#include "models/common/stage.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "kernels/dense/dense.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace seppia::model {
namespace {

std::size_t validate_upload_parts(std::span<const TensorUploadPart> parts, int total_rows,
                                  std::size_t row_bytes, const char* tag) {
    SEPPIA_CHECK(!parts.empty(), std::string(tag) + ": empty parts");
    SEPPIA_CHECK(total_rows > 0 && row_bytes > 0, std::string(tag) + ": invalid dimensions");
    SEPPIA_CHECK(static_cast<std::size_t>(total_rows) <=
                     std::numeric_limits<std::size_t>::max() / row_bytes,
                 std::string(tag) + ": byte size overflow");
    const std::size_t expect_bytes = static_cast<std::size_t>(total_rows) * row_bytes;
    std::size_t sum_bytes = 0;
    for (const TensorUploadPart& part : parts) {
        SEPPIA_CHECK(part.info != nullptr &&
                         (part.info->mapped != nullptr || part.info->data != nullptr),
                     std::string(tag) + ": null tensor part");
        SEPPIA_CHECK(part.rows >= 0, std::string(tag) + ": negative part rows");
        if (part.rows > 0) {
            SEPPIA_CHECK(part.info->bytes == static_cast<std::size_t>(part.rows) * row_bytes,
                         std::string(tag) + ": part byte size mismatch");
        }
        SEPPIA_CHECK(part.info->bytes <= std::numeric_limits<std::size_t>::max() - sum_bytes,
                     std::string(tag) + ": total part bytes overflow");
        sum_bytes += part.info->bytes;
    }
    SEPPIA_CHECK(sum_bytes == expect_bytes, std::string(tag) + ": total bytes mismatch");
    return expect_bytes;
}

void build_part_slices(std::span<const TensorUploadPart> parts, std::size_t stream_off,
                       std::size_t stream_len, std::byte* dst_dev,
                       std::vector<cuda::UploadSlice>& out_slices) {
    out_slices.clear();
    std::size_t cursor = 0;
    std::size_t dst_off = 0;
    const std::size_t end = stream_off + stream_len;
    for (const TensorUploadPart& part : parts) {
        const std::size_t p_bytes = part.info->bytes;
        const std::size_t p_end = cursor + p_bytes;
        if (p_end > stream_off && cursor < end) {
            const std::size_t take_begin = std::max(cursor, stream_off);
            const std::size_t take_end = std::min(p_end, end);
            const std::size_t local_off = take_begin - cursor;
            const std::size_t take_len = take_end - take_begin;
            const checkpoint::TensorInfo& ti = *part.info;
            out_slices.push_back(cuda::UploadSlice{
                ti.mapped,
                ti.file_offset + local_off,
                take_len,
                dst_dev + dst_off,
                ti.mapped != nullptr ? nullptr : (ti.data + local_off),
            });
            dst_off += take_len;
        }
        cursor = p_end;
        if (cursor >= end) break;
    }
    SEPPIA_CHECK(dst_off == stream_len, "model::stage: slice cursor underflow");
}

}  // namespace

void upload_repack_s8tc_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                                weights::DenseFormat fmt, void* dst_s8tc, cuda::Uploader& uploader,
                                Stream stream, std::size_t max_stage_bytes) {
    SEPPIA_CHECK(dst_s8tc != nullptr, "model::upload_repack_s8tc_chunked: null dst_s8tc");
    SEPPIA_CHECK(total_rows > 0 && cols > 0, "model::upload_repack_s8tc_chunked: invalid shape");
    SEPPIA_CHECK(kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols) > 0,
                 "model::upload_repack_s8tc_chunked: unsupported format or alignment");

    const weights::FormatSpec spec = weights::dense_spec(fmt);
    SEPPIA_CHECK(spec.qk > 0 && spec.block_bytes > 0 && (cols % spec.qk) == 0,
                 "model::upload_repack_s8tc_chunked: invalid format spec");
    const std::size_t row_bytes =
        static_cast<std::size_t>(cols / spec.qk) * static_cast<std::size_t>(spec.block_bytes);
    validate_upload_parts(parts, total_rows, row_bytes, "model::upload_repack_s8tc_chunked");

    const std::size_t min_stage_bytes = row_bytes * 16u;
    SEPPIA_CHECK(max_stage_bytes >= min_stage_bytes,
                 "model::upload_repack_s8tc_chunked: max_stage_bytes smaller than 16 rows");
    const std::size_t cap_rows = (max_stage_bytes / row_bytes) & ~std::size_t{15};
    const int step_rows = static_cast<int>(
        std::min<std::size_t>(cap_rows, static_cast<std::size_t>(std::numeric_limits<int>::max() & ~15)));
    const std::size_t stage_rows = std::min<std::size_t>(static_cast<std::size_t>(total_rows), cap_rows);

    cuda::DeviceBuffer stage(stage_rows * row_bytes);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    auto* dst_base = static_cast<std::byte*>(dst_s8tc);

    for (int r0 = 0; r0 < total_rows; r0 += step_rows) {
        const int cur = std::min(step_rows, total_rows - r0);
        const std::size_t stream_off = static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t stream_len = static_cast<std::size_t>(cur) * row_bytes;
        build_part_slices(parts, stream_off, stream_len, static_cast<std::byte*>(stage.data()),
                          slices);
        uploader.upload(slices, stream);
        const std::size_t dst_off =
            r0 > 0 ? kernels::dense::s8tc_matrix_bytes(fmt, r0, cols) : std::size_t{0};
        kernels::dense::repack_to_s8tc(stage.data(), fmt, cur, cols, dst_base + dst_off, stream);
        cuda::sync_setup(stream);
    }
}

void upload_split_q8_0_chunked(std::span<const TensorUploadPart> parts, int total_rows, int cols,
                               void* dst_qs, void* dst_ds, cuda::Uploader& uploader, Stream stream,
                               std::size_t max_stage_bytes) {
    SEPPIA_CHECK(dst_qs != nullptr && dst_ds != nullptr,
                 "model::upload_split_q8_0_chunked: null destination pointer");
    SEPPIA_CHECK(total_rows > 0 && cols > 0 && (cols % 32) == 0,
                 "model::upload_split_q8_0_chunked: invalid dimensions");

    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
    const std::size_t row_bytes = blocks_per_row * 34u;
    validate_upload_parts(parts, total_rows, row_bytes, "model::upload_split_q8_0_chunked");

    SEPPIA_CHECK(max_stage_bytes >= row_bytes,
                 "model::upload_split_q8_0_chunked: max_stage_bytes smaller than one row");
    const std::size_t cap_rows = max_stage_bytes / row_bytes;
    const int step_rows = static_cast<int>(
        std::min<std::size_t>(cap_rows, static_cast<std::size_t>(total_rows)));

    cuda::DeviceBuffer stage(static_cast<std::size_t>(step_rows) * row_bytes);
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(parts.size());
    auto* qs_base = static_cast<std::byte*>(dst_qs);
    auto* ds_base = static_cast<std::byte*>(dst_ds);

    for (int r0 = 0; r0 < total_rows; r0 += step_rows) {
        const int cur = std::min(step_rows, total_rows - r0);
        const std::size_t stream_off = static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t stream_len = static_cast<std::size_t>(cur) * row_bytes;
        build_part_slices(parts, stream_off, stream_len, static_cast<std::byte*>(stage.data()),
                          slices);
        uploader.upload(slices, stream);
        const std::size_t row_off_elems =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols);
        const std::size_t row_off_blks = static_cast<std::size_t>(r0) * blocks_per_row;
        kernels::dense::split_q8_0(stage.data(), static_cast<std::size_t>(cur) * blocks_per_row,
                                   qs_base + row_off_elems,
                                   ds_base + row_off_blks * sizeof(uint16_t), stream);
        cuda::sync_setup(stream);
    }
}

}  // namespace seppia::model
