#pragma once

#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine_moe_slots(__nv_bfloat16* hc_state, const float* moe_slots_f32,
                               const int32_t* slot_idx, int top_k, int experts,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream, const uint32_t* paths = nullptr);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const uint32_t* paths = nullptr);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1,
                                 int snap_tokens = -1, const uint32_t* paths = nullptr);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

inline constexpr int k_rollback_cta_elems = 8192;

struct RollbackRegion {
    const void* snap_base = nullptr;
    float* dst = nullptr;
    std::size_t elems = 0;
    uint32_t cta_begin = 0;
    uint32_t cta_end = 0;
    bool is_f16 = false;
};
static_assert(std::is_trivially_copyable_v<RollbackRegion>);
static_assert(!std::is_polymorphic_v<RollbackRegion>);

struct alignas(16) WideDelta {
    __nv_bfloat16 raw[64][8192];
    __nv_bfloat16 conv[64][8192];
    float gate[64][32];
    float beta[64][32];
};

struct alignas(16) WideTape {
    WideDelta delta[30];
    __nv_bfloat16 ple[64][8192];
    __nv_bfloat16 index[10][64][128];
    __nv_bfloat16 out[64][4096];
};

struct WideHistory {
    float* conv[30];
    float* ple;
    float* tail[10];
    int pos;
    int keep;
};

void save_delta(WideDelta* dst, const __nv_bfloat16* raw, int stride,
                const __nv_bfloat16* conv, const float* gate, const float* beta,
                int rows, cudaStream_t stream);
void restore_history(const WideTape* tape, const WideHistory& dest, cudaStream_t stream);

struct TreePleView {
    static constexpr int slots = 4096;
    static constexpr int words = 18;
    static constexpr int heads = 16;
    int mapped_heads = 0;
    static constexpr std::size_t cache_bytes =
        sizeof(uint32_t) * heads * (1 + slots * (1 + words));
    const uint32_t* table = nullptr;
    uint32_t* cache = nullptr;
    uint64_t multipliers[3]{};
    uint32_t sizes[heads]{};
    uint32_t offsets[heads]{};
    int eos = 0;
    int prior[2]{};
};

void gather_tree_ple(const TreePleView& view, const int32_t* tokens, const uint32_t* paths,
                     int count, void* output, cudaStream_t stream);

struct TreeLimits {
    int32_t stops[8]{};
    int stop_count = 0;
    int position = 0;
    int remaining = 0;
    int context = 0;
};

struct TreeResult {
    int32_t tokens[8];
    int accepted;
    int emitted;
    int winner;
    uint32_t path;
    int32_t anchor;
    int next_pos;
    bool stop;
    bool length;
    bool ctx_limit;
    bool carry;
};

void decide_tree(const int32_t* tokens, const uint32_t* paths, const int32_t* targets,
                 TreeLimits limits, TreeResult* result, cudaStream_t stream, int batches = 1);

struct TreeCommit {
    const TreeResult* decision = nullptr;
    static constexpr int k_layers = 10;
    void* k[k_layers]{};
    void* v[k_layers]{};
    uint8_t* pool[k_layers]{};
    uint8_t* candidates[k_layers]{};
    uint16_t* taps = nullptr;
    int kv_bytes = 0;
    int tap_bytes = 0;
    int pos = 0;
    uint32_t path = 0;
};
void commit_tree(const TreeCommit& args, cudaStream_t stream);

void rollback_recurrent_batched(const RollbackRegion* dev_regions, int num_regions, int total_ctas,
                                int accepted_idx, cudaStream_t stream, uint32_t path = 0xffffffffu,
                                const TreeResult* decision = nullptr);

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream);

void pack_gdn(const weights::Dense& w, void* dst, cudaStream_t stream);
void project_gdn(const void* ptr, int rows, const int32_t* x, const float* ds,
                 __nv_bfloat16* y, bool strided, cudaStream_t stream);
void init_panel(const weights::Dense&, void*, cudaStream_t);
void panel_down(const void*, void*, const int*, const float*, int*, float*, float*, bool, cudaStream_t);
}  // namespace seppia::models::qwen4::kernels_q4
