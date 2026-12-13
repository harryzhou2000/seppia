#pragma once

#include "seppia/types.h"
#include "seppia/weights.h"

namespace seppia::kernels::dense {

void tree_head_argmax(const void* x, const weights::Dense& w, float* logits_workspace,
                      int32_t* ids, Stream stream);

void hybrid_head(const void* x, int m, const weights::Dense& w, float* out, Stream stream);

}  // namespace seppia::kernels::dense
