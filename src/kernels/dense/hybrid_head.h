#pragma once

#include "seppia/types.h"
#include "seppia/weights.h"

namespace seppia::kernels::dense {

void hybrid_head(const void* x, int m, const weights::Dense& w, float* out, Stream stream);

}  // namespace seppia::kernels::dense
