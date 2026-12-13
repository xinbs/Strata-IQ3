#pragma once
#include <cstdint>

namespace strata::kernels {
// CUDA only. After the CPU-row fence and both GPU groups, materialize
// the ten 2560-wide expert rows of one Flash Next token in rank order.
void iq3_collect(float* parts, const float* mapped, const float* hits, const int32_t* ranks,
                 const int32_t* count, void* stream);
}
