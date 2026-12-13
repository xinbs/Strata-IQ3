#pragma once

#include <bit>
#include <cstdint>
#include <emmintrin.h>

namespace strata::core {

// The cache must consider every resident slot, including cold victims, and
// every miss with at least two votes. Enumerate them in the original order:
// equal scores can otherwise change which expert is evicted.
template<class Visit>
inline void scan_swap_candidates(const float* usage, const int32_t* slots, int32_t count, Visit visit) {
    const __m128 threshold = _mm_set1_ps(2.0f);
    int32_t i = 0;
    for (; count - i >= 4; i += 4) {
        const auto r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(slots + i));
        const auto resident = _mm_cmpgt_epi32(r, _mm_set1_epi32(-1));
        const auto hot = _mm_cmpge_ps(_mm_loadu_ps(usage + i), threshold);
        unsigned mask = _mm_movemask_ps(_mm_or_ps(_mm_castsi128_ps(resident), hot));
        while (mask) {
            visit(i + std::countr_zero(mask));
            mask &= mask - 1;
        }
    }
    for (; i < count; ++i)
        if (slots[i] >= 0 || usage[i] >= 2.0f) visit(i);
}

}  // namespace strata::core
