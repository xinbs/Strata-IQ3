#pragma once
#include <cstdlib>

namespace strata::core::iq3_schedule {

// Both sides of the host plan must agree on the contents of the staged
// destination array. Sample the setting once, before graph capture.
inline bool plan_destinations() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_IQ3_PLAN_DEST");
        return v && v[0] == '1';
    }();
    return enabled;
}

// Local 40% split experiment. Only the placement of distinct misses changes.
// Keep both lanes busy and move at most one extra job to mapped staging.
constexpr int staged(int base, int misses, int share256, bool slow_gu, bool first) {
    if (share256 != 102 || misses < 2 || misses > 10 || base != ((misses * share256) >> 8)) return base;
    if ((slow_gu && base < misses / 2) || (first && misses >= 7)) return base + 1;
    return base;
}

constexpr bool plan_ready(int mode, bool single, bool device, bool balanced, bool remote, bool profiling) {
    return mode == 2 && single && !device && !balanced && !remote && !profiling;
}

} // namespace strata::core::iq3_schedule
