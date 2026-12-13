#include "strata/core/iq3_schedule.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

int main() {
    using namespace strata::core::iq3_schedule;
    for (int share = 0; share <= 256; ++share) {
        for (int misses = 0; misses <= 11; ++misses) {
            const int base = misses * share >> 8;
            for (int flags = 0; flags < 4; ++flags) {
                const int m = staged(base, misses, share, flags & 1, flags & 2);
                assert(m >= base && m <= base + 1 && m <= misses);
                if (share != 102 || !flags || misses < 2 || misses > 10) assert(m == base);
                if (m != base) assert(m < misses);
                // 102/256 rounds ten misses down to three. Cap the move at one.
                if (share == 102 && flags == 1 && misses <= 10) assert(m == (misses == 10 ? 4 : misses / 2));
                if (share == 102 && flags == 2 && misses <= 10) assert(m == base + (misses >= 7));
            }
        }
    }
    for (int mode = 0; mode < 3; ++mode)
        for (int f = 0; f < 32; ++f)
            assert(plan_ready(mode, f & 1, f & 2, f & 4, f & 8, f & 16) == (mode == 2 && f == 1));
}
