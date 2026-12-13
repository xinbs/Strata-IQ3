#include "strata/core/iq3_scan.hpp"

#include <cstdio>
#include <limits>
#include <random>
#include <vector>

int main() {
    std::mt19937 gen(5900);
    constexpr float values[] = {0, 1.999f, 2, 2.1f, 3, 3, std::numeric_limits<float>::quiet_NaN()};
    for (int n : {0, 1, 2, 3, 4, 5, 31, 511, 512, 513}) {
        for (int run = 0; run < 256; ++run) {
            const int off = run % 4;
            std::vector<float> usage(n + off + 1);
            std::vector<int32_t> slots(n + off + 1);
            auto* u = usage.data() + off;
            auto* r = slots.data() + off;
            std::vector<int> expected, actual;
            for (int i = 0; i < n; ++i) {
                r[i] = run < 4 ? -1 : run < 8 ? 0 : gen() % 16 == 0 ? i : -2;
                u[i] = run < 8 ? 0 : values[gen() % 7];
                if (r[i] >= 0 || u[i] >= 2.0f) expected.push_back(i);
            }
            strata::core::scan_swap_candidates(u, r, n, [&](int i) { actual.push_back(i); });
            if (actual != expected) {
                std::fprintf(stderr, "cache candidate mismatch n=%d run=%d\n", n, run);
                return 1;
            }
        }
    }
    std::puts("cache candidate order: 2560 cases passed");
}
