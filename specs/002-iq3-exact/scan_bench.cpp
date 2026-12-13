// Isolate the fixed-slot candidate scan. This does not time sorting or GPU copies.
#include "strata/core/iq3_scan.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

template<bool Fast>
size_t scan(const float* u, const int32_t* r, int* out) {
    size_t n = 0;
    for (int layer = 0; layer < 48; ++layer) {
        auto visit = [&](int e) {
            if (r[e] < 0) {
                if (u[e] >= 2.0f) out[n++] = layer * 512 + e;
            } else out[n++] = -1 - layer * 512 - e;
        };
        if constexpr (Fast) strata::core::scan_swap_candidates(u, r, 512, visit);
        else for (int e = 0; e < 512; ++e) visit(e);
        u += 512;
        r += 512;
    }
    return n;
}

int main() {
    std::mt19937 rng(5900);
    constexpr int N = 48 * 512;
    std::vector<int32_t> r(N, -1);
    std::vector<int> a(N), b(N);
    std::vector<float> u(N);
    for (int i = 0; i < 1536; ++i) r[i] = i;
    std::shuffle(r.begin(), r.end(), rng);
    for (unsigned percent : {1u, 10u, 50u}) {
        for (float& f : u) f = rng() % 100 < percent ? 2.f : 0.f;
        auto na = scan<false>(u.data(), r.data(), a.data());
        auto nb = scan<true>(u.data(), r.data(), b.data());
        if (na != nb || !std::equal(a.begin(), a.begin() + na, b.begin())) return 1;
        std::vector<double> times[2];
        unsigned check = 0;
        for (int k = 0; k < 44; ++k) {
            int arm = (k ^ (k >> 1)) & 1;
            auto fn = arm ? scan<true> : scan<false>;
            auto begin = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 200; ++rep) {
                auto n = fn(u.data(), r.data(), a.data());
                check += unsigned(a[rep % n]);
            }
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / 200;
            if (k >= 2) times[arm].push_back(us);
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        std::printf("hot %u%% scalar %.2f us scan %.2f us check %u\n", percent, times[0][10], times[1][10], check);
    }
}
