// Link this diagnostic against each build's strata_kernels library and CUDA runtime.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    using namespace strata::kernels;
    constexpr int width = 2560, rows = 248320;
    std::mt19937 rng(3080);
    std::vector<uint8_t> w(native_mmvq_weight_bytes(14, width, rows));
    if (w.size() != 521472000) return 1;
    for (auto& b : w) b = uint8_t(rng());
    for (size_t i = 208; i < w.size(); i += 210) {
        uint16_t d = uint16_t(0x1400 + rng() % 4096);
        std::memcpy(w.data() + i, &d, 2);
    }
    std::vector<float> x(width), y(rows);
    for (float& v : x) v = float(int(rng() % 2049) - 1024) / 512;
    void *dw = nullptr, *q = nullptr;
    float *dx = nullptr, *dy = nullptr;
    cudaStream_t stream;
    cudaEvent_t begin, end;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    CHECK(cudaMalloc(&dw, w.size()));
    CHECK(cudaMalloc(&q, native_q8_1_bytes(width, 1)));
    CHECK(cudaMalloc(&dx, width * sizeof(float)));
    CHECK(cudaMalloc(&dy, rows * sizeof(float)));
    CHECK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), width * sizeof(float), cudaMemcpyHostToDevice));
    quantize_q8_1_rows(dx, 1, width, q, stream);
    auto one = [&] { native_mmvq(14, dw, q, dy, width, rows, 1, stream); };
    for (int k = 0; k < 40; ++k) one();
    std::vector<float> us;
    for (int j = 0; j < 21; ++j) {
        CHECK(cudaEventRecord(begin, stream));
        for (int k = 0; k < 50; ++k) one();
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        us.push_back(ms * 1000 / 50);
    }
    CHECK(cudaMemcpy(y.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t hash = 14695981039346656037ULL;
    for (float v : y) {
        if (!std::isfinite(v)) return 1;
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    std::sort(us.begin(), us.end());
    std::printf("Q6_K us median %.3f quartiles %.3f %.3f hash %016llx\n",
                us[10], us[5], us[15], (unsigned long long)hash);
    CHECK(cudaFree(dx)); CHECK(cudaFree(dy)); CHECK(cudaFree(q)); CHECK(cudaFree(dw));
    CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end)); CHECK(cudaStreamDestroy(stream));
}
