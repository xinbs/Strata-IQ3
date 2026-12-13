#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/iq3_collect.hpp"
#include "strata/core/iq3_dynamic.hpp"
#include <cstring>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define GPU(call) do { const auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (false)

int main() {
    using Address = unsigned long long;
    constexpr int cap = 5;
    cudaStream_t stream;
    GPU(cudaStreamCreate(&stream));
    for (size_t bytes : {size_t(16), size_t(163856), size_t(1510400), size_t(1971200),
                         size_t(2176000), size_t(2329600), size_t(2657280)}) {
        const size_t size = cap * bytes;
        uint8_t *host, *alias, *out;
        Address *src, *alt;
        int32_t* count;
        GPU(cudaHostAlloc(&host, size, cudaHostAllocMapped));
        GPU(cudaHostGetDevicePointer(&alias, host, 0));
        GPU(cudaMalloc(&out, 2 * size));
        GPU(cudaMalloc(&src, cap * sizeof(Address)));
        GPU(cudaMalloc(&alt, cap * sizeof(Address)));
        GPU(cudaMalloc(&count, sizeof(int32_t)));
        for (size_t i = 0; i < size; ++i) host[i] = uint8_t(i * 71 + i / bytes + (i >> 12));
        Address ptrs[cap], dest[cap];
        for (int k = 0; k < cap; ++k) {
            ptrs[k] = (Address) (alias + (cap - 1 - k) * bytes);
            dest[k] = (k & 1) ? (Address) (out + size + k * bytes) : 0;
        }
        GPU(cudaMemcpy(src, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(alt, dest, sizeof(dest), cudaMemcpyHostToDevice));
        std::vector<uint8_t> got(2 * size);
        for (int n : {0, 1, 3, cap}) for (bool redirect : {false, true}) {
            GPU(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice));
            GPU(cudaMemsetAsync(out, 0xcc, got.size(), stream));
            strata::kernels::fetch_blobs(src, count, out, bytes, cap, stream, redirect ? alt : nullptr);
            GPU(cudaMemcpyAsync(got.data(), out, got.size(), cudaMemcpyDeviceToHost, stream));
            GPU(cudaStreamSynchronize(stream));
            for (int k = 0; k < cap; ++k) {
                const size_t offset = (redirect && dest[k] ? size : 0) + k * bytes;
                for (size_t j = 0; j < bytes; ++j) {
                    const auto want = k < n ? host[(cap - 1 - k) * bytes + j] : 0xcc;
                    if (got[offset+j] != want || got[(offset+size) % (2*size)+j] != 0xcc) return 1;
                }
            }
        }
        // Replay overlapping rank sets through a ring of each supported
        // width. Compare every reused, replaced and overflowed byte.
        for (int width = 1; width <= strata::core::iq3_dynamic::Recent::capacity; ++width) {
            strata::core::iq3_dynamic::Recent ring;
            ring.width = width;
            ring.base = (Address)(out + size);
            ring.stride = bytes;
            for (int step = 0; step < 6; ++step) {
                ring.begin();
                int ids[cap] = {}, n = 0;
                Address addr[cap] = {};
                const int jobs = step == 5 ? cap : 3;
                for (int k = 0; k < jobs; ++k) {
                    ids[k] = (step + k) % cap;
                    addr[k] = ring.hit(ids[k]);
                }
                for (int k = 0; k < jobs; ++k) if (!addr[k]) {
                    ptrs[n] = (Address)(alias + ids[k] * bytes);
                    dest[n] = ring.reserve(ids[k]);
                    addr[k] = dest[n] ? dest[n] : (Address)(out + n * bytes);
                    ++n;
                }
                GPU(cudaMemcpy(src, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice));
                GPU(cudaMemcpy(alt, dest, sizeof(dest), cudaMemcpyHostToDevice));
                GPU(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice));
                strata::kernels::fetch_blobs(src, count, out, bytes, cap, stream, alt);
                GPU(cudaMemcpyAsync(got.data(), out, got.size(), cudaMemcpyDeviceToHost, stream));
                GPU(cudaStreamSynchronize(stream));
                for (int k = 0; k < jobs; ++k) {
                    const size_t offset = addr[k] - (Address)out;
                    if (offset > got.size() - bytes ||
                        std::memcmp(got.data() + offset, host + ids[k] * bytes, bytes)) return 1;
                }
                ring.complete();
            }
        }
        GPU(cudaFree(count));
        GPU(cudaFree(alt));
        GPU(cudaFree(src));
        GPU(cudaFree(out));
        GPU(cudaFreeHost(host));
    }
    GPU(cudaStreamDestroy(stream));
    std::puts("iq3 fetch: 56 mapped copies and guards passed");
    std::puts("iq3 reuse: 168 windows passed");

    constexpr int width = 2560, rows = 10, total = rows * width;
    constexpr size_t bytes = total * sizeof(float);
    float *host, *mapped, *hits, *parts;
    int32_t *ranks, *count;
    GPU(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    GPU(cudaHostGetDevicePointer(&mapped, host, 0));
    GPU(cudaMalloc(&hits, bytes));
    GPU(cudaMalloc(&parts, bytes));
    GPU(cudaMalloc(&ranks, rows * sizeof(int32_t)));
    GPU(cudaMalloc(&count, sizeof(int32_t)));
    std::vector<float> gpu(total), expected(total), got(total);
    for (int i = 0; i < total; ++i) {
        host[i] = i % 17 ? float(-i) : -0.f;
        gpu[i] = i % 31 ? float(i) : -0.f;
    }
    GPU(cudaMemcpy(hits, gpu.data(), bytes, cudaMemcpyHostToDevice));
    for (int mask = 0; mask < (1 << rows); ++mask) {
        int32_t plan[rows] = {}, n = 0;
        for (int r = rows - 1; r >= 0; --r) {
            const bool hit = (mask >> r) & 1;
            if (hit) plan[n++] = r;
            for (int i = r * width; i < (r + 1) * width; ++i)
                expected[i] = hit ? (gpu[i] == 0.f ? 0.f : gpu[i]) : host[i];
        }
        GPU(cudaMemcpy(ranks, plan, sizeof(plan), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(count, &n, sizeof(n), cudaMemcpyHostToDevice));
        strata::kernels::iq3_collect(parts, mapped, hits, ranks, count, nullptr);
        GPU(cudaMemcpy(got.data(), parts, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), expected.data(), bytes)) {
            std::fprintf(stderr, "iq3 collect failed on mask %d\n", mask);
            return 1;
        }
    }
    GPU(cudaFree(count));
    GPU(cudaFree(ranks));
    GPU(cudaFree(parts));
    GPU(cudaFree(hits));
    GPU(cudaFreeHost(host));
    std::puts("iq3 collect: 1024 rank masks passed");
}
