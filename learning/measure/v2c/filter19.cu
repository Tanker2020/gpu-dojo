// p19: three ways to reserve output slots: one atomic per kept element (naive.cu), one per warp (written here), one per block (the reference).
// Also: the order of the output, and (with mode "ncu") nothing else: the profiler is run from outside on this program.
#include <cstring>
#include <algorithm>
#include "common.h"
#define filter_positive filter_naive
#include NAIVE_FILE
#undef filter_positive
#include SOLUTION_FILE

__global__ void filter_warp(float* out, int* count, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    float v = (i < size) ? a[i] : 0.0f;
    bool keep = v > 0.0f;
    unsigned mask = __ballot_sync(0xffffffffu, keep);
    int rank = __popc(mask & ((1u << lane) - 1u));
    int base = 0;
    if (mask != 0) {
        int leader = __ffs(mask) - 1;
        if (lane == leader) base = atomicAdd(count, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
    }
    if (keep) out[base + rank] = v;
}

int main(int argc, char** argv) {
    const int n = 1 << 24;
    bool ncu = argc > 1 && strcmp(argv[1], "ncu") == 0;
    if (!ncu) wake_gpu();
    // values: kept elements (about half) hold their own index + 1, so the output shows where each came from; the others are negative
    std::vector<float> rnd = rand_floats(n, -1.f, 1.f, 19 + n), h(n);
    long kept = 0;
    for (int i = 0; i < n; ++i) { if (rnd[i] > 0) { h[i] = (float)(i + 1); ++kept; } else h[i] = -1.f; }
    float *a, *out; int* cnt; cudaMalloc(&a, (size_t)n * 4); cudaMalloc(&out, (size_t)n * 4); cudaMalloc(&cnt, 4);
    cudaMemcpy(a, h.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    int blocks = n / 256;
    auto launch = [&](int v) { cudaMemsetAsync(cnt, 0, 4); if (v == 0) filter_naive<<<blocks, 256>>>(out, cnt, a, n); else if (v == 1) filter_warp<<<blocks, 256>>>(out, cnt, a, n); else filter_positive<<<blocks, 256>>>(out, cnt, a, n); };
    if (ncu) { for (int v = 0; v < 3; ++v) { launch(v); cudaDeviceSynchronize(); } return 0; }
    const char* names[] = {"elem", "warp", "block"};
    printf("{\"n\":%d,\"kept\":%ld,\"peak_gbs\":%.1f,\"variants\":[", n, kept, peak_gbs());
    for (int v = 0; v < 3; ++v) {
        Timing t = time_it([&] { launch(v); }, v == 0 ? 3 : 10, 15);
        launch(v); cudaDeviceSynchronize();
        int c; cudaMemcpy(&c, cnt, 4, cudaMemcpyDeviceToHost);
        std::vector<float> o(n); cudaMemcpy(o.data(), out, (size_t)n * 4, cudaMemcpyDeviceToHost);
        long wrong = c != kept;
        std::vector<char> seen(n + 1, 0);
        for (int k = 0; k < c && !wrong; ++k) { long idx = (long)o[k]; if (idx < 1 || idx > n || h[idx - 1] != (float)idx || seen[idx]) wrong = 1; else seen[idx] = 1; }
        // order: adjacent output pairs that go backwards in the input; split by whether both come from the same warp / the same block
        long desc = 0, desc_same_warp = 0, desc_same_block = 0, pairs_same_block = 0;
        for (int k = 0; k + 1 < c; ++k) {
            long x = (long)o[k] - 1, y = (long)o[k + 1] - 1;
            if (x / 256 == y / 256) ++pairs_same_block;
            if (y < x) { ++desc; if (x / 32 == y / 32) ++desc_same_warp; if (x / 256 == y / 256) ++desc_same_block; }
        }
        printf("%s{\"name\":\"%s\",\"wrong\":%ld,\"count\":%d,", v ? "," : "", names[v], wrong, c);
        printf("\"descents\":%ld,\"descents_same_warp\":%ld,\"descents_same_block\":%ld,\"pairs_same_block\":%ld,", desc, desc_same_warp, desc_same_block, pairs_same_block);
        print_t("t", t, true); printf("}");
    }
    printf("]}\n");
    return 0;
}
