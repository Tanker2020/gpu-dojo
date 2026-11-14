// p18: the puzzle's reduce_sum (reference solution) against versions that stop reducing earlier, and the effect of the grid size.
// Variants: elem (naive.cu: one atomicAdd per element), thread (one atomicAdd per thread after the loop), warp (one per warp), block (reference: one per block).
#include <cstring>
#include <set>
#include <cmath>
#include "common.h"
#define reduce_sum reduce_sum_naive
#include NAIVE_FILE
#undef reduce_sum
#include SOLUTION_FILE

__global__ void reduce_thread(float* out, const float* a, int size) {
    float sum = 0.f; int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride) sum += a[i];
    atomicAdd(out, sum);
}
__global__ void reduce_warp(float* out, const float* a, int size) {
    float sum = 0.f; int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride) sum += a[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, sum);
}

int main() {
    wake_gpu();
    const int n = (1 << 24) + 3;
    std::vector<float> h(n); unsigned s = 12345; double dsum = 0, dabs = 0;
    for (int i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; h[i] = ((s >> 8) & 0xffff) / 32768.0f - 1.0f; dsum += h[i]; dabs += fabs(h[i]); }
    float *a, *out; cudaMalloc(&a, (size_t)n * 4); cudaMalloc(&out, 4); cudaMemcpy(a, h.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    int sms; double peak = peak_gbs(&sms);
    auto run = [&](auto kernel, int blocks) {
        return time_it([&] { cudaMemsetAsync(out, 0, 4); kernel<<<blocks, 256>>>(out, a, n); }, 5, 15);
    };
    int cap = 1024;
    Timing tb = run(reduce_sum, cap), tw = run(reduce_warp, cap), tt = run(reduce_thread, cap);
    Timing te = time_it([&] { cudaMemsetAsync(out, 0, 4); reduce_sum_naive<<<cap, 256>>>(out, a, n); }, 1, 15);
    auto result = [&](auto kernel, int blocks) { cudaMemset(out, 0, 4); kernel<<<blocks, 256>>>(out, a, n); float r; cudaMemcpy(&r, out, 4, cudaMemcpyDeviceToHost); return r; };
    printf("{\"n\":%d,\"peak_gbs\":%.1f,\"sms\":%d,\"expected_sum\":%.6f,\"abs_sum\":%.3f,", n, peak, sms, dsum, dabs);
    printf("\"results\":{\"block\":%.6f,\"warp\":%.6f,\"thread\":%.6f,\"elem\":%.6f},", result(reduce_sum, cap), result(reduce_warp, cap), result(reduce_thread, cap), result(reduce_sum_naive, cap));
    print_t("block", tb); print_t("warp", tw); print_t("thread", tt); print_t("elem", te);
    // grid sweep of the reference
    printf("\"grid\":[");
    int gs[] = {33, 66, 132, 264, 528, 1024, 2048, 4096, 65539 / 1};
    for (int k = 0; k < 9; ++k) { int g = gs[k]; if (k == 8) g = (n + 255) / 256; Timing t = run(reduce_sum, g); printf("%s{\"blocks\":%d,", k ? "," : "", g); print_t("t", t, true); printf("}"); }
    printf("],");
    // repeatability of the float result: 40 runs of each variant on the same data
    printf("\"repeat\":{\"runs\":40,\"tolerance\":%.6g", 1e-5 * dabs);
    auto rep = [&](const char* name, auto kernel) {
        std::set<float> distinct; double worst = 0;
        for (int r = 0; r < 40; ++r) { float v = result(kernel, cap); distinct.insert(v); worst = std::max(worst, fabs((double)v - dsum)); }
        printf(",\"%s\":{\"distinct\":%zu,\"min\":%.6f,\"max\":%.6f,\"worst_abs_error\":%.6g}", name, distinct.size(), *distinct.begin(), *distinct.rbegin(), worst);
    };
    rep("block", reduce_sum); rep("warp", reduce_warp); rep("thread", reduce_thread); rep("elem", reduce_sum_naive);
    printf("}}\n");
    return 0;
}
