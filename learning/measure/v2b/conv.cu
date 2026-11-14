// p11: the puzzle's conv1d (reference solution, TPB set on the command line, MAX_CONV = 8) against a version that reads the signal and the filter from global memory.
#include "bench.h"
#define MAX_CONV 8
#include SOLUTION_FILE

__global__ void conv1d_global(float* out, const float* a, const float* b, int a_size, int b_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a_size) {
        float acc = 0.f;
        for (int j = 0; j < b_size && i + j < a_size; ++j) acc += a[i + j] * b[j];
        out[i] = acc;
    }
}
int main() {
    wake_gpu();
    int n = 1 << 26, bs = 8; size_t B = (size_t)n * 4;
    std::vector<float> h(n), hb(bs);
    for (int i = 0; i < n; ++i) h[i] = (float)((i * 7) % 19 - 9);
    for (int j = 0; j < bs; ++j) hb[j] = (float)((j * 3) % 9 - 4);
    float *a, *b, *o1, *o2; cudaMalloc(&a, B); cudaMalloc(&b, bs * 4); cudaMalloc(&o1, B); cudaMalloc(&o2, B);
    cudaMemcpy(a, h.data(), B, cudaMemcpyHostToDevice); cudaMemcpy(b, hb.data(), bs * 4, cudaMemcpyHostToDevice);
    int tpb = TPB, blocks = (n + tpb - 1) / tpb, g2 = (n + 255) / 256;
    Timing t1 = time_it([&] { conv1d<<<blocks, tpb>>>(o1, a, b, n, bs); }, 5, 15);
    Timing t2 = time_it([&] { conv1d_global<<<blocks, tpb>>>(o2, a, b, n, bs); }, 5, 15);
    Timing t3 = time_it([&] { conv1d_global<<<g2, 256>>>(o2, a, b, n, bs); }, 5, 15);
    std::vector<float> r1(n), r2(n); cudaMemcpy(r1.data(), o1, B, cudaMemcpyDeviceToHost); cudaMemcpy(r2.data(), o2, B, cudaMemcpyDeviceToHost);
    long bad = 0; for (int i = 0; i < n; ++i) bad += r1[i] != r2[i];
    int bus, memclk; cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0); cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    printf("{\"peak_gbs\":%.1f,\"tpb\":%d,\"n\":%d,\"b_size\":%d,", 2.0 * memclk * 1e3 * (bus / 8.0) / 1e9, tpb, n, bs);
    print_t("tile", t1); print_t("global", t2); print_t("global256", t3);
    printf("\"mismatches\":%ld}\n", bad);
    return 0;
}
