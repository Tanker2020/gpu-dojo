// p12: four versions of the in-block Hillis-Steele scan on many blocks of 256 numbers, compared with a scan on the CPU.
// 0 = read, barrier, write, barrier (the puzzle's reference code with a block offset)
// 1 = read and write with a single barrier at the end of the round (no barrier between the read and the write)
// 2 = in place: x[t] += x[t - offset], one barrier at the end of the round
// 3 = read, barrier, write, and no barrier after the write
// 4 = like 0, but the barriers are inside the if (t >= offset)
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cuda_runtime.h>
#define TPB 256
template <int variant> __global__ void scan_variant(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    x[t] = (i < size) ? a[i] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        if constexpr (variant == 0) { float add = 0.f; if (t >= offset) add = x[t - offset]; __syncthreads(); if (t >= offset) x[t] += add; __syncthreads(); }
        else if constexpr (variant == 1) { float add = 0.f; if (t >= offset) add = x[t - offset]; if (t >= offset) x[t] += add; __syncthreads(); }
        else if constexpr (variant == 2) { if (t >= offset) x[t] += x[t - offset]; __syncthreads(); }
        else if constexpr (variant == 3) { float add = 0.f; if (t >= offset) add = x[t - offset]; __syncthreads(); if (t >= offset) x[t] += add; }
        else { if (t >= offset) { float add = x[t - offset]; __syncthreads(); x[t] += add; __syncthreads(); } }
    }
    if (i < size) out[i] = x[t];
}
template <int V> static void launch(int blocks, float* o, const float* a, int size) { scan_variant<V><<<blocks, TPB>>>(o, a, size); }
static void launch_v(int v, int blocks, float* o, const float* a, int size) {
    switch (v) { case 0: launch<0>(blocks, o, a, size); break; case 1: launch<1>(blocks, o, a, size); break; case 2: launch<2>(blocks, o, a, size); break; case 3: launch<3>(blocks, o, a, size); break; default: launch<4>(blocks, o, a, size); }
}
int main() {
    int blocks = 1 << 14, n = blocks * TPB;
    std::vector<float> h(n), ref(n), r(n); srand(5);
    for (int i = 0; i < n; ++i) h[i] = (float)(rand() % 10);
    for (int b = 0; b < blocks; ++b) { double s = 0; for (int t = 0; t < TPB; ++t) { s += h[b * TPB + t]; ref[b * TPB + t] = (float)s; } }
    float *a, *o; cudaMalloc(&a, n * 4); cudaMalloc(&o, n * 4); cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice);
    printf("{\"blocks\":%d,\"threads_per_block\":%d,\"runs\":[", blocks, TPB);
    for (int v = 0; v < 5; ++v) {
        printf("%s{\"variant\":%d,\"wrong_values\":[", v ? "," : "", v);
        for (int run = 0; run < 10; ++run) {
            cudaMemset(o, 0, n * 4);
            launch_v(v, blocks, o, a, n); cudaDeviceSynchronize();
            cudaMemcpy(r.data(), o, n * 4, cudaMemcpyDeviceToHost);
            long bad = 0; for (int i = 0; i < n; ++i) bad += r[i] != ref[i];
            printf("%s%ld", run ? "," : "", bad);
        }
        // one block alone, as in the puzzle's own test (size 256): in how many of 200 runs is any value wrong?
        int runs_wrong = 0, values_wrong_total = 0;
        for (int run = 0; run < 200; ++run) {
            cudaMemset(o, 0, TPB * 4);
            launch_v(v, 1, o, a, TPB); cudaDeviceSynchronize();
            cudaMemcpy(r.data(), o, TPB * 4, cudaMemcpyDeviceToHost);
            int bad = 0; for (int i = 0; i < TPB; ++i) bad += r[i] != ref[i];
            runs_wrong += bad > 0; values_wrong_total += bad;
        }
        printf("],\"single_block_runs_wrong\":%d,\"single_block_runs\":200,\"single_block_values_wrong_avg\":%.2f}", runs_wrong, values_wrong_total / 200.0);
    }
    printf("],\"values\":%d}\n", n);
    return 0;
}
