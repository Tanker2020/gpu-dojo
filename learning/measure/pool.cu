// Times puzzle 9's pool3 (the reference solution, unmodified, with TPB set on the command line) against a version that reads
// its three inputs straight from global memory. Output: one JSON object on stdout.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>
#include SOLUTION_FILE

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class F> static void time_it(F f, int reps, int samples, double* med, double* mn, double* mx) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    std::vector<double> t;
    for (int s = 0; s < samples; ++s) {
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back(ms / reps);
    }
    *med = median(t); *mn = *std::min_element(t.begin(), t.end()); *mx = *std::max_element(t.begin(), t.end());
}
__global__ void burn(float* x, int n) { float v = threadIdx.x; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; x[blockIdx.x * blockDim.x + threadIdx.x] = v; }
__global__ void pool3_global(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float s = a[i];
        if (i >= 1) s += a[i - 1];
        if (i >= 2) s += a[i - 2];
        out[i] = s;
    }
}
int main() {
    { float* x; cudaMalloc(&x, 1 << 20); for (int k = 0; k < 6; ++k) burn<<<256, 256>>>(x, 400000); cudaDeviceSynchronize(); cudaFree(x); }
    int n = 1 << 26; size_t B = (size_t)n * 4;
    std::vector<float> h(n); for (int i = 0; i < n; ++i) h[i] = (float)((i * 7) % 19 - 9);
    float *a, *o1, *o2; cudaMalloc(&a, B); cudaMalloc(&o1, B); cudaMalloc(&o2, B); cudaMemcpy(a, h.data(), B, cudaMemcpyHostToDevice);
    double m1, l1, h1, m2, l2, h2;
    int tpb = TPB, blocks = (n + tpb - 1) / tpb;
    time_it([&] { pool3<<<blocks, tpb>>>(o1, a, n); }, 5, 15, &m1, &l1, &h1);
    time_it([&] { pool3_global<<<blocks, tpb>>>(o2, a, n); }, 5, 15, &m2, &l2, &h2);   // same block size as the tile version
    double m3, l3, h3; int g2 = (n + 255) / 256;
    time_it([&] { pool3_global<<<g2, 256>>>(o2, a, n); }, 5, 15, &m3, &l3, &h3);        // 256 threads per block
    std::vector<float> r1(n), r2(n); cudaMemcpy(r1.data(), o1, B, cudaMemcpyDeviceToHost); cudaMemcpy(r2.data(), o2, B, cudaMemcpyDeviceToHost);
    long bad = 0; for (int i = 0; i < n; ++i) bad += r1[i] != r2[i];
    printf("{\"tpb\":%d,\"n\":%d,\"tile_ms\":%.5f,\"tile_min\":%.5f,\"tile_max\":%.5f,\"global_ms\":%.5f,\"global_min\":%.5f,\"global_max\":%.5f,\"global256_ms\":%.5f,\"global256_min\":%.5f,\"global256_max\":%.5f,\"mismatches\":%ld}\n",
           tpb, n, m1, l1, h1, m2, l2, h2, m3, l3, h3, bad);
    return 0;
}
