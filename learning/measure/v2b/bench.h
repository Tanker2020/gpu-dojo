// Shared helpers for the V2 batch 2 measurement programs: median timing with CUDA events, a busy kernel to wake the GPU.
#pragma once
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
struct Timing { double med, mn, mx; };
// `reps` back-to-back launches per sample, `samples` samples; returns the per-launch time in ms (median, min, max over samples).
template <class F> static Timing time_it(F f, int reps, int samples) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    std::vector<double> t;
    for (int s = 0; s < samples; ++s) {
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); t.push_back((double)ms / reps);
    }
    return {median(t), *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end())};
}
__global__ void burn_kernel(float* x, int n) { float v = threadIdx.x; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; x[blockIdx.x * blockDim.x + threadIdx.x] = v; }
static void wake_gpu() { float* x; cudaMalloc(&x, 1 << 20); for (int k = 0; k < 6; ++k) burn_kernel<<<256, 256>>>(x, 400000); cudaDeviceSynchronize(); cudaFree(x); }
static void print_t(const char* key, Timing t, bool last = false) { printf("\"%s_ms\":%.6f,\"%s_min\":%.6f,\"%s_max\":%.6f%s", key, t.med, key, t.mn, key, t.mx, last ? "" : ","); }
