#include <cuda_runtime.h>

// Naive: one thread per (sample, group). The thread makes three serial passes over its group's contiguous run. Neighbouring
// threads read runs that are (C / G) * S floats apart, so no load of a warp is coalesced, and only N * G threads exist.
__global__ void group_norm(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= N * G) return;
    int n = id / G, g = id % G, Cg = C / G;
    long long gs = (long long)Cg * S;
    long long base = ((long long)n * C + (long long)g * Cg) * S;
    double sum = 0.0;
    for (long long i = 0; i < gs; ++i) sum += x[base + i];
    float mean = (float)(sum / gs);
    double sq = 0.0;
    for (long long i = 0; i < gs; ++i) { float d = x[base + i] - mean; sq += d * d; }
    float rstd = rsqrtf((float)(sq / gs) + eps);
    for (long long i = 0; i < gs; ++i) {
        int c = g * Cg + (int)(i / S);
        y[base + i] = (x[base + i] - mean) * rstd * gamma[c] + beta[c];
    }
}

void solve(const float* x, const float* gamma, const float* beta, float* y, int N, int C, int S, int G, float eps) {
    int threads = 64;
    group_norm<<<(N * G + threads - 1) / threads, threads>>>(x, gamma, beta, y, N, C, S, G, eps);
}
