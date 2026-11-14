#include <cuda_runtime.h>

// Naive: one thread per query scans all P points straight from global memory (every thread of a warp reads the same
// point at the same time: a broadcast through the L1). Strictly-smaller updates in ascending point order give the
// lowest index on ties. With few queries there are only a handful of threads, so most of the GPU idles.
__global__ void nn_thread_per_query(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    float best = 3.4e38f;
    int bi = 0;
    for (int p = 0; p < P; ++p) {
        float s = 0.0f;
        for (int k = 0; k < D; ++k) {
            float d = points[(size_t)p * D + k] - queries[(size_t)q * D + k];
            s += d * d;
        }
        if (s < best) { best = s; bi = p; }
    }
    nearest[q] = bi;
}

void solve(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    nn_thread_per_query<<<(Q + 127) / 128, 128>>>(points, queries, nearest, P, Q, D);
}
