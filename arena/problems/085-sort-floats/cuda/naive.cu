#include <cuda_runtime.h>
#include <math.h>

// Bitonic sorting network in global memory: pad to a power of two P with +infinity, then for k = 2, 4, ..., P and
// j = k/2, ..., 1 launch one compare-exchange kernel (log2(P) * (log2(P) + 1) / 2 launches, each sweeping the whole array).
__global__ void pad_copy(const float* in, float* a, int N, int P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P) a[i] = i < N ? in[i] : INFINITY;
}
__global__ void exchange(float* a, int j, int k, int P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    int l = i ^ j;
    if (l > i) {
        bool up = (i & k) == 0;
        float x = a[i], y = a[l];
        if ((x > y) == up) { a[i] = y; a[l] = x; }
    }
}
__global__ void copy_out(const float* a, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i];
}

void solve(const float* input, float* output, int N) {
    int P = 1;
    while (P < N) P <<= 1;
    float* a;
    cudaMalloc(&a, (size_t)P * 4);
    int blocks = (P + 255) / 256;
    pad_copy<<<blocks, 256>>>(input, a, N, P);
    for (int k = 2; k <= P; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
            exchange<<<blocks, 256>>>(a, j, k, P);
    copy_out<<<(N + 255) / 256, 256>>>(a, output, N);
    cudaFree(a);
}
