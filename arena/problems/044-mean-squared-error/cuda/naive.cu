#include <cuda_runtime.h>

#define THREADS 256

// Naive: the "obvious" two-step version. Step 1 materialises the squared errors in an N-float temporary,
// step 2 is a standard reduction (shared-memory tree per block, one atomicAdd per block into `out`).
// Correct and accurate, but it moves 16 bytes per element (read 8, write 4, read 4) instead of 8.
__global__ void squared_error(const float* pred, const float* target, float* tmp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { float d = pred[i] - target[i]; tmp[i] = d * d; }
}

__global__ void sum_scaled(const float* tmp, float* out, int N) {
    __shared__ float s[THREADS];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[threadIdx.x] = i < N ? tmp[i] : 0.0f;
    __syncthreads();
    for (int o = THREADS / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0] / (float)N);
}

void solve(const float* pred, const float* target, float* out, int N) {
    static float* tmp = nullptr;
    static int cap = 0;
    if (N > cap) {
        if (tmp) cudaFree(tmp);
        cudaMalloc(&tmp, (size_t)N * sizeof(float));
        cap = N;
    }
    int blocks = (N + THREADS - 1) / THREADS;
    cudaMemset(out, 0, sizeof(float));
    squared_error<<<blocks, THREADS>>>(pred, target, tmp, N);
    sum_scaled<<<blocks, THREADS>>>(tmp, out, N);
}
