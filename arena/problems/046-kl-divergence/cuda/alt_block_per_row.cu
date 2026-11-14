#include <cuda_runtime.h>
#include <math.h>

#define THREADS 256

// Block per row for every shape (scalar loads, a shared-memory tree). Perfect for long rows; for rows of 64
// entries 192 of the 256 threads of each block have nothing to do.
__global__ void kl_block_row_all(const float* P, const float* Q, float* out, int C) {
    __shared__ float s[THREADS];
    int t = threadIdx.x;
    const float* p = P + (size_t)blockIdx.x * C;
    const float* q = Q + (size_t)blockIdx.x * C;
    float acc = 0.0f;
    for (int j = t; j < C; j += THREADS)
        if (p[j] > 0.0f) acc += p[j] * logf(p[j] / q[j]);
    s[t] = acc;
    __syncthreads();
    for (int o = THREADS / 2; o > 0; o >>= 1) { if (t < o) s[t] += s[t + o]; __syncthreads(); }
    if (t == 0) out[blockIdx.x] = s[0];
}

void solve(const float* P, const float* Q, float* out, int N, int C) {
    kl_block_row_all<<<N, THREADS>>>(P, Q, out, C);
}
