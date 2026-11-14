#include <cuda_runtime.h>
#include <math.h>

#define THREADS 256

// Block per row for every shape, three plain passes over the row (max, sum of exp, label), a shared-memory
// reduction each, and ONE atomicAdd of loss / N per row. Simple and robust; for short rows most of the block is idle.
__global__ void ce_block_per_row(const float* logits, const int* labels, float* out, int N, int C) {
    __shared__ float s[THREADS];
    int row = blockIdx.x, t = threadIdx.x;
    const float* x = logits + (size_t)row * C;
    float m = -INFINITY;
    for (int j = t; j < C; j += THREADS) m = fmaxf(m, x[j]);
    s[t] = m;
    __syncthreads();
    for (int o = THREADS / 2; o > 0; o >>= 1) { if (t < o) s[t] = fmaxf(s[t], s[t + o]); __syncthreads(); }
    float M = s[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = t; j < C; j += THREADS) sum += expf(x[j] - M);
    s[t] = sum;
    __syncthreads();
    for (int o = THREADS / 2; o > 0; o >>= 1) { if (t < o) s[t] += s[t + o]; __syncthreads(); }
    if (t == 0) atomicAdd(out, (M + logf(s[0]) - x[labels[row]]) / (float)N);
}

void solve(const float* logits, const int* labels, float* out, int N, int C) {
    cudaMemset(out, 0, sizeof(float));
    ce_block_per_row<<<N, THREADS>>>(logits, labels, out, N, C);
}
