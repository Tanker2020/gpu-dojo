#include <cuda_runtime.h>

// One block per row does everything for that row: the block reductions (mean, rstd, the two row means), dx, and the contribution of the row to
// dgamma and dbeta, added to the global output arrays with atomicAdd (every element of dy issues two atomics; N * D atomics per output arrays of only D
// addresses). Fewer kernels and a single pass over x and dy, but the atomics on one address from thousands of rows serialize in the L2.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
    return t;
}

__global__ void ln_rows_atomic(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    __shared__ float red[32];
    int i = blockIdx.x;
    const float* xr = x + (size_t)i * D;
    const float* dr = dy + (size_t)i * D;
    float s = 0.f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) s += xr[j];
    float mean = block_sum(s, red) / D;
    float q = 0.f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) { float d = xr[j] - mean; q += d * d; }
    float rstd = rsqrtf(block_sum(q, red) / D + eps);
    float a = 0.f, b = 0.f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float g = dr[j] * gamma[j];
        a += g;
        b += g * (xr[j] - mean) * rstd;
    }
    a = block_sum(a, red) / D;
    b = block_sum(b, red) / D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float g = dr[j] * gamma[j];
        float xh = (xr[j] - mean) * rstd;
        dx[(size_t)i * D + j] = rstd * (g - a - xh * b);
        atomicAdd(&dgamma[j], dr[j] * xh);
        atomicAdd(&dbeta[j], dr[j]);
    }
}

void solve(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    cudaMemset(dgamma, 0, (size_t)D * sizeof(float));
    cudaMemset(dbeta, 0, (size_t)D * sizeof(float));
    int threads = D >= 256 ? 256 : (D + 31) / 32 * 32;
    ln_rows_atomic<<<N, threads>>>(dy, x, gamma, dx, dgamma, dbeta, N, D, eps);
}
