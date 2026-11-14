#include <cuda_runtime.h>

// Two kernels. (1) One block per row: block reductions give mean, rstd and the two row means of the backward formula, and dx is written; the row's
// mean and rstd are saved in scratch arrays. (2) One thread per COLUMN: a serial loop over all N rows accumulates dgamma[j] and dbeta[j]
// (consecutive threads read consecutive columns, so the loads are coalesced).
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
    return t;
}

__global__ void dx_rows(const float* dy, const float* x, const float* gamma, float* dx, float* mean_out, float* rstd_out, int N, int D, float eps) {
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
    }
    if (threadIdx.x == 0) { mean_out[i] = mean; rstd_out[i] = rstd; }
}

__global__ void dgamma_cols(const float* dy, const float* x, const float* mean, const float* rstd, float* dgamma, float* dbeta, int N, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    float dg = 0.f, db = 0.f;
    for (int i = 0; i < N; ++i) {
        float d = dy[(size_t)i * D + j];
        dg += d * (x[(size_t)i * D + j] - mean[i]) * rstd[i];
        db += d;
    }
    dgamma[j] = dg;
    dbeta[j] = db;
}

void solve(const float* dy, const float* x, const float* gamma, float* dx, float* dgamma, float* dbeta, int N, int D, float eps) {
    float *mean, *rstd;
    cudaMalloc(&mean, (size_t)N * sizeof(float));
    cudaMalloc(&rstd, (size_t)N * sizeof(float));
    int threads = D >= 256 ? 256 : (D + 31) / 32 * 32;
    dx_rows<<<N, threads>>>(dy, x, gamma, dx, mean, rstd, N, D, eps);
    dgamma_cols<<<(D + 127) / 128, 128>>>(dy, x, mean, rstd, dgamma, dbeta, N, D);
    cudaFree(mean);
    cudaFree(rstd);
}
