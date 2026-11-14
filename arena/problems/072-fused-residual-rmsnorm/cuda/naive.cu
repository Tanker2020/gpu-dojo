#include <cuda_runtime.h>

#define THREADS 256

// Unfused: an elementwise add kernel (sum_out = x + residual), then a standard RMSNorm kernel that reads sum_out. Each kernel
// is individually fine; together they move 12 + 8 = 20 bytes per element instead of 16, and the intermediate makes an extra
// round trip through DRAM.
__global__ void add_kernel(const float* x, const float* res, float* sum_out, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) sum_out[i] = x[i] + res[i];
}

__global__ void rms_norm_kernel(const float* in, const float* w, float* out, int N, float eps) {
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float factor;
    const float* xr = in + (size_t)blockIdx.x * N;
    float* yr = out + (size_t)blockIdx.x * N;
    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += THREADS) s += xr[j] * xr[j];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = lane < THREADS / 32 ? warp_sums[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) factor = rsqrtf(s / N + eps);
    }
    __syncthreads();
    float f = factor;
    for (int j = threadIdx.x; j < N; j += THREADS) yr[j] = xr[j] * f * w[j];
}

void solve(const float* x, const float* residual, const float* weight, float* sum_out, float* out, int M, int N, float eps) {
    long long total = (long long)M * N;
    add_kernel<<<(int)((total + 255) / 256), 256>>>(x, residual, sum_out, total);
    rms_norm_kernel<<<M, THREADS>>>(sum_out, weight, out, N, eps);
}
