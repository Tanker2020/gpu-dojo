#include <cuda_runtime.h>

// Vectorized variant: each thread handles four consecutive floats with one 128-bit load per
// array and one 128-bit store. cudaMalloc'd pointers are 256-byte aligned, so the float4 casts
// are legal; the last N % 4 elements are handled by a scalar tail.
__global__ void saxpy_vec4(const float4* x, const float4* y, float4* out, float a, int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 xv = x[i], yv = y[i], r;
        r.x = a * xv.x + yv.x;
        r.y = a * xv.y + yv.y;
        r.z = a * xv.z + yv.z;
        r.w = a * xv.w + yv.w;
        out[i] = r;
    }
}

__global__ void saxpy_tail(const float* x, const float* y, float* out, float a, int start, int N) {
    int i = start + threadIdx.x;
    if (i < N) out[i] = a * x[i] + y[i];
}

void solve(const float* x, const float* y, float* out, float a, int N) {
    int N4 = N / 4;
    if (N4 > 0) {
        int threads = 256;
        int blocks = (N4 + threads - 1) / threads;
        saxpy_vec4<<<blocks, threads>>>((const float4*)x, (const float4*)y, (float4*)out, a, N4);
    }
    if (N % 4) saxpy_tail<<<1, 4>>>(x, y, out, a, N4 * 4, N);
}
