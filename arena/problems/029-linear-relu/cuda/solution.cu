#include <cuda_runtime.h>

#define T 16

// 16x16 tiled matrix multiply with a fused bias + ReLU epilogue. Each block computes a 16x16 tile of Y.
// Tiles of X (rows b, columns k) and W (rows o, columns k) are loaded with coalesced reads; W's tile is
// stored transposed in shared memory so the inner loop reads it conflict-free.
__global__ void linear_relu_kernel(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    __shared__ float xs[T][T];
    __shared__ float ws[T][T + 1];
    int b = blockIdx.y * T + threadIdx.y;
    int o = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < in_f; k0 += T) {
        int kx = k0 + threadIdx.x;
        xs[threadIdx.y][threadIdx.x] = (b < batch && kx < in_f) ? X[(size_t)b * in_f + kx] : 0.0f;
        int orow = blockIdx.x * T + threadIdx.y;
        ws[threadIdx.x][threadIdx.y] = (orow < out_f && kx < in_f) ? W[(size_t)orow * in_f + kx] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; ++k) acc = fmaf(xs[threadIdx.y][k], ws[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (b < batch && o < out_f) {
        float v = acc + bias[o];
        Y[(size_t)b * out_f + o] = v > 0.0f ? v : 0.0f;
    }
}

void solve(const float* X, const float* W, const float* bias, float* Y, int batch, int in_f, int out_f) {
    dim3 threads(T, T);
    dim3 blocks((out_f + T - 1) / T, (batch + T - 1) / T);
    linear_relu_kernel<<<blocks, threads>>>(X, W, bias, Y, batch, in_f, out_f);
}
