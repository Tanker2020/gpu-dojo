#include <cuda_runtime.h>
#include <math.h>

// The textbook way: materialize P (M x N) and the gradient dS (M x N) in global memory and compute every product with one thread per output
// element, each running a plain dot-product loop (no tiling, no fusion).
__global__ void scores(const float* Q, const float* K, float* P, int M, int N, int d, float scale) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    float a = 0.f;
    for (int c = 0; c < d; ++c) a += Q[(size_t)i * d + c] * K[(size_t)j * d + c];
    P[(size_t)i * N + j] = a * scale;
}
__global__ void softmax_rows(float* P, int N) {          // one block per row
    __shared__ float red[32];
    float* row = P + (size_t)blockIdx.x * N;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, row[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < blockDim.x / 32; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float z = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { float e = expf(row[j] - mx); row[j] = e; z += e; }
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = z;
    __syncthreads();
    z = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) z += red[w];
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] /= z;
}
__global__ void dv_kernel(const float* P, const float* dO, float* dV, int M, int N, int dv) {   // dV[j][c] = sum_i P[i][j] dO[i][c]
    int c = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= N || c >= dv) return;
    float a = 0.f;
    for (int i = 0; i < M; ++i) a += P[(size_t)i * N + j] * dO[(size_t)i * dv + c];
    dV[(size_t)j * dv + c] = a;
}
__global__ void dp_kernel(const float* dO, const float* V, float* dS, int M, int N, int dv) {   // dP[i][j] = dO[i] . V[j]
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    float a = 0.f;
    for (int c = 0; c < dv; ++c) a += dO[(size_t)i * dv + c] * V[(size_t)j * dv + c];
    dS[(size_t)i * N + j] = a;
}
__global__ void ds_rows(const float* P, float* dS, int N) {   // dS = P * (dP - sum_j P dP), dP is in dS on entry
    __shared__ float red[32];
    const float* p = P + (size_t)blockIdx.x * N;
    float* g = dS + (size_t)blockIdx.x * N;
    float a = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) a += p[j] * g[j];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) a += red[w];
    for (int j = threadIdx.x; j < N; j += blockDim.x) g[j] = p[j] * (g[j] - a);
}
__global__ void dq_kernel(const float* dS, const float* K, float* dQ, int M, int N, int d, float scale) {   // dQ[i][c] = scale sum_j dS[i][j] K[j][c]
    int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || c >= d) return;
    float a = 0.f;
    for (int j = 0; j < N; ++j) a += dS[(size_t)i * N + j] * K[(size_t)j * d + c];
    dQ[(size_t)i * d + c] = a * scale;
}
__global__ void dk_kernel(const float* dS, const float* Q, float* dK, int M, int N, int d, float scale) {   // dK[j][c] = scale sum_i dS[i][j] Q[i][c]
    int c = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= N || c >= d) return;
    float a = 0.f;
    for (int i = 0; i < M; ++i) a += dS[(size_t)i * N + j] * Q[(size_t)i * d + c];
    dK[(size_t)j * d + c] = a * scale;
}

void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ, float* dK, float* dV, int M, int N, int d, int dv) {
    float *P, *dS;
    cudaMalloc(&P, (size_t)M * N * sizeof(float));
    cudaMalloc(&dS, (size_t)M * N * sizeof(float));
    const float scale = 1.0f / sqrtf((float)d);
    scores<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(Q, K, P, M, N, d, scale);
    softmax_rows<<<M, 256>>>(P, N);
    dv_kernel<<<dim3((dv + 15) / 16, (N + 15) / 16), dim3(16, 16)>>>(P, dO, dV, M, N, dv);
    dp_kernel<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(dO, V, dS, M, N, dv);
    ds_rows<<<M, 256>>>(P, dS, N);
    dq_kernel<<<dim3((d + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(dS, K, dQ, M, N, d, scale);
    dk_kernel<<<dim3((d + 15) / 16, (N + 15) / 16), dim3(16, 16)>>>(dS, Q, dK, M, N, d, scale);
    cudaFree(P);
    cudaFree(dS);
}
