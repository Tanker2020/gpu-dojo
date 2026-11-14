#include <cuda_runtime.h>
#include <math.h>

// Naive: three kernels that materialize the whole M x N score matrix in global memory.
//   1. S = Q K^T / sqrt(d)      2. row-wise softmax in place      3. O = S V
__global__ void scores(const float* Q, const float* K, float* S, int M, int N, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    float dot = 0.f;
    for (int k = 0; k < d; ++k) dot += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
    S[(size_t)i * N + j] = dot * rsqrtf((float)d);
}

__global__ void softmax_rows(float* S, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    float* row = S + (size_t)i * N;
    float mx = -INFINITY;
    for (int j = 0; j < N; ++j) mx = fmaxf(mx, row[j]);
    float z = 0.f;
    for (int j = 0; j < N; ++j) { row[j] = expf(row[j] - mx); z += row[j]; }
    for (int j = 0; j < N; ++j) row[j] /= z;
}

__global__ void weighted_sum(const float* S, const float* V, float* O, int M, int N, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || c >= d) return;
    float acc = 0.f;
    for (int j = 0; j < N; ++j) acc += S[(size_t)i * N + j] * V[(size_t)j * d + c];
    O[(size_t)i * d + c] = acc;
}

void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d) {
    static float* S = nullptr;     // scratch, grown on demand
    static size_t cap = 0;
    size_t need = (size_t)M * N;
    if (need > cap) {
        if (S) cudaFree(S);
        cudaMalloc(&S, need * sizeof(float));
        cap = need;
    }
    scores<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(Q, K, S, M, N, d);
    softmax_rows<<<(M + 127) / 128, 128>>>(S, M, N);
    weighted_sum<<<dim3((d + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(S, V, output, M, N, d);
}
