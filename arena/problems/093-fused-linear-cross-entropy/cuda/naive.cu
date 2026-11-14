#include <cuda_runtime.h>

// The textbook pipeline: (1) materialize logits = X * W^TL for a chunk of rows in global memory with a 16 x 16 shared-memory tiled GEMM,
// (2) one block per row computes the stable log-sum-exp minus the label logit, (3) a last kernel averages. The logits are processed in chunks
// of at most 64 MB so that the very large tests (which would need 17 GB for the full matrix) still fit in memory.
#define TL 16

__global__ void logits_gemm(const float* X, const float* W, float* Z, int rows, int D, int C, int row0) {
    __shared__ float xs[TL][TL], ws[TL][TL];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * TL + ty, c = blockIdx.x * TL + tx;
    float acc = 0.f;
    for (int d0 = 0; d0 < D; d0 += TL) {
        xs[ty][tx] = (i < rows && d0 + tx < D) ? X[(size_t)(row0 + i) * D + d0 + tx] : 0.f;
        int wc = blockIdx.x * TL + ty;                                  // this thread loads W[wc][d0 + tx]; stored transposed
        ws[tx][ty] = (wc < C && d0 + tx < D) ? W[(size_t)wc * D + d0 + tx] : 0.f;
        __syncthreads();
        for (int k = 0; k < TL; ++k) acc += xs[ty][k] * ws[k][tx];
        __syncthreads();
    }
    if (i < rows && c < C) Z[(size_t)i * C + c] = acc;
}

__global__ void row_loss(const float* Z, const int* labels, float* row_out, int rows, int C, int row0) {
    __shared__ float red[32];
    int i = blockIdx.x, tid = threadIdx.x;
    const float* z = Z + (size_t)i * C;
    float m = -INFINITY;
    for (int c = tid; c < C; c += blockDim.x) m = fmaxf(m, z[c]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < blockDim.x / 32; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float s = 0.f;
    for (int c = tid; c < C; c += blockDim.x) s += expf(z[c] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
        row_out[row0 + i] = m + logf(t) - z[labels[row0 + i]];
    }
}

__global__ void mean_kernel(const float* v, float* out, int N) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += v[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < blockDim.x / 32; ++w) t += red[w];
        out[0] = t / N;
    }
}

void solve(const float* X, const float* W, const int* labels, float* loss, int N, int D, int C) {
    size_t chunk_rows = (size_t)(16u << 20) / (size_t)C;               // 16M floats = 64 MB of logits per chunk
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > (size_t)N) chunk_rows = N;
    float *Z, *rows_loss;
    cudaMalloc(&Z, chunk_rows * C * sizeof(float));
    cudaMalloc(&rows_loss, (size_t)N * sizeof(float));
    for (int r0 = 0; r0 < N; r0 += (int)chunk_rows) {
        int rows = (int)std::min<size_t>(chunk_rows, N - r0);
        logits_gemm<<<dim3((C + TL - 1) / TL, (rows + TL - 1) / TL), dim3(TL, TL)>>>(X, W, Z, rows, D, C, r0);
        row_loss<<<rows, 256>>>(Z, labels, rows_loss, rows, C, r0);
    }
    mean_kernel<<<1, 1024>>>(rows_loss, loss, N);
    cudaFree(Z);
    cudaFree(rows_loss);
}
