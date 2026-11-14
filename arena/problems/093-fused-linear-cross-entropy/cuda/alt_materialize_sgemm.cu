#include <cuda_runtime.h>

// "Materialize, but do it well": the logits of a chunk of rows are written to global memory by the same register-blocked SGEMM the fused solution uses
// (128 x 128 tiles, 8 x 8 per thread), and then a row-wise kernel (one block per row: max, sum of exp, label logit) turns them into per-row losses.
// This isolates what fusion itself buys: the GEMM is as fast as in the solution, but every logit is written to memory and read back (8 bytes per logit).
// Chunks of at most 256 MB of logits keep the very large tests in memory.
#define BM 128
#define BN 128
#define BK 8
#define LD 132

__global__ void __launch_bounds__(256) logits_sgemm(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Z,
                                                  int rows, int D, int C, int row0) {
    __shared__ __align__(16) float As[BK][LD];
    __shared__ __align__(16) float Bs[BK][LD];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const bool vec = (D & 3) == 0;
    float acc[8][8];
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const int ld_row = tid >> 1, ld_k = (tid & 1) * 4;
    for (int k0 = 0; k0 < D; k0 += BK) {
        int gr = r0 + ld_row, gc = col0 + ld_row, gk = k0 + ld_k;
        float xa[4], wb[4];
        if (vec && gk + 3 < D) {
            float4 t4 = gr < rows ? *reinterpret_cast<const float4*>(&X[(size_t)(row0 + gr) * D + gk]) : make_float4(0, 0, 0, 0);
            xa[0] = t4.x; xa[1] = t4.y; xa[2] = t4.z; xa[3] = t4.w;
            t4 = gc < C ? *reinterpret_cast<const float4*>(&W[(size_t)gc * D + gk]) : make_float4(0, 0, 0, 0);
            wb[0] = t4.x; wb[1] = t4.y; wb[2] = t4.z; wb[3] = t4.w;
        } else {
            for (int e = 0; e < 4; ++e) {
                xa[e] = (gr < rows && gk + e < D) ? X[(size_t)(row0 + gr) * D + gk + e] : 0.0f;
                wb[e] = (gc < C && gk + e < D) ? W[(size_t)gc * D + gk + e] : 0.0f;
            }
        }
        for (int e = 0; e < 4; ++e) { As[ld_k + e][ld_row] = xa[e]; Bs[ld_k + e][ld_row] = wb[e]; }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            float4 a1 = *reinterpret_cast<const float4*>(&As[k][64 + ty * 4]);
            float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4]);
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; ++i) {
        int r = r0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (r >= rows) continue;
        for (int j = 0; j < 8; ++j) {
            int c = col0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
            if (c < C) Z[(size_t)r * C + c] = acc[i][j];
        }
    }
}

__global__ void row_loss(const float* Z, const int* labels, float* row_out, int C, int row0) {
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
    for (int c = tid; c < C; c += blockDim.x) s += __expf(z[c] - m);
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
    size_t chunk_rows = (size_t)(64u << 20) / (size_t)C;               // 64M floats = 256 MB of logits per chunk
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > (size_t)N) chunk_rows = N;
    float *Z, *rows_loss;
    cudaMalloc(&Z, chunk_rows * C * sizeof(float));
    cudaMalloc(&rows_loss, (size_t)N * sizeof(float));
    for (int r0 = 0; r0 < N; r0 += (int)chunk_rows) {
        int rows = (int)std::min<size_t>(chunk_rows, N - r0);
        logits_sgemm<<<dim3((C + BN - 1) / BN, (rows + BM - 1) / BM), 256>>>(X, W, Z, rows, D, C, r0);
        row_loss<<<rows, 256>>>(Z, labels, rows_loss, C, r0);
    }
    mean_kernel<<<1, 1024>>>(rows_loss, loss, N);
    cudaFree(Z);
    cudaFree(rows_loss);
}
