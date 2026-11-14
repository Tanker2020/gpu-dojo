#include <cuda_runtime.h>
#include <math.h>

// The eager, op-by-op version: every operation is its own simple kernel and every intermediate goes through global memory.
//   layernorm: one block per row (shared-memory reductions);  matmul: classic 16 x 16 shared-memory tiles;  attention: scores for all heads are
//   materialized (H x S x S floats), a masked row softmax, and a weighted sum;  residual adds and GELU are separate elementwise kernels.
__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b, float* __restrict__ out, int D) {
    __shared__ float red[2][128];
    const float* row = x + (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) s += row[c];
    red[0][threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[0][threadIdx.x] += red[0][threadIdx.x + o]; __syncthreads(); }
    const float mean = red[0][0] / D;
    float q = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) { const float d = row[c] - mean; q += d * d; }
    red[1][threadIdx.x] = q;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[1][threadIdx.x] += red[1][threadIdx.x + o]; __syncthreads(); }
    const float rstd = rsqrtf(red[1][0] / D + 1e-5f);
    for (int c = threadIdx.x; c < D; c += blockDim.x) out[(size_t)blockIdx.x * D + c] = (row[c] - mean) * rstd * g[c] + b[c];
}
__global__ void matmul_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[16][16], Bs[16][16];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty, col = blockIdx.x * 16 + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        As[ty][tx] = (row < M && k0 + tx < K) ? A[(size_t)row * K + k0 + tx] : 0.f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(size_t)(k0 + ty) * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < 16; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}
__global__ void scores_kernel(const float* __restrict__ Q, const float* __restrict__ K, float* __restrict__ P, int S, int D, int dh, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, h = blockIdx.z;
    if (i >= S || j >= S) return;
    float a = 0.f;
    for (int c = 0; c < dh; ++c) a += Q[(size_t)i * D + h * dh + c] * K[(size_t)j * D + h * dh + c];
    P[((size_t)h * S + i) * S + j] = a * scale;
}
__global__ void softmax_kernel(float* __restrict__ P, int S) {      // one block per (row, head); causal: only j <= i
    __shared__ float red[256];
    float* row = P + ((size_t)blockIdx.y * S + blockIdx.x) * S;
    const int n = blockIdx.x + 1;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, row[j]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    mx = red[0];
    __syncthreads();
    float z = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = expf(row[j] - mx); row[j] = e; z += e; }
    red[threadIdx.x] = z;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    z = red[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] /= z;
}
__global__ void pv_kernel(const float* __restrict__ P, const float* __restrict__ V, float* __restrict__ O, int S, int D, int dh) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, h = blockIdx.z;
    if (i >= S || c >= dh) return;
    float a = 0.f;
    for (int j = 0; j <= i; ++j) a += P[((size_t)h * S + i) * S + j] * V[(size_t)j * D + h * dh + c];
    O[(size_t)i * D + h * dh + c] = a;
}
__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void gelu_kernel(float* __restrict__ v, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float u = v[i]; v[i] = 0.5f * u * (1.f + tanhf(0.7978845608028654f * (u + 0.044715f * u * u * u))); }
}
static void mm(const float* A, const float* B, float* C, int M, int N, int K) {
    matmul_kernel<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(A, B, C, M, N, K);
}
void solve(const float* x, const float* ln1_g, const float* ln1_b, const float* Wq, const float* Wk, const float* Wv, const float* Wo,
           const float* ln2_g, const float* ln2_b, const float* W1, const float* W2, float* out, int S, int D, int H, int F) {
    const size_t sd = (size_t)S * D;
    float *buf, *P;
    cudaMalloc(&buf, (8 * sd + (size_t)S * F) * sizeof(float));
    cudaMalloc(&P, (size_t)H * S * S * sizeof(float));
    float *h1 = buf, *q = h1 + sd, *k = q + sd, *v = k + sd, *a = v + sd, *ao = a + sd, *x2 = ao + sd, *h2 = x2 + sd, *m = h2 + sd;
    const int dh = D / H;
    layernorm_kernel<<<S, 128>>>(x, ln1_g, ln1_b, h1, D);
    mm(h1, Wq, q, S, D, D); mm(h1, Wk, k, S, D, D); mm(h1, Wv, v, S, D, D);
    scores_kernel<<<dim3((S + 15) / 16, (S + 15) / 16, H), dim3(16, 16)>>>(q, k, P, S, D, dh, 1.0f / sqrtf((float)dh));
    softmax_kernel<<<dim3(S, H), 256>>>(P, S);
    pv_kernel<<<dim3((dh + 15) / 16, (S + 15) / 16, H), dim3(16, 16)>>>(P, v, a, S, D, dh);
    mm(a, Wo, ao, S, D, D);
    add_kernel<<<(unsigned)((sd + 255) / 256), 256>>>(x, ao, x2, sd);
    layernorm_kernel<<<S, 128>>>(x2, ln2_g, ln2_b, h2, D);
    mm(h2, W1, m, S, F, D);
    gelu_kernel<<<(unsigned)(((size_t)S * F + 255) / 256), 256>>>(m, (size_t)S * F);
    mm(m, W2, ao, S, D, F);
    add_kernel<<<(unsigned)((sd + 255) / 256), 256>>>(x2, ao, out, sd);
    cudaFree(buf);
    cudaFree(P);
}
