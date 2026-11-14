#include <cuda_runtime.h>
#include <math.h>

// Naive: batch the three textbook kernels over (batch, head) with blockIdx.z. Every head gets its own S x S
// score matrix in global memory (B*H*S*S floats of scratch) and the padding mask is applied inside the softmax.
__global__ void scores(const float* Q, const float* K, float* P, int S, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= S || j >= S) return;
    size_t bh = blockIdx.z;
    const float* q = Q + bh * S * d + (size_t)i * d;
    const float* k = K + bh * S * d + (size_t)j * d;
    float dot = 0.f;
    for (int c = 0; c < d; ++c) dot += q[c] * k[c];
    P[bh * S * S + (size_t)i * S + j] = dot * rsqrtf((float)d);
}

__global__ void softmax_rows(float* P, const int* lens, int H, int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    size_t bh = blockIdx.y;
    int n = lens[bh / H];
    float* row = P + bh * S * S + (size_t)i * S;
    float mx = -INFINITY;
    for (int j = 0; j < n; ++j) mx = fmaxf(mx, row[j]);
    float z = 0.f;
    for (int j = 0; j < n; ++j) { row[j] = expf(row[j] - mx); z += row[j]; }
    for (int j = 0; j < S; ++j) row[j] = (j < n) ? row[j] / z : 0.f;
}

__global__ void weighted_sum(const float* P, const float* V, float* O, int S, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= S || c >= d) return;
    size_t bh = blockIdx.z;
    float acc = 0.f;
    for (int j = 0; j < S; ++j) acc += P[bh * S * S + (size_t)i * S + j] * V[bh * S * d + (size_t)j * d + c];
    O[bh * S * d + (size_t)i * d + c] = acc;
}

void solve(const float* Q, const float* K, const float* V, const int* lens, float* output,
           int B, int H, int S, int d) {
    static float* P = nullptr;     // scratch, grown on demand
    static size_t cap = 0;
    size_t need = (size_t)B * H * S * S;
    if (need > cap) {
        if (P) cudaFree(P);
        cudaMalloc(&P, need * sizeof(float));
        cap = need;
    }
    int BH = B * H;
    scores<<<dim3((S + 15) / 16, (S + 15) / 16, BH), dim3(16, 16)>>>(Q, K, P, S, d);
    softmax_rows<<<dim3((S + 127) / 128, BH), 128>>>(P, lens, H, S);
    weighted_sum<<<dim3((d + 15) / 16, (S + 15) / 16, BH), dim3(16, 16)>>>(P, V, output, S, d);
}
