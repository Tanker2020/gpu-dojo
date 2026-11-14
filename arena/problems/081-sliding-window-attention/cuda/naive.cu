#include <cuda_runtime.h>
#include <math.h>

// Naive: ordinary masked attention, head after head.  The full S x S score matrix of a head is written to global
// memory, softmaxed row by row (the window is only a mask) and multiplied with V, so the cost is O(S^2) although
// every row only needs W keys.
__global__ void scores(const float* Q, const float* K, float* P, int S, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= S || j >= S) return;
    float dot = 0.f;
    for (int k = 0; k < d; ++k) dot += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
    P[(size_t)i * S + j] = dot * rsqrtf((float)d);
}

__global__ void softmax_rows(float* P, int S, int W) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S) return;
    float* row = P + (size_t)i * S;
    long long lo = (long long)i - W + 1;
    int first = lo > 0 ? (int)lo : 0;
    float mx = -INFINITY;
    for (int j = first; j <= i; ++j) mx = fmaxf(mx, row[j]);
    float z = 0.f;
    for (int j = first; j <= i; ++j) { row[j] = expf(row[j] - mx); z += row[j]; }
    for (int j = 0; j < S; ++j) row[j] = (j >= first && j <= i) ? row[j] / z : 0.f;
}

__global__ void weighted_sum(const float* P, const float* V, float* O, int S, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= S || c >= d) return;
    float acc = 0.f;
    for (int j = 0; j < S; ++j) acc += P[(size_t)i * S + j] * V[(size_t)j * d + c];
    O[(size_t)i * d + c] = acc;
}

void solve(const float* Q, const float* K, const float* V, float* output, int H, int S, int d, int W) {
    static float* P = nullptr;     // one S x S matrix, reused for every head
    static size_t cap = 0;
    size_t need = (size_t)S * S;
    if (need > cap) {
        if (P) cudaFree(P);
        cudaMalloc(&P, need * sizeof(float));
        cap = need;
    }
    for (int h = 0; h < H; ++h) {
        size_t off = (size_t)h * S * d;
        scores<<<dim3((S + 15) / 16, (S + 15) / 16), dim3(16, 16)>>>(Q + off, K + off, P, S, d);
        softmax_rows<<<(S + 127) / 128, 128>>>(P, S, W);
        weighted_sum<<<dim3((d + 15) / 16, (S + 15) / 16), dim3(16, 16)>>>(P, V + off, output + off, S, d);
    }
}
