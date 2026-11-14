#include <cuda_runtime.h>
#include <math.h>

// Naive but memory-safe: the three textbook kernels (scores, softmax, weighted sum), run on chunks of query rows so
// that the scratch matrix has at most CHUNK_ELEMS floats (256 MB) instead of S x S.  Every chunk still writes its
// scores to global memory and reads them back twice.
#define D 64
#define CHUNK_ELEMS (64u << 20)

__global__ void scores(const float* Q, const float* K, float* P, int S, int rows, int row0) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rows || j >= S) return;
    const float* q = Q + (size_t)(row0 + i) * D;
    const float* k = K + (size_t)j * D;
    float dot = 0.f;
    for (int c = 0; c < D; ++c) dot += q[c] * k[c];
    P[(size_t)i * S + j] = dot * 0.125f;
}

__global__ void softmax_rows(float* P, float* lse, int S, int rows, int row0, int causal) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int n = causal ? row0 + i + 1 : S;
    float* row = P + (size_t)i * S;
    float mx = -INFINITY;
    for (int j = 0; j < n; ++j) mx = fmaxf(mx, row[j]);
    float z = 0.f;
    for (int j = 0; j < n; ++j) { row[j] = expf(row[j] - mx); z += row[j]; }
    for (int j = 0; j < S; ++j) row[j] = (j < n) ? row[j] / z : 0.f;
    lse[row0 + i] = mx + logf(z);
}

__global__ void weighted_sum(const float* P, const float* V, float* O, int S, int rows, int row0) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rows || c >= D) return;
    float acc = 0.f;
    for (int j = 0; j < S; ++j) acc += P[(size_t)i * S + j] * V[(size_t)j * D + c];
    O[(size_t)(row0 + i) * D + c] = acc;
}

void solve(const float* Q, const float* K, const float* V, float* output, float* lse, int S, int causal) {
    static float* P = nullptr;
    static size_t cap = 0;
    int chunk = (int)(CHUNK_ELEMS / (unsigned)S);
    if (chunk < 1) chunk = 1;
    if (chunk > S) chunk = S;
    size_t need = (size_t)chunk * S;
    if (need > cap) {
        if (P) cudaFree(P);
        cudaMalloc(&P, need * sizeof(float));
        cap = need;
    }
    for (int row0 = 0; row0 < S; row0 += chunk) {
        int rows = min(chunk, S - row0);
        scores<<<dim3((S + 15) / 16, (rows + 15) / 16), dim3(16, 16)>>>(Q, K, P, S, rows, row0);
        softmax_rows<<<(rows + 127) / 128, 128>>>(P, lse, S, rows, row0, causal);
        weighted_sum<<<dim3((D + 15) / 16, (rows + 15) / 16), dim3(16, 16)>>>(P, V, output, S, rows, row0);
    }
}
