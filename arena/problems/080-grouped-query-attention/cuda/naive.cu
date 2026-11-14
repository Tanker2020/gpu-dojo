#include <cuda_runtime.h>
#include <math.h>

// Naive: do what a framework's reference implementation does.
//   1. "repeat_kv": copy K and V so that every query head has its own copy (Hq/Hkv times the memory),
//   2. run the three textbook kernels (scores, softmax, weighted sum) per head with the S x S scores in global memory.
__global__ void expand_kv(const float* K, const float* V, float* Ke, float* Ve, int Hq, int Hkv, size_t headElems,
                          size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t bh = idx / headElems, within = idx % headElems;
    size_t b = bh / Hq, h = bh % Hq;
    size_t src = (b * Hkv + h / (Hq / Hkv)) * headElems + within;
    Ke[idx] = K[src];
    Ve[idx] = V[src];
}

__global__ void scores(const float* Q, const float* Ke, float* P, int Sq, int Skv, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Sq || j >= Skv) return;
    size_t bh = blockIdx.z;
    const float* q = Q + bh * Sq * d + (size_t)i * d;
    const float* k = Ke + bh * Skv * d + (size_t)j * d;
    float dot = 0.f;
    for (int c = 0; c < d; ++c) dot += q[c] * k[c];
    P[bh * Sq * Skv + (size_t)i * Skv + j] = dot * rsqrtf((float)d);
}

__global__ void softmax_rows(float* P, int Sq, int Skv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Sq) return;
    size_t bh = blockIdx.y;
    float* row = P + bh * Sq * Skv + (size_t)i * Skv;
    int n = Skv - Sq + i + 1;
    float mx = -INFINITY;
    for (int j = 0; j < n; ++j) mx = fmaxf(mx, row[j]);
    float z = 0.f;
    for (int j = 0; j < n; ++j) { row[j] = expf(row[j] - mx); z += row[j]; }
    for (int j = 0; j < Skv; ++j) row[j] = (j < n) ? row[j] / z : 0.f;
}

__global__ void weighted_sum(const float* P, const float* Ve, float* O, int Sq, int Skv, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Sq || c >= d) return;
    size_t bh = blockIdx.z;
    float acc = 0.f;
    for (int j = 0; j < Skv; ++j) acc += P[bh * Sq * Skv + (size_t)i * Skv + j] * Ve[bh * Skv * d + (size_t)j * d + c];
    O[bh * Sq * d + (size_t)i * d + c] = acc;
}

void solve(const float* Q, const float* K, const float* V, float* output,
           int B, int Hq, int Hkv, int Sq, int Skv, int d) {
    static float *Ke = nullptr, *Ve = nullptr, *P = nullptr;
    static size_t capKV = 0, capP = 0;
    size_t BH = (size_t)B * Hq;
    size_t needKV = BH * Skv * d, needP = BH * Sq * Skv;
    if (needKV > capKV) {
        if (Ke) { cudaFree(Ke); cudaFree(Ve); }
        cudaMalloc(&Ke, needKV * sizeof(float));
        cudaMalloc(&Ve, needKV * sizeof(float));
        capKV = needKV;
    }
    if (needP > capP) {
        if (P) cudaFree(P);
        cudaMalloc(&P, needP * sizeof(float));
        capP = needP;
    }
    expand_kv<<<(unsigned)((needKV + 255) / 256), 256>>>(K, V, Ke, Ve, Hq, Hkv, (size_t)Skv * d, needKV);
    scores<<<dim3((Skv + 15) / 16, (Sq + 15) / 16, (unsigned)BH), dim3(16, 16)>>>(Q, Ke, P, Sq, Skv, d);
    softmax_rows<<<dim3((Sq + 127) / 128, (unsigned)BH), 128>>>(P, Sq, Skv);
    weighted_sum<<<dim3((d + 15) / 16, (Sq + 15) / 16, (unsigned)BH), dim3(16, 16)>>>(P, Ve, output, Sq, Skv, d);
}
