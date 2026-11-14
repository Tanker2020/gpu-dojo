#include <cuda_runtime.h>

#define TPB 128
#define OPT 4                        // outputs per thread
#define MAXK 2047

// Each block produces TPB*OPT consecutive outputs. The filter and the input slice they need
// (TPB*OPT + K - 1 elements) are staged in shared memory; each thread computes OPT neighbouring
// outputs, so one shared-memory read of the input feeds up to OPT multiply-adds (register blocking).
__global__ void conv1d_kernel(const float* input, const float* kernel, float* out, int N, int K) {
    extern __shared__ float smem[];
    float* sk = smem;                       // K taps
    float* sx = smem + K;                   // TPB*OPT + K - 1 inputs
    int outputs = N - K + 1;
    int base = blockIdx.x * (TPB * OPT);
    for (int j = threadIdx.x; j < K; j += TPB) sk[j] = kernel[j];
    int tile = TPB * OPT + K - 1;
    for (int j = threadIdx.x; j < tile; j += TPB) sx[j] = (base + j < N) ? input[base + j] : 0.0f;
    __syncthreads();
    int t0 = threadIdx.x * OPT;
    float acc[OPT] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < K; ++j) {
        float w = sk[j];
        #pragma unroll
        for (int r = 0; r < OPT; ++r) acc[r] = fmaf(sx[t0 + r + j], w, acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < OPT; ++r)
        if (base + t0 + r < outputs) out[base + t0 + r] = acc[r];
}

void solve(const float* input, const float* kernel, float* out, int N, int K) {
    int outputs = N - K + 1;
    int blocks = (outputs + TPB * OPT - 1) / (TPB * OPT);
    size_t smem = (size_t)(K + TPB * OPT + K - 1) * sizeof(float);
    conv1d_kernel<<<blocks, TPB, smem>>>(input, kernel, out, N, K);
}
