#include <cuda_runtime.h>
#include <math.h>

// Stage the block's 3*blockDim.x floats of p and q in shared memory with fully coalesced loads,
// then read the triples from shared memory.
__global__ void distance_kernel(const float* p, const float* q, float* out, int N) {
    extern __shared__ float s[];
    float* sp = s;
    float* sq = s + 3 * blockDim.x;
    int base = blockIdx.x * blockDim.x;
    for (int j = threadIdx.x; j < 3 * (int)blockDim.x; j += blockDim.x) {
        int g = 3 * base + j;
        bool ok = g < 3 * N;
        sp[j] = ok ? p[g] : 0.0f;
        sq[j] = ok ? q[g] : 0.0f;
    }
    __syncthreads();
    int i = base + threadIdx.x;
    if (i < N) {
        float dx = sp[3 * threadIdx.x] - sq[3 * threadIdx.x];
        float dy = sp[3 * threadIdx.x + 1] - sq[3 * threadIdx.x + 1];
        float dz = sp[3 * threadIdx.x + 2] - sq[3 * threadIdx.x + 2];
        out[i] = sqrtf(dx * dx + dy * dy + dz * dz);
    }
}

void solve(const float* p, const float* q, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    distance_kernel<<<blocks, threads, 6 * threads * sizeof(float)>>>(p, q, out, N);
}
