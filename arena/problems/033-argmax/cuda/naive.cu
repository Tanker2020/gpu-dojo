#include <cuda_runtime.h>

// Naive: one block of 1024 threads scans the whole array (thread t looks at t, t+1024, ...), then a
// shared-memory tree picks the best pair. Correct and simple, but a block runs on one of the 66 SMs.
__global__ void argmax_one_block(const float* input, int* output, int N) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        if (input[i] > bv) { bv = input[i]; bi = i; }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = sv[threadIdx.x + s];
            int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) output[0] = si[0];
}

void solve(const float* input, int* output, int N) {
    argmax_one_block<<<1, 1024>>>(input, output, N);
}
