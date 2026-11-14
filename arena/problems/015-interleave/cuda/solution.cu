#include <cuda_runtime.h>

// One thread per input pair. The thread writes both floats with a single 8-byte store. Reads of
// a and b are coalesced, and consecutive threads write consecutive 8-byte slots of out.
__global__ void interleave_kernel(const float* a, const float* b, float2* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = make_float2(a[i], b[i]);
}

void solve(const float* a, const float* b, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    interleave_kernel<<<blocks, threads>>>(a, b, reinterpret_cast<float2*>(out), N);
}
