#include <cuda_runtime.h>
#include <math.h>

// One thread per output element. The gate is input[i], the value is input[i + N].
// a / (1 + expf(-a)) is stable for both signs of a: expf(-a) may overflow to +inf (a very negative),
// and a / inf is a clean (signed) zero.
__global__ void swiglu_kernel(const float* input, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float a = input[i];
        float b = input[i + N];
        out[i] = a / (1.0f + expf(-a)) * b;
    }
}

void solve(const float* input, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads>>>(input, out, N);
}
