#include <cuda_runtime.h>
#include <math.h>

// One thread per output element. gelu uses the tanh approximation; tanhf saturates correctly,
// so |a| = 100 (u of about 1e5) gives exactly +-1 and no NaN.
__global__ void geglu_kernel(const float* input, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float a = input[i];
        float b = input[i + N];
        float u = 0.7978845608f * (a + 0.044715f * a * a * a);
        out[i] = 0.5f * a * (1.0f + tanhf(u)) * b;
    }
}

void solve(const float* input, float* out, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    geglu_kernel<<<blocks, threads>>>(input, out, N);
}
