#include <cuda_runtime.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output,
                                  int M, int N, float eps) {
    // TODO: normalize row blockIdx.x (or whichever mapping you choose)
}

// All pointers are device pointers. input and output are M x N row-major; gamma and beta have N elements.
void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    // TODO: choose a mapping of threads to rows and launch
    layer_norm_kernel<<<M, 256>>>(input, gamma, beta, output, M, N, eps);
}
