#include <cuda_runtime.h>

// Fused (one pass over the data) but scalar: one element per thread, bias corrections computed per element with powf.
// Shows how much the fusion alone buys: the traffic is already the minimum, but every element pays two powf calls and
// there are no vector loads.
__global__ void adamw_fused(const float* __restrict__ grad, float* __restrict__ param, float* __restrict__ m, float* __restrict__ v,
                            int N, int step, float lr, float b1, float b2, float eps, float wd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = grad[i];
    float mi = b1 * m[i] + (1.0f - b1) * g;
    float vi = b2 * v[i] + (1.0f - b2) * g * g;
    float mhat = mi / (1.0f - powf(b1, (float)step));
    float vhat = vi / (1.0f - powf(b2, (float)step));
    float p = param[i];
    param[i] = p - lr * (mhat / (sqrtf(vhat) + eps) + wd * p);
    m[i] = mi;
    v[i] = vi;
}

void solve(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    adamw_fused<<<(N + 255) / 256, 256>>>(grad, param, m, v, N, step, lr, beta1, beta2, eps, wd);
}
