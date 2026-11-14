#include <cuda_runtime.h>

// One fused pass: each element is read once from grad, param, m and v and written once to param, m and v (7 floats =
// 28 bytes, the minimum). One thread per element, so all accesses are coalesced. The bias corrections
// 1/(1 - beta^step) are the same for every element: computed ONCE on the host in double and passed as scalars, instead
// of two powf calls per element.
__global__ void adamw_fused(const float* __restrict__ grad, float* __restrict__ param, float* __restrict__ m, float* __restrict__ v,
                            int N, float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = grad[i];
    float mi = b1 * m[i] + (1.0f - b1) * g;              // new first moment
    float vi = b2 * v[i] + (1.0f - b2) * g * g;          // new second moment
    float mhat = mi * ibc1, vhat = vi * ibc2;
    float p = param[i];                                   // decay uses the parameter from before the update
    param[i] = p - lr * (mhat / (sqrtf(vhat) + eps) + wd * p);
    m[i] = mi;
    v[i] = vi;
}

void solve(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    float ibc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step)));
    float ibc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step)));
    adamw_fused<<<(N + 255) / 256, 256>>>(grad, param, m, v, N, lr, beta1, beta2, eps, wd, ibc1, ibc2);
}
