#include <cuda_runtime.h>

// Fused AND vectorized: each element is read once from grad, param, m and v and written once to param, m and v (28 bytes).
// The bias corrections 1/(1 - beta^step) are computed once on the host in double and passed as scalars. The bulk of the
// array is processed as float4 (all four pointers are 16-byte aligned), the last N % 4 elements by scalar code.
__device__ __forceinline__ void adamw_one(float g, float& p, float& m, float& v, float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2) {
    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * g * g;
    float mhat = m * ibc1, vhat = v * ibc2;
    p = p - lr * (mhat / (sqrtf(vhat) + eps) + wd * p);
}

__global__ void adamw_vec(const float4* __restrict__ grad, float4* __restrict__ param, float4* __restrict__ m, float4* __restrict__ v,
                          int N4, float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N4; i += gridDim.x * blockDim.x) {
        float4 g = grad[i], p = param[i], mm = m[i], vv = v[i];
        adamw_one(g.x, p.x, mm.x, vv.x, lr, b1, b2, eps, wd, ibc1, ibc2);
        adamw_one(g.y, p.y, mm.y, vv.y, lr, b1, b2, eps, wd, ibc1, ibc2);
        adamw_one(g.z, p.z, mm.z, vv.z, lr, b1, b2, eps, wd, ibc1, ibc2);
        adamw_one(g.w, p.w, mm.w, vv.w, lr, b1, b2, eps, wd, ibc1, ibc2);
        param[i] = p; m[i] = mm; v[i] = vv;
    }
}

__global__ void adamw_tail(const float* grad, float* param, float* m, float* v, int start, int N,
                           float lr, float b1, float b2, float eps, float wd, float ibc1, float ibc2) {
    int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) adamw_one(grad[i], param[i], m[i], v[i], lr, b1, b2, eps, wd, ibc1, ibc2);
}

void solve(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    float ibc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step)));
    float ibc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step)));
    int N4 = N / 4;
    if (N4 > 0) {
        int blocks = min((N4 + 255) / 256, 66 * 16);
        adamw_vec<<<blocks, 256>>>(reinterpret_cast<const float4*>(grad), reinterpret_cast<float4*>(param),
                                   reinterpret_cast<float4*>(m), reinterpret_cast<float4*>(v), N4, lr, beta1, beta2, eps, wd, ibc1, ibc2);
    }
    if (N % 4) adamw_tail<<<1, 32>>>(grad, param, m, v, N4 * 4, N, lr, beta1, beta2, eps, wd, ibc1, ibc2);
}
