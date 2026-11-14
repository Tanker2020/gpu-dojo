#include <cuda_runtime.h>

// Naive: three separate elementwise kernels (first moment, second moment, parameter), each re-reading its inputs, and the
// bias corrections are computed per element with powf. Correct, but it moves about 40% more bytes than a fused kernel
// (m: read 2 write 1, v: read 2 write 1, param: read 3 write 1 = 10 floats instead of 7) and does needless math.
__global__ void update_m(const float* grad, float* m, int N, float beta1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) m[i] = beta1 * m[i] + (1.0f - beta1) * grad[i];
}
__global__ void update_v(const float* grad, float* v, int N, float beta2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) v[i] = beta2 * v[i] + (1.0f - beta2) * grad[i] * grad[i];
}
__global__ void update_param(float* param, const float* m, const float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float mhat = m[i] / (1.0f - powf(beta1, (float)step));
    float vhat = v[i] / (1.0f - powf(beta2, (float)step));
    float p = param[i];
    param[i] = p - lr * (mhat / (sqrtf(vhat) + eps) + wd * p);
}

void solve(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    int b = (N + 255) / 256;
    update_m<<<b, 256>>>(grad, m, N, beta1);
    update_v<<<b, 256>>>(grad, v, N, beta2);
    update_param<<<b, 256>>>(param, m, v, N, step, lr, beta1, beta2, eps, wd);
}
