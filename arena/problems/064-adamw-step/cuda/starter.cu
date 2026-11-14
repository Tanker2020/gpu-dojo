#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// grad: N floats (read only). param, m, v: N floats each, updated IN PLACE (AdamW with decoupled weight decay):
//   m = beta1 * m + (1 - beta1) * grad;   v = beta2 * v + (1 - beta2) * grad^2
//   mhat = m / (1 - beta1^step);          vhat = v / (1 - beta2^step)
//   param = param - lr * (mhat / (sqrt(vhat) + eps) + wd * param)      (param on the right is the OLD value)
void solve(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    // TODO: launch your kernel(s)
}
