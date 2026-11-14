#include <cuda_runtime.h>
#include <math.h>

// Naive: one thread per row. Each thread walks its own two rows sequentially. Neighbouring threads read
// addresses C floats apart (uncoalesced), and with 2,048 long rows only 2,048 threads exist.
__global__ void kl_thread_per_row(const float* P, const float* Q, float* out, int N, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* p = P + (size_t)row * C;
    const float* q = Q + (size_t)row * C;
    float s = 0.0f;
    for (int j = 0; j < C; ++j)
        if (p[j] > 0.0f) s += p[j] * logf(p[j] / q[j]);
    out[row] = s;
}

void solve(const float* P, const float* Q, float* out, int N, int C) {
    kl_thread_per_row<<<(N + 127) / 128, 128>>>(P, Q, out, N, C);
}
