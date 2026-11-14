#include <cuda_runtime.h>
#include <math.h>

// Naive: one thread per row. Each thread walks its own row three times (max, sum of exponentials, pick the
// label), then one atomicAdd per row accumulates loss / N. Neighbouring threads read addresses C floats apart,
// so a warp's loads are uncoalesced, and with N = 2048 rows only 2048 threads exist.
__global__ void ce_thread_per_row(const float* logits, const int* labels, float* out, int N, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* x = logits + (size_t)row * C;
    float m = x[0];
    for (int j = 1; j < C; ++j) m = fmaxf(m, x[j]);
    float s = 0.0f;
    for (int j = 0; j < C; ++j) s += expf(x[j] - m);
    float loss = m + logf(s) - x[labels[row]];
    atomicAdd(out, loss / (float)N);
}

void solve(const float* logits, const int* labels, float* out, int N, int C) {
    cudaMemset(out, 0, sizeof(float));
    ce_thread_per_row<<<(N + 127) / 128, 128>>>(logits, labels, out, N, C);
}
