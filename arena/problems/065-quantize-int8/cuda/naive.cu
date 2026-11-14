#include <cuda_runtime.h>
#include <cstdint>

// Naive: one thread per row. A thread walks its own row serially, so the 32 threads of a warp read addresses N floats
// apart at every step (32 different cache lines per load instruction), and only M threads exist in total.
__global__ void quantize_rows(const float* X, int8_t* Q, float* scale, int M, int N) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    const float* x = X + (size_t)r * N;
    float amax = 0.0f;
    for (int j = 0; j < N; ++j) amax = fmaxf(amax, fabsf(x[j]));
    float s = amax / 127.0f;
    scale[r] = s;
    for (int j = 0; j < N; ++j) {
        int a = s == 0.0f ? 0 : (int)rintf(x[j] / s);
        Q[(size_t)r * N + j] = (int8_t)max(-127, min(127, a));
    }
}

void solve(const float* X, int8_t* Q, float* scale, int M, int N) {
    quantize_rows<<<(M + 127) / 128, 128>>>(X, Q, scale, M, N);
}
