#include <cuda_runtime.h>

// Naive: one thread per token copies its whole row, one float at a time. In every step the 32 threads of a warp read
// 32 different rows (D floats apart), so each warp-wide load touches 32 separate cache lines.
__global__ void lookup_thread_per_token(const int* ids, const float* table, float* out, int T, int D) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int id = ids[t];
    for (int d = 0; d < D; ++d)
        out[(size_t)t * D + d] = id < 0 ? 0.0f : table[(size_t)id * D + d];
}

void solve(const int* ids, const float* table, float* out, int T, int V, int D) {
    lookup_thread_per_token<<<(T + 127) / 128, 128>>>(ids, table, out, T, D);
}
