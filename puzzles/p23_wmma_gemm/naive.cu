// Puzzle 23 — naive baseline (used by `pz.py verify`): scalar half->float FMAs on the CUDA cores, same launch.

__global__ void wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K) {
    // The block's 128 threads cover its 32x32 tile of C, 8 outputs per thread.
    for (int idx = threadIdx.x; idx < 32 * 32; idx += 128) {
        int row = blockIdx.y * 32 + idx / 32;
        int col = blockIdx.x * 32 + idx % 32;
        if (row >= M || col >= N) continue;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += __half2float(A[(size_t)row * K + k]) * __half2float(B[(size_t)k * N + col]);
        C[(size_t)row * N + col] = acc;
    }
}
