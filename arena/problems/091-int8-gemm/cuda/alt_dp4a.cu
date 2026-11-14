#include <cuda_runtime.h>
#include <cstdint>

// Shared-memory tiled GEMM on the ordinary cores with __dp4a: one instruction multiplies four packed int8 pairs and adds the sum to an int.
// Block 16 x 16 threads, tile 64 x 64, each thread a 4 x 4 patch, k step 32. A is already contiguous along k, so four consecutive k-values of a row
// are one 32-bit word; B is K x N, so four consecutive k of one column must be gathered and packed while the tile is staged (Bs[n][k/4], stride 9 against
// bank conflicts). Out-of-range elements are zero. __dp4a(int, int, int) is the SIGNED version (the unsigned overload would read -1 as 255).
#define TM 64
#define TN 64
#define TK 32

__global__ void __launch_bounds__(256) gemm_dp4a(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int* __restrict__ C, int M, int N, int K) {
    __shared__ int As[TM][TK / 4 + 1];
    __shared__ int Bs[TN][TK / 4 + 1];
    int tid = threadIdx.y * 16 + threadIdx.x, tx = threadIdx.x, ty = threadIdx.y;
    int row0 = blockIdx.y * TM, col0 = blockIdx.x * TN;
    int acc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = 0;
    bool vecA = (K & 3) == 0;

    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int r = 0; r < 2; ++r) {                       // 64 rows x 8 words = 512 words
            int c = tid + r * 256, m = c >> 3, kq = c & 7;
            int gm = row0 + m, gk = k0 + kq * 4;
            int w = 0;
            if (gm < M) {
                if (vecA && gk < K) w = *reinterpret_cast<const int*>(&A[(size_t)gm * K + gk]);
                else for (int e = 3; e >= 0; --e) w = (w << 8) | (gk + e < K ? (unsigned char)A[(size_t)gm * K + gk + e] : 0);
            }
            As[m][kq] = w;
        }
        for (int r = 0; r < 2; ++r) {                       // 64 columns x 8 words
            int c = tid + r * 256, n = c & 63, kq = c >> 6;
            int gn = col0 + n, gk = k0 + kq * 4;
            int w = 0;
            if (gn < N)
                for (int e = 3; e >= 0; --e) w = (w << 8) | (gk + e < K ? (unsigned char)B[(size_t)(gk + e) * N + gn] : 0);
            Bs[n][kq] = w;
        }
        __syncthreads();
#pragma unroll
        for (int kq = 0; kq < TK / 4; ++kq) {
            int a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = As[ty + 16 * i][kq];
            for (int j = 0; j < 4; ++j) b[j] = Bs[tx + 16 * j][kq];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        int gm = row0 + ty + 16 * i, gn = col0 + tx + 16 * j;
        if (gm < M && gn < N) C[(size_t)gm * N + gn] = acc[i][j];
    }
}

void solve(const int8_t* A, const int8_t* B, int* C, int M, int N, int K) {
    dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
    gemm_dp4a<<<grid, dim3(16, 16)>>>(A, B, C, M, N, K);
}
