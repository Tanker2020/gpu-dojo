#include <cuda_runtime.h>

// Blocked Floyd-Warshall on 64 x 64 tiles. Round r (r = 0 .. nb-1) makes tile-row r / tile-column r the "pivot" and runs three kernels:
//   phase 1: the diagonal tile (r, r) is closed on its own (all 64 pivots k inside the tile) in shared memory;
//   phase 2: the other tiles of tile-row r and tile-column r, each using the finished diagonal tile;
//   phase 3: every other tile (i, j) is updated with min(old, D[i][k] + D[k][j]) for the 64 pivots k of tile r, reading only the
//            finished tiles (i, r) and (r, j). Each of the 256 threads (16 x 16) keeps a 4 x 4 patch of its tile in registers.
// "No path" is INF = 1e9. The relaxation is branch free: INF + INF = 2e9 still fits in an int, min() keeps every entry <= INF, and
// INF + (a negative weight) is a "false path" that stays >= INF / 2, so at the end every entry >= INF / 2 is reset to INF.
// A write happens only when the value gets strictly smaller, so row k and column k of a tile (which the pivot k cannot improve, since
// D[k][k] = 0) are never written during step k: no race between readers and writers of the same shared-memory word.
#define TILE 64
#define INF 1000000000

__device__ __forceinline__ int relax(int cur, int a, int b) { return min(cur, a + b); }

__global__ void __launch_bounds__(256) phase1(int* D, int V, int r) {
    __shared__ int s[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x, base = r * TILE;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int gi = base + ty + 16 * a, gj = base + tx + 16 * b;
        s[ty + 16 * a][tx + 16 * b] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
    }
    __syncthreads();
    for (int k = 0; k < TILE; ++k) {
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
            int i = ty + 16 * a, j = tx + 16 * b;
            int v = s[i][k] + s[k][j];
            if (v < s[i][j]) s[i][j] = v;
        }
        __syncthreads();
    }
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int gi = base + ty + 16 * a, gj = base + tx + 16 * b;
        if (gi < V && gj < V) D[(size_t)gi * V + gj] = s[ty + 16 * a][tx + 16 * b];
    }
}

// grid (nb, 2): blockIdx.y == 0 updates tile (r, c) of the pivot row, blockIdx.y == 1 updates tile (c, r) of the pivot column (c != r)
__global__ void __launch_bounds__(256) phase2(int* D, int V, int r) {
    __shared__ int diag[TILE][TILE];
    __shared__ int own[TILE][TILE];
    int c = blockIdx.x;
    if (c == r) return;
    bool rowpanel = blockIdx.y == 0;
    int ty = threadIdx.y, tx = threadIdx.x;
    int oi = rowpanel ? r * TILE : c * TILE, oj = rowpanel ? c * TILE : r * TILE;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int i = ty + 16 * a, j = tx + 16 * b;
        int gi = r * TILE + i, gj = r * TILE + j;
        diag[i][j] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
        gi = oi + i; gj = oj + j;
        own[i][j] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
    }
    __syncthreads();
    for (int k = 0; k < TILE; ++k) {
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
            int i = ty + 16 * a, j = tx + 16 * b;
            int v = rowpanel ? diag[i][k] + own[k][j] : own[i][k] + diag[k][j];
            if (v < own[i][j]) own[i][j] = v;
        }
        __syncthreads();
    }
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int gi = oi + ty + 16 * a, gj = oj + tx + 16 * b;
        if (gi < V && gj < V) D[(size_t)gi * V + gj] = own[ty + 16 * a][tx + 16 * b];
    }
}

__global__ void __launch_bounds__(256) phase3(int* D, int V, int r) {
    __shared__ int As[TILE][TILE + 1];    // tile (i, r):  As[i][k]
    __shared__ int Bs[TILE][TILE];        // tile (r, j):  Bs[k][j]
    int bi = blockIdx.y, bj = blockIdx.x;
    if (bi == r || bj == r) return;
    int ty = threadIdx.y, tx = threadIdx.x;
    int acc[4][4];
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int i = ty + 16 * a, j = tx + 16 * b;
        int gi = bi * TILE + i, gj = bj * TILE + j;
        acc[a][b] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
        int ka = r * TILE + j;                                    // A tile: row gi, column (pivot tile) j
        As[i][j] = (gi < V && ka < V) ? D[(size_t)gi * V + ka] : INF;
        int kb = r * TILE + i;                                    // B tile: row (pivot tile) i, column gj
        Bs[i][j] = (kb < V && gj < V) ? D[(size_t)kb * V + gj] : INF;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < TILE; ++k) {
        int av[4], bv[4];
        for (int a = 0; a < 4; ++a) av[a] = As[ty + 16 * a][k];
        for (int b = 0; b < 4; ++b) bv[b] = Bs[k][tx + 16 * b];
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) acc[a][b] = relax(acc[a][b], av[a], bv[b]);
    }
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int gi = bi * TILE + ty + 16 * a, gj = bj * TILE + tx + 16 * b;
        if (gi < V && gj < V) D[(size_t)gi * V + gj] = acc[a][b];
    }
}

__global__ void finish(int* D, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && D[i] >= INF / 2) D[i] = INF;
}

void solve(const int* W, int* D, int V) {
    size_t n = (size_t)V * V;
    cudaMemcpy(D, W, n * sizeof(int), cudaMemcpyDeviceToDevice);
    int nb = (V + TILE - 1) / TILE;
    dim3 blk(16, 16);
    for (int r = 0; r < nb; ++r) {
        phase1<<<1, blk>>>(D, V, r);
        if (nb > 1) {
            phase2<<<dim3(nb, 2), blk>>>(D, V, r);
            phase3<<<dim3(nb, nb), blk>>>(D, V, r);
        }
    }
    finish<<<(unsigned)((n + 255) / 256), 256>>>(D, n);
}
