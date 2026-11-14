#include <cuda_runtime.h>

// The same three-phase blocked Floyd-Warshall with the simplest mapping: 32 x 32 tiles, one thread (of a 32 x 32 block) per element.
// Phase 3 reads two shared-memory words per add+min, so the shared-memory pipe is the limit.
#define TILE 32
#define INF 1000000000

__global__ void phase1(int* D, int V, int r) {
    __shared__ int s[TILE][TILE];
    int i = threadIdx.y, j = threadIdx.x, gi = r * TILE + i, gj = r * TILE + j;
    s[i][j] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
    __syncthreads();
    for (int k = 0; k < TILE; ++k) {
        int v = s[i][k] + s[k][j];
        if (v < s[i][j]) s[i][j] = v;
        __syncthreads();
    }
    if (gi < V && gj < V) D[(size_t)gi * V + gj] = s[i][j];
}

__global__ void phase2(int* D, int V, int r) {
    __shared__ int diag[TILE][TILE];
    __shared__ int own[TILE][TILE];
    int c = blockIdx.x;
    if (c == r) return;
    bool rowpanel = blockIdx.y == 0;
    int i = threadIdx.y, j = threadIdx.x;
    int gi = r * TILE + i, gj = r * TILE + j;
    diag[i][j] = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
    int oi = rowpanel ? r * TILE + i : c * TILE + i, oj = rowpanel ? c * TILE + j : r * TILE + j;
    own[i][j] = (oi < V && oj < V) ? D[(size_t)oi * V + oj] : INF;
    __syncthreads();
    for (int k = 0; k < TILE; ++k) {
        int v = rowpanel ? diag[i][k] + own[k][j] : own[i][k] + diag[k][j];
        if (v < own[i][j]) own[i][j] = v;
        __syncthreads();
    }
    if (oi < V && oj < V) D[(size_t)oi * V + oj] = own[i][j];
}

__global__ void phase3(int* D, int V, int r) {
    __shared__ int As[TILE][TILE];
    __shared__ int Bs[TILE][TILE];
    int bi = blockIdx.y, bj = blockIdx.x;
    if (bi == r || bj == r) return;
    int i = threadIdx.y, j = threadIdx.x, gi = bi * TILE + i, gj = bj * TILE + j;
    int acc = (gi < V && gj < V) ? D[(size_t)gi * V + gj] : INF;
    int ka = r * TILE + j, kb = r * TILE + i;
    As[i][j] = (gi < V && ka < V) ? D[(size_t)gi * V + ka] : INF;
    Bs[i][j] = (kb < V && gj < V) ? D[(size_t)kb * V + gj] : INF;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc = min(acc, As[i][k] + Bs[k][j]);
    if (gi < V && gj < V) D[(size_t)gi * V + gj] = acc;
}

__global__ void finish(int* D, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && D[i] >= INF / 2) D[i] = INF;
}

void solve(const int* W, int* D, int V) {
    size_t n = (size_t)V * V;
    cudaMemcpy(D, W, n * sizeof(int), cudaMemcpyDeviceToDevice);
    int nb = (V + TILE - 1) / TILE;
    dim3 blk(TILE, TILE);
    for (int r = 0; r < nb; ++r) {
        phase1<<<1, blk>>>(D, V, r);
        if (nb > 1) {
            phase2<<<dim3(nb, 2), blk>>>(D, V, r);
            phase3<<<dim3(nb, nb), blk>>>(D, V, r);
        }
    }
    finish<<<(unsigned)((n + 255) / 256), 256>>>(D, n);
}
