#include <cuda_runtime.h>

// Same tiled kernel as the solution, but WITHOUT splitting the point list: exactly one chunk, so the grid is just the
// query tiles (with 64 queries that is a single block of 128 threads on a 66-multiprocessor GPU).
// Brute-force nearest neighbour with the point list split into chunks.
//   Kernel 1: grid = (query tiles of 128) x (point chunks). Each thread owns one query (its coordinates, padded
//             with zeros to DP in {1,2,4,8,16,32}, live in registers), the block stages tiles of points in shared
//             memory (all threads read the same point: a broadcast), keeps the best (distance, index) and
//             writes it as a partial result for its chunk.
//   Kernel 2: one thread per query merges the chunks IN ORDER, replacing only on a strictly smaller distance, so
//             the lowest index wins ties (chunks are index-ordered and each chunk's scan is ascending).
// The number of chunks is chosen so that the grid has enough blocks even for a handful of queries.
#define QT 128
#define TILE_FLOATS 4096

template <int DP>
__global__ void nn_partial(const float* __restrict__ points, const float* __restrict__ queries,
                           float* __restrict__ pdist, int* __restrict__ pidx, int P, int Q, int D, int chunk) {
    __shared__ float tile[TILE_FLOATS];
    constexpr int TP = TILE_FLOATS / DP;                      // points per tile
    int q = blockIdx.x * QT + threadIdx.x;
    int c = blockIdx.y;
    int p0 = c * chunk, p1 = min(P, p0 + chunk);
    float qv[DP];
#pragma unroll
    for (int k = 0; k < DP; ++k) qv[k] = (q < Q && k < D) ? queries[(size_t)q * D + k] : 0.0f;
    float best = 3.4e38f;
    int bi = p0;
    for (int base = p0; base < p1; base += TP) {
        int cnt = min(TP, p1 - base);
        __syncthreads();
        for (int e = threadIdx.x; e < cnt * DP; e += QT) {
            int pp = e / DP, k = e - pp * DP;
            tile[e] = k < D ? points[(size_t)(base + pp) * D + k] : 0.0f;
        }
        __syncthreads();
        for (int pp = 0; pp < cnt; ++pp) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < DP; ++k) { float d = tile[pp * DP + k] - qv[k]; s = fmaf(d, d, s); }
            if (s < best) { best = s; bi = base + pp; }
        }
    }
    if (q < Q) { pdist[(size_t)c * Q + q] = best; pidx[(size_t)c * Q + q] = bi; }
}

__global__ void nn_merge(const float* __restrict__ pdist, const int* __restrict__ pidx, int* __restrict__ nearest, int Q, int chunks) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;
    float best = pdist[q];
    int bi = pidx[q];
    for (int c = 1; c < chunks; ++c) {
        float d = pdist[(size_t)c * Q + q];
        if (d < best) { best = d; bi = pidx[(size_t)c * Q + q]; }   // strictly smaller: an earlier chunk keeps ties
    }
    nearest[q] = bi;
}

template <int DP>
static void launch(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    int qtiles = (Q + QT - 1) / QT;
    int tp = TILE_FLOATS / DP;
    int chunks = (66 * 8 + qtiles - 1) / qtiles;                     // aim for ~8 blocks per multiprocessor
    chunks = 1;                                                      // no split
    int chunk = (P + chunks - 1) / chunks;
    chunks = (P + chunk - 1) / chunk;
    static float* pdist = nullptr; static int* pidx = nullptr; static size_t cap = 0;
    size_t need = (size_t)chunks * Q;
    if (need > cap) {
        if (pdist) { cudaFree(pdist); cudaFree(pidx); }
        cudaMalloc(&pdist, need * sizeof(float)); cudaMalloc(&pidx, need * sizeof(int));
        cap = need;
    }
    nn_partial<DP><<<dim3(qtiles, chunks), QT>>>(points, queries, pdist, pidx, P, Q, D, chunk);
    nn_merge<<<(Q + 127) / 128, 128>>>(pdist, pidx, nearest, Q, chunks);
}

void solve(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    if (D <= 1) launch<1>(points, queries, nearest, P, Q, D);
    else if (D <= 2) launch<2>(points, queries, nearest, P, Q, D);
    else if (D <= 4) launch<4>(points, queries, nearest, P, Q, D);
    else if (D <= 8) launch<8>(points, queries, nearest, P, Q, D);
    else if (D <= 16) launch<16>(points, queries, nearest, P, Q, D);
    else launch<32>(points, queries, nearest, P, Q, D);
}
