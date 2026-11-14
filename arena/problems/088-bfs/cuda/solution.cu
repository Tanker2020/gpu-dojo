#include <cuda_runtime.h>

// Level-synchronous BFS with a frontier queue and a HYBRID launch strategy.
//   * A vertex joins the next frontier exactly once: whoever wins atomicCAS(&dist[u], -1, level + 1) enqueues it.
//   * BIG frontiers (more than SMALL_T vertices): one kernel launch per level, one warp per frontier vertex; vertices with more than
//     HEAVY_DEG edges are put on a separate list that a second kernel scans with ALL blocks together (so a hub does not stall a warp).
//   * SMALL frontiers (road-like graphs, paths, the first and last levels of anything): launching a kernel per level would be all
//     launch latency and a host round trip, so a single persistent block of 1024 threads runs level after level, synchronizing with
//     __syncthreads(), until the frontier is empty or grows past SMALL_T. The host only gets involved when the regime changes.
#define SMALL_T 1024
#define HEAVY_DEG 512
#define BLOCK 1024

__device__ __forceinline__ void visit(int u, int nl, int* dist, int* next, int* cnt) {
    if (dist[u] == -1 && atomicCAS(&dist[u], -1, nl) == -1) next[atomicAdd(cnt, 1)] = u;
}

// state[0] = level of the frontier left in `cur`, state[1] = its size, state[2] = 1 if it is in B (else in A)
__global__ void __launch_bounds__(BLOCK)
bfs_small(const int* __restrict__ rp, const int* __restrict__ ci, int* dist, int* A, int* B, int level, int size, int in_b, int* state) {
    __shared__ int s_cnt, s_size;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_size = size;
    __syncthreads();
    while (true) {
        int n = s_size;
        if (n == 0 || n > SMALL_T) break;
        int* cur = in_b ? B : A;
        int* nxt = in_b ? A : B;
        if (t == 0) s_cnt = 0;
        __syncthreads();
        if (n < 32) {                                   // tiny frontier: the whole block scans one vertex at a time
            for (int i = 0; i < n; ++i) {
                int v = cur[i];
                for (int e = rp[v] + t; e < rp[v + 1]; e += BLOCK) visit(ci[e], level + 1, dist, nxt, &s_cnt);
            }
        } else {
            for (int i = warp; i < n; i += BLOCK / 32) {
                int v = cur[i];
                for (int e = rp[v] + lane; e < rp[v + 1]; e += 32) visit(ci[e], level + 1, dist, nxt, &s_cnt);
            }
        }
        __syncthreads();
        if (t == 0) s_size = s_cnt;
        in_b ^= 1;
        ++level;
        __syncthreads();
    }
    if (t == 0) { state[0] = level; state[1] = s_size; state[2] = in_b; }
}

// one level with a big frontier; counters: [0] = next size, [1] = heavy list size
__global__ void bfs_level(const int* __restrict__ rp, const int* __restrict__ ci, int* dist, const int* cur, int n,
                          int* nxt, int* heavy, int* counters, int nl) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int i = w; i < n; i += nwarps) {
        int v = cur[i];
        int b = rp[v], e1 = rp[v + 1];
        if (e1 - b > HEAVY_DEG) { if (lane == 0) heavy[atomicAdd(&counters[1], 1)] = v; continue; }
        for (int e = b + lane; e < e1; e += 32) visit(ci[e], nl, dist, nxt, &counters[0]);
    }
}
__global__ void bfs_heavy(const int* __restrict__ rp, const int* __restrict__ ci, int* dist, const int* heavy,
                          int* nxt, int* counters, int nl) {
    int nh = counters[1];
    if (nh >= (int)gridDim.x) {                                  // many hubs: one block per hub
        for (int h = blockIdx.x; h < nh; h += gridDim.x) {
            int v = heavy[h];
            for (int e = rp[v] + threadIdx.x; e < rp[v + 1]; e += blockDim.x) visit(ci[e], nl, dist, nxt, &counters[0]);
        }
    } else {                                                     // few hubs: ALL blocks work on one hub at a time
        for (int h = 0; h < nh; ++h) {
            int v = heavy[h];
            for (int e = rp[v] + blockIdx.x * blockDim.x + threadIdx.x; e < rp[v + 1]; e += gridDim.x * blockDim.x)
                visit(ci[e], nl, dist, nxt, &counters[0]);
        }
    }
}
__global__ void init_source(int* dist, int* A, int source) { dist[source] = 0; A[0] = source; }

void solve(const int* row_ptr, const int* col_idx, int* dist, int V, int E, int source) {
    static int* scratch = nullptr;
    static size_t cap = 0;
    size_t need = (size_t)V * 3 + 16;                    // A, B, heavy list, then state[3] + counters[2]
    if (need > cap) { if (scratch) cudaFree(scratch); cudaMalloc(&scratch, need * sizeof(int)); cap = need; }
    int *A = scratch, *B = scratch + V, *heavy = scratch + 2 * (size_t)V;
    int* state = scratch + 3 * (size_t)V;                // 3 ints
    int* counters = state + 4;                           // 2 ints
    cudaMemset(dist, 0xFF, (size_t)V * sizeof(int));     // every byte 0xFF = -1
    init_source<<<1, 1>>>(dist, A, source);
    int level = 0, size = 1, in_b = 0;
    int h[8];
    while (size > 0) {
        if (size <= SMALL_T) {
            bfs_small<<<1, BLOCK>>>(row_ptr, col_idx, dist, A, B, level, size, in_b, state);
            cudaMemcpy(h, state, 3 * sizeof(int), cudaMemcpyDeviceToHost);
            level = h[0]; size = h[1]; in_b = h[2];
        } else {
            int* cur = in_b ? B : A;
            int* nxt = in_b ? A : B;
            cudaMemsetAsync(counters, 0, 2 * sizeof(int));
            int blocks = (size * 32 + 255) / 256; if (blocks > 66 * 8) blocks = 66 * 8;
            bfs_level<<<blocks, 256>>>(row_ptr, col_idx, dist, cur, size, nxt, heavy, counters, level + 1);
            bfs_heavy<<<66 * 4, 256>>>(row_ptr, col_idx, dist, heavy, nxt, counters, level + 1);
            cudaMemcpy(h, counters, 2 * sizeof(int), cudaMemcpyDeviceToHost);
            size = h[0]; ++level; in_b ^= 1;
        }
    }
}
