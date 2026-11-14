#include <cuda_runtime.h>

// Merge path. The OUTPUT is cut into tiles of 2048 elements.
//   Kernel 1 (partition): one thread per tile boundary d = tile * 2048 binary-searches the diagonal i + j = d of the
//            merge matrix: the number of A elements among the first d outputs (ties go to A).
//   Kernel 2 (merge): one block per tile. It knows its slices A[a0, a1) and B[b0, b1) (together exactly 2048 elements),
//            loads them with coalesced reads into shared memory, every thread binary-searches ITS diagonal
//            (8 outputs per thread) inside the slices, merges 8 elements serially, writes them to a shared staging
//            array, and the block stores the tile with coalesced writes.
// Every tile has the same amount of work, whatever the data look like.
#define THREADS 256
#define ITEMS 8
#define TILE (THREADS * ITEMS)

__device__ __forceinline__ int corank(int d, const float* a, int na, const float* b, int nb) {
    // number of elements of a among the first d outputs of merge(a, b); ties take a first
    int lo = max(0, d - nb), hi = min(d, na);
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (a[mid] <= b[d - mid - 1]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__global__ void partition_kernel(const float* __restrict__ A, const float* __restrict__ B, int* __restrict__ part, int n, int m, int tiles) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > tiles) return;
    long long d = min((long long)t * TILE, (long long)n + m);
    part[t] = corank((int)d, A, n, B, m);
}

__global__ void __launch_bounds__(THREADS) merge_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out,
                                                       const int* __restrict__ part, int n, int m) {
    __shared__ float sAB[TILE + 2];      // A slice followed by B slice
    __shared__ float stage[TILE];
    int tile = blockIdx.x;
    int d0 = min((long long)tile * TILE, (long long)n + m), d1 = min((long long)(tile + 1) * TILE, (long long)n + m);
    int a0 = part[tile], a1 = part[tile + 1];
    int b0 = d0 - a0, b1 = d1 - a1;
    int na = a1 - a0, nb = b1 - b0, total = d1 - d0;
    for (int e = threadIdx.x; e < na; e += THREADS) sAB[e] = A[a0 + e];
    for (int e = threadIdx.x; e < nb; e += THREADS) sAB[na + e] = B[b0 + e];
    __syncthreads();
    const float* sa = sAB;
    const float* sb = sAB + na;
    int d = threadIdx.x * ITEMS;
    if (d < total) {
        int i = corank(d, sa, na, sb, nb), j = d - i;
        for (int k = 0; k < ITEMS && d + k < total; ++k) {
            bool takeA = j >= nb || (i < na && sa[i] <= sb[j]);
            stage[d + k] = takeA ? sa[i++] : sb[j++];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < total; e += THREADS) out[d0 + e] = stage[e];
}

void solve(const float* A, const float* B, float* out, int n, int m) {
    int total = n + m;
    int tiles = (total + TILE - 1) / TILE;
    static int* part = nullptr;
    static int cap = 0;
    if (tiles + 1 > cap) {
        if (part) cudaFree(part);
        cudaMalloc(&part, (tiles + 1) * sizeof(int));
        cap = tiles + 1;
    }
    partition_kernel<<<(tiles + 1 + 127) / 128, 128>>>(A, B, part, n, m, tiles);
    merge_kernel<<<tiles, THREADS>>>(A, B, out, part, n, m);
}
