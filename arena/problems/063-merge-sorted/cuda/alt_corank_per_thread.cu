#include <cuda_runtime.h>

// Merge path without shared memory: every thread owns 8 consecutive OUTPUT elements, finds its starting point with ONE
// binary search on the diagonal (in global memory) and then merges its 8 elements serially, reading both inputs
// directly from global memory. Balanced work, but the reads of neighbouring threads are 8 elements apart and the
// stores are strided: no coalescing.
#define ITEMS 8

__global__ void merge_direct(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n, int m) {
    long long d = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * ITEMS;
    int total = n + m;
    if (d >= total) return;
    int lo = max(0, (int)d - m), hi = min((int)d, n);
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (A[mid] <= B[(int)d - mid - 1]) lo = mid + 1; else hi = mid;
    }
    int i = lo, j = (int)d - lo;
    for (int k = 0; k < ITEMS && d + k < total; ++k) {
        bool takeA = j >= m || (i < n && A[i] <= B[j]);
        out[d + k] = takeA ? A[i++] : B[j++];
    }
}

void solve(const float* A, const float* B, float* out, int n, int m) {
    int threads = (n + m + ITEMS - 1) / ITEMS;
    merge_direct<<<(threads + 255) / 256, 256>>>(A, B, out, n, m);
}
