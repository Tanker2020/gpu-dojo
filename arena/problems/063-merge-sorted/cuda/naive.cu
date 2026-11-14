#include <cuda_runtime.h>

// Naive: rank-based merge. Every element finds its final position by binary-searching the OTHER array:
// the position of A[i] is i + (number of B elements < A[i]); the position of B[j] is j + (number of A elements <= B[j]).
// (Strict on one side and non-strict on the other keeps equal elements from landing on the same slot.)
// Every element costs log2(other size) dependent global loads.
__global__ void merge_by_rank(const float* A, const float* B, float* out, int n, int m) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n + m) return;
    if (k < n) {
        float v = A[k];
        int lo = 0, hi = m;                              // first index in B with B[idx] >= v
        while (lo < hi) { int mid = (lo + hi) >> 1; if (B[mid] < v) lo = mid + 1; else hi = mid; }
        out[k + lo] = v;
    } else {
        int j = k - n;
        float v = B[j];
        int lo = 0, hi = n;                              // first index in A with A[idx] > v
        while (lo < hi) { int mid = (lo + hi) >> 1; if (A[mid] <= v) lo = mid + 1; else hi = mid; }
        out[j + lo] = v;
    }
}

void solve(const float* A, const float* B, float* out, int n, int m) {
    int total = n + m;
    merge_by_rank<<<(total + 255) / 256, 256>>>(A, B, out, n, m);
}
