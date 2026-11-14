#include <cuda_runtime.h>

// One thread per output ELEMENT: thread e copies out[e] (coalesced), re-reading the token id for every element
// (the 32 lanes of a warp usually share the same id, so it is a broadcast load). No vector loads.
__global__ void lookup_element(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ out,
                               size_t total, int D) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    size_t t = e / D;
    int d = (int)(e - t * D);
    int id = ids[t];
    out[e] = id < 0 ? 0.0f : table[(size_t)id * D + d];
}

void solve(const int* ids, const float* table, float* out, int T, int V, int D) {
    size_t total = (size_t)T * D;
    lookup_element<<<(unsigned)((total + 255) / 256), 256>>>(ids, table, out, total, D);
}
