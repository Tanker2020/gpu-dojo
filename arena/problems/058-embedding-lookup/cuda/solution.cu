#include <cuda_runtime.h>

// One WARP per token: the lane reads the id once (broadcast), then the 32 lanes copy neighbouring floats of the row,
// so every load and store is coalesced. When D is a multiple of 4 the row is copied as float4 (rows are 16-byte
// aligned because D % 4 == 0 and the base pointers are), otherwise scalar floats. A padding id writes zeros
// without touching the table. Warps grid-stride over the tokens.
__global__ void lookup_warp(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ out,
                            int T, int D) {
    int lane = threadIdx.x & 31;
    long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    long long nwarps = ((long long)gridDim.x * blockDim.x) >> 5;
    for (long long t = warp; t < T; t += nwarps) {
        int id = ids[t];
        float* dst = out + t * D;
        if ((D & 3) == 0) {
            float4* d4 = reinterpret_cast<float4*>(dst);
            int n4 = D >> 2;
            if (id < 0) {
                for (int k = lane; k < n4; k += 32) d4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                const float4* s4 = reinterpret_cast<const float4*>(table + (size_t)id * D);
                for (int k = lane; k < n4; k += 32) d4[k] = s4[k];
            }
        } else {
            if (id < 0) {
                for (int k = lane; k < D; k += 32) dst[k] = 0.0f;
            } else {
                const float* src = table + (size_t)id * D;
                for (int k = lane; k < D; k += 32) dst[k] = src[k];
            }
        }
    }
}

void solve(const int* ids, const float* table, float* out, int T, int V, int D) {
    int threads = 256;                                  // 8 warps = 8 tokens per block
    long long blocks = ((long long)T + 7) / 8;
    if (blocks > 65535LL * 8) blocks = 65535LL * 8;
    lookup_warp<<<(unsigned)blocks, threads>>>(ids, table, out, T, D);
}
