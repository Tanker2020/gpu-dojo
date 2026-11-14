#include <cuda_runtime.h>

// Per image the job is a transpose of a C x HW matrix (HW = H * W) into HW x C. Two cases:
//  * C >= 16: classic padded 32 x 32 shared-memory tile. Reads of `in` are coalesced along p, writes of `out` are
//    coalesced along c; the tile is the corner turn.
//  * C < 16 (RGB, RGBA, ...): a tile would be mostly empty. A thread per OUTPUT element is coalesced for the writes
//    and its C input streams are each read sequentially, so the caches absorb them.
__global__ void tile_transpose(const float* __restrict__ in, float* __restrict__ out, int C, int HW) {
    __shared__ float t[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int p0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
    const float* src = in + (size_t)blockIdx.z * C * HW;
    float* dst = out + (size_t)blockIdx.z * C * HW;
    for (int j = ty; j < 32; j += 8) {
        int c = c0 + j, p = p0 + tx;
        if (c < C && p < HW) t[j][tx] = src[(size_t)c * HW + p];
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int p = p0 + j, c = c0 + tx;
        if (p < HW && c < C) dst[(size_t)p * C + c] = t[tx][j];
    }
}

__global__ void flat_output(const float* __restrict__ in, float* __restrict__ out, long long total, int C, int HW) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)(i % C);
        long long r = i / C;
        int p = (int)(r % HW);
        long long n = r / HW;
        out[i] = in[(n * C + c) * HW + p];
    }
}

void solve(const float* in, float* out, int N, int C, int H, int W) {
    int HW = H * W;
    if (C >= 16) {
        dim3 grid((HW + 31) / 32, (C + 31) / 32, N), block(32, 8);
        tile_transpose<<<grid, block>>>(in, out, C, HW);
    } else {
        long long total = (long long)N * C * HW;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 66 * 16) blocks = 66 * 16;
        flat_output<<<blocks, 256>>>(in, out, total, C, HW);
    }
}
