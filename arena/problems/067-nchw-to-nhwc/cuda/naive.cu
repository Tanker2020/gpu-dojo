#include <cuda_runtime.h>

// Naive: one thread per INPUT element (consecutive threads read consecutive addresses: coalesced loads), which then
// scatters its value to out[(n * HW + p) * C + c]. Neighbouring threads (consecutive p) write C floats apart: with
// C = 64 every 4-byte store of a warp lands in a different 32-byte sector.
__global__ void nchw_to_nhwc(const float* in, float* out, long long total, int C, int HW) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int p = (int)(i % HW);
    long long r = i / HW;
    int c = (int)(r % C);
    long long n = r / C;
    out[(n * HW + p) * C + c] = in[i];
}

void solve(const float* in, float* out, int N, int C, int H, int W) {
    long long total = (long long)N * C * H * W;
    nchw_to_nhwc<<<(int)((total + 255) / 256), 256>>>(in, out, total, C, H * W);
}
