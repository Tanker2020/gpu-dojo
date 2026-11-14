#include <cuda_runtime.h>

// One thread per OUTPUT element: the stores are coalesced and the loads read C separate streams.
__global__ void nchw_to_nhwc(const float* in, float* out, long long total, int C, int HW) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)(i % C);
    long long r = i / C;
    int p = (int)(r % HW);
    long long n = r / HW;
    out[i] = in[(n * C + c) * HW + p];
}

void solve(const float* in, float* out, int N, int C, int H, int W) {
    long long total = (long long)N * C * H * W;
    nchw_to_nhwc<<<(int)((total + 255) / 256), 256>>>(in, out, total, C, H * W);
}
