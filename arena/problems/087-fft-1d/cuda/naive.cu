#include <cuda_runtime.h>

// The textbook iterative radix-2 FFT: one kernel to apply the bit-reversal permutation, then log2(N) kernels, one per stage, each
// doing N/2 butterflies in global memory. Every stage reads and writes the whole array again.
__global__ void bit_reverse(const float2* in, float2* out, int N, int lg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[__brev(i) >> (32 - lg)] = in[i];
}
__global__ void stage(float2* a, int N, int h) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;       // butterfly number
    if (b >= N / 2) return;
    int j = b & (h - 1);
    int i0 = ((b / h) * 2 * h) + j;
    float s, c;
    sincospif(-(float)j / (float)h, &s, &c);             // exp(-2*pi*i*j / (2h))
    float2 x = a[i0], y = a[i0 + h];
    float2 t = make_float2(y.x * c - y.y * s, y.x * s + y.y * c);
    a[i0] = make_float2(x.x + t.x, x.y + t.y);
    a[i0 + h] = make_float2(x.x - t.x, x.y - t.y);
}

void solve(const float* input, float* output, int N) {
    int lg = 0;
    while ((1 << lg) < N) ++lg;
    float2* out = reinterpret_cast<float2*>(output);
    if (lg == 0) { cudaMemcpy(output, input, 8, cudaMemcpyDeviceToDevice); return; }
    bit_reverse<<<(N + 255) / 256, 256>>>(reinterpret_cast<const float2*>(input), out, N, lg);
    for (int h = 1; h < N; h <<= 1) stage<<<(N / 2 + 255) / 256, 256>>>(out, N, h);
}
