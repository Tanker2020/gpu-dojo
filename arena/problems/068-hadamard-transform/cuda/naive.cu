#include <cuda_runtime.h>

// Naive: one kernel launch per butterfly stage, everything in global memory. The first stage reads x and writes y;
// the others work in place on y. log2(n) passes over the whole matrix: each reads and writes every element.
__global__ void stage(const float* in, float* y, long long butterflies, int n, int h) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= butterflies) return;
    long long group = b / h;                         // which block of 2h elements (across all rows)
    int j = (int)(b % h);
    long long i = group * 2 * h + j;
    float a = in[i], c = in[i + h];
    y[i] = a + c;
    y[i + h] = a - c;
}

__global__ void copy_row(const float* x, float* y, long long total) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = x[i];
}

void solve(const float* x, float* y, int M, int n) {
    long long total = (long long)M * n;
    if (n == 1) { copy_row<<<(int)((total + 255) / 256), 256>>>(x, y, total); return; }
    long long butterflies = total / 2;
    int blocks = (int)((butterflies + 255) / 256);
    stage<<<blocks, 256>>>(x, y, butterflies, n, 1);
    for (int h = 2; h < n; h <<= 1) stage<<<blocks, 256>>>(y, y, butterflies, n, h);
}
