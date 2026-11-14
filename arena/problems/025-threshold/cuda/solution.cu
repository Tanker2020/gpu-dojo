#include <cuda_runtime.h>
#include <stdint.h>

// Four pixels per thread through one 32-bit load and one 32-bit store; the N % 4 tail bytes are
// handled by the first threads. (cudaMalloc'd pointers are 256-byte aligned.)
__global__ void threshold_kernel(const uint8_t* image, uint8_t* out, int T, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int words = N / 4;
    if (i < words) {
        uchar4 p = reinterpret_cast<const uchar4*>(image)[i];
        uchar4 q;
        q.x = p.x > T ? 255 : 0;
        q.y = p.y > T ? 255 : 0;
        q.z = p.z > T ? 255 : 0;
        q.w = p.w > T ? 255 : 0;
        reinterpret_cast<uchar4*>(out)[i] = q;
    }
    int tail = words * 4 + i;
    if (i < N % 4) out[tail] = image[tail] > T ? 255 : 0;
}

void solve(const uint8_t* image, uint8_t* out, int T, int N) {
    int threads = 256;
    int work = N / 4 > 4 ? N / 4 : 4;
    int blocks = (work + threads - 1) / threads;
    threshold_kernel<<<blocks, threads>>>(image, out, T, N);
}
