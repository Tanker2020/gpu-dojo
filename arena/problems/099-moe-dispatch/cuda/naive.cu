#include <cuda_runtime.h>

// The simplest stable approach: one thread per expert.  Thread e scans the whole expert array twice, once to count its tokens and once to place
// them in order (a serial cursor per expert keeps the order stable); a single-thread scan turns the counts into offsets; then a gather kernel copies the rows.
__global__ void count_kernel(const int* __restrict__ expert, int* __restrict__ cnt, int T, int E) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int c = 0;
    for (int i = 0; i < T; ++i) c += (expert[i] == e);
    cnt[e] = c;
}
__global__ void scan_kernel(const int* __restrict__ cnt, int* __restrict__ offsets, int E) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int s = 0;
        for (int e = 0; e < E; ++e) { offsets[e] = s; s += cnt[e]; }
        offsets[E] = s;
    }
}
__global__ void place_kernel(const int* __restrict__ expert, const int* __restrict__ offsets, int* __restrict__ src, int T, int E) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int cur = offsets[e];
    for (int i = 0; i < T; ++i) if (expert[i] == e) src[cur++] = i;
}
__global__ void gather_kernel(const float* __restrict__ x, const int* __restrict__ src, float* __restrict__ y, int T, int H) {
    const size_t n = (size_t)T * H;
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        const size_t slot = k / H, j = k % H;
        y[k] = x[(size_t)src[slot] * H + j];
    }
}
void solve(const float* x, const int* expert, float* y, int* src, int* offsets, int T, int H, int E) {
    int* cnt;
    cudaMalloc(&cnt, (size_t)E * sizeof(int));
    count_kernel<<<(E + 127) / 128, 128>>>(expert, cnt, T, E);
    scan_kernel<<<1, 32>>>(cnt, offsets, E);
    place_kernel<<<(E + 127) / 128, 128>>>(expert, offsets, src, T, E);
    gather_kernel<<<1024, 256>>>(x, src, y, T, H);
    cudaFree(cnt);
}
