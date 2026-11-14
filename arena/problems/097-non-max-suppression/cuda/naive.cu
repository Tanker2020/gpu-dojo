#include <cuda_runtime.h>

// The sequential greedy algorithm with a parallel inner loop: rank the boxes, then ONE block walks the boxes in visiting order; for each box all
// 1024 threads test it against the list of boxes kept so far (each thread a slice of the list), a block-wide OR says whether it is suppressed,
// and if not it is appended to the list.
__device__ __forceinline__ bool suppresses(float4 a, float4 b, float thr) {
    const float w = fmaxf(0.f, fminf(a.z, b.z) - fmaxf(a.x, b.x));
    const float h = fmaxf(0.f, fminf(a.w, b.w) - fmaxf(a.y, b.y));
    const float inter = w * h;
    const float uni = (a.z - a.x) * (a.w - a.y) + (b.z - b.x) * (b.w - b.y) - inter;
    return inter > thr * uni;
}
__global__ void rank_kernel(const float* __restrict__ scores, int* __restrict__ order, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float si = scores[i];
    int r = 0;
    for (int j = 0; j < N; ++j) r += (scores[j] > si) || (scores[j] == si && j < i);
    order[r] = i;
}
__global__ void greedy_kernel(const float* __restrict__ boxes, const int* __restrict__ order, float4* kept_boxes, int* kept_idx, int* keep, int* count, int N, float thr) {
    __shared__ int nkept;
    if (threadIdx.x == 0) nkept = 0;
    __syncthreads();
    for (int k = 0; k < N; ++k) {
        const int i = order[k];
        const float4 bi = *reinterpret_cast<const float4*>(boxes + 4 * (size_t)i);
        const int n = nkept;
        int sup = 0;
        for (int j = threadIdx.x; j < n; j += blockDim.x) sup |= suppresses(kept_boxes[j], bi, thr);
        if (!__syncthreads_or(sup)) {
            if (threadIdx.x == 0) { kept_boxes[n] = bi; kept_idx[n] = i; nkept = n + 1; }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < N; i += blockDim.x) keep[i] = i < nkept ? kept_idx[i] : -1;
    if (threadIdx.x == 0) count[0] = nkept;
}
void solve(const float* boxes, const float* scores, int* keep, int* count, int N, float thr) {
    int *order, *kept_idx;
    float4* kept_boxes;
    cudaMalloc(&order, (size_t)N * sizeof(int));
    cudaMalloc(&kept_idx, (size_t)N * sizeof(int));
    cudaMalloc(&kept_boxes, (size_t)N * sizeof(float4));
    rank_kernel<<<(N + 255) / 256, 256>>>(scores, order, N);
    greedy_kernel<<<1, 1024>>>(boxes, order, kept_boxes, kept_idx, keep, count, N, thr);
    cudaFree(order);
    cudaFree(kept_idx);
    cudaFree(kept_boxes);
}
