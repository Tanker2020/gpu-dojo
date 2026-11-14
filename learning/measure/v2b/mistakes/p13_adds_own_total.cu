__global__ void scan_blocks(float* out, const float* a, float* block_sums, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    x[t] = (i < size) ? a[i] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        float add = 0.0f;
        if (t >= offset) add = x[t - offset];
        __syncthreads();
        if (t >= offset) x[t] += add;
        __syncthreads();
    }
    if (i < size) out[i] = x[t];

if (block_sums != nullptr && t == TPB - 1) block_sums[blockIdx.x] = x[t];
}
__global__ void add_offsets(float* out, const float* scanned_sums, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
if (blockIdx.x > 0 && i < size) out[i] += scanned_sums[blockIdx.x];
}
