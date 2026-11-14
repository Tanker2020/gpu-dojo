// Mistake for p18: one atomicAdd per thread, no warp or block reduction
__global__ void reduce_sum(float* out, const float* a, int size) {
    float sum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride) sum += a[i];
    atomicAdd(out, sum);
}
