// Puzzle 18 — naive baseline (used by `pz.py verify`): one atomicAdd per element.

__global__ void reduce_sum(float* out, const float* a, int size) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride)
        atomicAdd(out, a[i]);
}
