// Puzzle 21 — naive baseline (used by `pz.py verify`): one global atomic per element.

__global__ void histogram(unsigned int* bins, const unsigned char* data, int size) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride)
        atomicAdd(&bins[data[i]], 1u);
}
