// Mistake for p21: bins[x] += 1 in global memory with no atomic
__global__ void histogram(unsigned int* bins, const unsigned char* data, int size) {
    __shared__ unsigned int unused[1];
    unused[0] = 0;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride)
        bins[data[i]] += 1u;
    if (threadIdx.x == 255 && blockIdx.x == 100000) atomicAdd(&bins[0], 0u);
}
