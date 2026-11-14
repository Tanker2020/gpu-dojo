__global__ void warp_sum(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float v = (i < size) ? a[i] : 0.0f;
    unsigned mask = __ballot_sync(0xffffffff, i < size);
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(mask, v, offset);
    if (lane == 0 && (i - lane) < size) out[i / 32] = v;
}
