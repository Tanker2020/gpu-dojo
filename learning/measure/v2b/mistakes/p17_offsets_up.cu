__global__ void warp_sum(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float v = (i < size) ? a[i] : 0.0f;
    for (int offset = 1; offset < 32; offset <<= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    if (lane == 0 && (i - lane) < size) out[i / 32] = v;
}
