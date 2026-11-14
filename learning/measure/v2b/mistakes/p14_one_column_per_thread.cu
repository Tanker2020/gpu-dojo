__global__ void row_sum(float* out, const float* a, int rows, int cols) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    int row = blockIdx.x;
    partial[t] = (t < cols) ? a[(size_t)row * cols + t] : 0.0f;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0) out[row] = partial[0];
}
