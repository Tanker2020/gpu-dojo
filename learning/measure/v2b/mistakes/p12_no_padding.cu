__global__ void prefix_sum_block(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    if (t < size) x[t] = a[t];
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        float add = 0.0f;
        if (t >= offset) add = x[t - offset];
        __syncthreads();
        if (t >= offset) x[t] += add;
        __syncthreads();
    }
    if (t < size) out[t] = x[t];
}
