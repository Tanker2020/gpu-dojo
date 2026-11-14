__global__ void prefix_sum_block(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    x[t] = (t < size) ? a[t] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        float add = 0.0f;
        if (t >= offset) add = x[t - offset];
        __syncthreads();
        if (t >= offset) x[t] += add;
    }
    if (t < size) out[t] = x[t];
}
