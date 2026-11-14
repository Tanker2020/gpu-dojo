__global__ void prefix_sum_block(float* out, const float* a, int size) {
    __shared__ float x[TPB];
    int t = threadIdx.x;
    x[t] = (t < size) ? a[t] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < TPB; offset *= 2) {
        if (t >= offset) {
            float add = x[t - offset];
            __syncthreads();
            x[t] += add;
            __syncthreads();
        }
    }
    if (t < size) out[t] = x[t];
}
