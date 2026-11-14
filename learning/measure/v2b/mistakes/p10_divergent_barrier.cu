__global__ void dot(float* out, const float* a, const float* b, int size) {
    __shared__ float partial[TPB];
    int t = threadIdx.x;
    partial[t] = (t < size) ? a[t] * b[t] : 0.0f;
    __syncthreads();
    for (int stride = TPB / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            partial[t] += partial[t + stride];
            __syncthreads();
        }
    }
    if (t == 0) out[0] = partial[0];
}
