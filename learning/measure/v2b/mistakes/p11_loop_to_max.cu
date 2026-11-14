__global__ void conv1d(float* out, const float* a, const float* b, int a_size, int b_size) {
    __shared__ float tile[TPB + MAX_CONV - 1];
    __shared__ float filt[MAX_CONV];
    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;
    int i = start + t;
    tile[t] = (i < a_size) ? a[i] : 0.0f;
    if (t < MAX_CONV - 1) { int g = start + TPB + t; tile[TPB + t] = (g < a_size) ? a[g] : 0.0f; }
    if (t < MAX_CONV) filt[t] = b[t];
    __syncthreads();
    if (i < a_size) {
        float acc = 0.0f;
        for (int j = 0; j < MAX_CONV; ++j) acc += filt[j] * tile[t + j];
        out[i] = acc;
    }
}
