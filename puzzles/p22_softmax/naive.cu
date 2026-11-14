// Puzzle 22 — naive baseline (used by `pz.py verify`): one thread per row, the other 255 threads idle.

__global__ void softmax_rows(float* out, const float* in, int rows, int cols) {
    if (threadIdx.x != 0) return;
    const float* x = in + (size_t)blockIdx.x * cols;
    float* y = out + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int j = 0; j < cols; ++j) m = fmaxf(m, x[j]);
    float s = 0.0f;
    for (int j = 0; j < cols; ++j) s += expf(x[j] - m);
    for (int j = 0; j < cols; ++j) y[j] = expf(x[j] - m) / s;
}
