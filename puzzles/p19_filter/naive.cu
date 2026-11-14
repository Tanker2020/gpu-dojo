// Puzzle 19 — naive baseline (used by `pz.py verify`): one atomic per kept element.

__global__ void filter_positive(float* out, int* count, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && a[i] > 0.0f) {
        int slot = atomicAdd(count, 1);
        out[slot] = a[i];
    }
}
