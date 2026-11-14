#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// pred, target: N floats each. out: ONE float (uninitialized). All device pointers.
// out[0] = mean over i of (pred[i] - target[i])^2.
void solve(const float* pred, const float* target, float* out, int N) {
    // TODO: launch your kernel(s)
}
