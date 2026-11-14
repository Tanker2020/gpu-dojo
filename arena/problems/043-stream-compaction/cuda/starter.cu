#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// input: N floats. out: room for N floats, count: ONE int (both uninitialized). All device pointers.
// Write the elements with input[i] > 0 to out[0..k) in their original order and set *count = k.
void solve(const float* input, float* out, int* count, int N) {
    // TODO: launch your kernel(s)
}
