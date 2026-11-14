#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// Q, output: B x Hq x Sq x d.  K, V: B x Hkv x Skv x d.  All row-major device pointers.
// Hq is a multiple of Hkv; query head h uses key/value head h / (Hq / Hkv).
// Causal mask aligned to the end: query i sees keys 0 .. Skv - Sq + i.
void solve(const float* Q, const float* K, const float* V, float* output,
           int B, int Hq, int Hkv, int Sq, int Skv, int d) {
    // TODO: launch your kernel(s)
}
