#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// x, out: S tokens x NH heads x D floats (row-major, D even). pos: S ints. For d in [0, D/2):
//   theta = pos[s] * base^(-2d/D)
//   out[d]        = x[d] * cos(theta) - x[d + D/2] * sin(theta)
//   out[d + D/2]  = x[d + D/2] * cos(theta) + x[d] * sin(theta)      (per head, "rotate half" layout)
void solve(const float* x, const int* pos, float* out, int S, int NH, int D, float base) {
    // TODO: launch your kernel(s)
}
