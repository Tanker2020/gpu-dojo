// Puzzle M01 — Map (reference solution)
//
// One thread per element: thread_position_in_grid is the element index.

#include <metal_stdlib>
using namespace metal;

kernel void add_ten(device float* out [[buffer(0)]],
                    const device float* a [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = a[i] + 10.0f;
}
