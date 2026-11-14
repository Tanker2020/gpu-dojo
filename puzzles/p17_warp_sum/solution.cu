// Puzzle 17 — Warp Sum (reference solution)

__global__ void warp_sum(float* out, const float* a, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;        // position inside the warp, 0..31

    // Out-of-range lanes load 0 instead of leaving: all 32 lanes must execute the shuffles below.
    float v = (i < size) ? a[i] : 0.0f;

    // Tree reduction inside the warp, entirely in registers. In each step lane L adds the value
    // held by lane L+offset. 0xffffffff = "all 32 lanes take part".
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);

    // Only lane 0 holds the complete sum. A warp whose first element is past the end has no output slot.
    if (lane == 0 && (i - lane) < size) out[i / 32] = v;
}
