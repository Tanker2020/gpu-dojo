// Puzzle 09 — Pooling (reference solution)

__global__ void pool3(float* out, const float* a, int size) {
    // TPB slots for this block's own elements, plus 2 halo slots in front.
    //   tile[0], tile[1]      : a[start-2], a[start-1]  (owned by the previous block)
    //   tile[2 .. TPB+1]      : a[start .. start+TPB-1] (owned by this block)
    __shared__ float tile[TPB + 2];

    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;
    int i = start + t;

    // Everyone loads its own element. Out-of-range slots are set to 0 so that
    // no thread ever reads uninitialised shared memory.
    tile[t + 2] = (i < size) ? a[i] : 0.0f;

    // The first two threads do a second job: fetch the halo.
    // Before the first block there is nothing to fetch, so the value is 0.
    if (t < 2) {
        int h = start - 2 + t;
        tile[t] = (h >= 0) ? a[h] : 0.0f;
    }

    // Barrier outside of every `if`: all TPB threads must arrive.
    __syncthreads();

    if (i < size) out[i] = tile[t] + tile[t + 1] + tile[t + 2];
}
