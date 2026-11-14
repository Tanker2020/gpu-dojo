#include <cuda_runtime.h>

// Temporal blocking. One launch advances the grid by up to S = 4 iterations. A block of 32 x 32 threads loads a
// 64 x 64 tile (a halo of S cells around its 56 x 56 output tile) into shared memory; each thread owns 2 x 2 cells
// of it. The iterations run in shared memory (two buffers), and only the middle 56 x 56 cells are written back: their
// values never depended on cells outside the tile (the valid region shrinks by one cell per iteration). DRAM traffic
// per iteration is about 1/S of the one-launch-per-iteration scheme. Border cells of the grid stay fixed inside
// the tile as well. The bigger tile (77% useful cells instead of 56%) also halves the redundant work of a 32 x 32 tile.
#define S 4
#define TILE 64
#define OUTT (TILE - 2 * S)

__global__ void __launch_bounds__(1024) jacobi_tiles(const float* __restrict__ src, float* __restrict__ dst, int H, int W, int steps) {
    __shared__ float buf[2][TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * OUTT - S, by = blockIdx.y * OUTT - S;
    float v[2][2];
    bool fixed[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int gx = bx + tx + 32 * b, gy = by + ty + 32 * a;
            bool inside = gx >= 0 && gx < W && gy >= 0 && gy < H;
            fixed[a][b] = !inside || gx == 0 || gx == W - 1 || gy == 0 || gy == H - 1;     // cells that never change
            v[a][b] = inside ? src[(size_t)gy * W + gx] : 0.0f;
            buf[0][ty + 32 * a][tx + 32 * b] = v[a][b];
        }
    __syncthreads();
    int cur = 0;
    for (int k = 0; k < steps; ++k) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                int lx = tx + 32 * b, ly = ty + 32 * a;
                if (!fixed[a][b] && lx > 0 && lx < TILE - 1 && ly > 0 && ly < TILE - 1)
                    v[a][b] = 0.25f * (buf[cur][ly - 1][lx] + buf[cur][ly + 1][lx] + buf[cur][ly][lx - 1] + buf[cur][ly][lx + 1]);
                buf[cur ^ 1][ly][lx] = v[a][b];
            }
        cur ^= 1;
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int lx = tx + 32 * b, ly = ty + 32 * a, gx = bx + lx, gy = by + ly;
            if (gx >= 0 && gx < W && gy >= 0 && gy < H && lx >= S && lx < TILE - S && ly >= S && ly < TILE - S)
                dst[(size_t)gy * W + gx] = v[a][b];
        }
}

void solve(const float* in, float* out, int H, int W, int T) {
    size_t bytes = (size_t)H * W * sizeof(float);
    if (T == 0) { cudaMemcpy(out, in, bytes, cudaMemcpyDeviceToDevice); return; }
    static float* tmp = nullptr;
    static size_t cap = 0;
    if (cap < bytes) { if (tmp) cudaFree(tmp); cudaMalloc(&tmp, bytes); cap = bytes; }
    int L = (T + S - 1) / S;
    dim3 block(32, 32), grid((W + OUTT - 1) / OUTT, (H + OUTT - 1) / OUTT);
    const float* src = in;
    for (int l = 0; l < L; ++l) {
        float* dst = ((L - 1 - l) % 2 == 0) ? out : tmp;       // the last launch writes out
        int steps = (l == L - 1) ? T - S * (L - 1) : S;
        jacobi_tiles<<<grid, block>>>(src, dst, H, W, steps);
        src = dst;
    }
}
