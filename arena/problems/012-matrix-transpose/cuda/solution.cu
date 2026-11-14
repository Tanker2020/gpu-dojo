#include <cuda_runtime.h>

#define TILE 32
#define BLOCK_ROWS 8

// Tiled transpose. A block loads a 32x32 tile with coalesced reads, then writes the
// TRANSPOSED tile with coalesced writes: the transposition happens inside shared memory.
// The +1 column of padding avoids 32-way bank conflicts when reading a tile column.
__global__ void transpose_kernel(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;   // input column
    int y = blockIdx.y * TILE + threadIdx.y;   // input row
    for (int j = 0; j < TILE; j += BLOCK_ROWS)
        if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = input[(size_t)(y + j) * cols + x];
    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;       // output column  (= input row)
    y = blockIdx.x * TILE + threadIdx.y;       // output row     (= input column)
    for (int j = 0; j < TILE; j += BLOCK_ROWS)
        if (x < rows && y + j < cols) output[(size_t)(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}

void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads(TILE, BLOCK_ROWS);
    dim3 blocks((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_kernel<<<blocks, threads>>>(input, output, rows, cols);
}
