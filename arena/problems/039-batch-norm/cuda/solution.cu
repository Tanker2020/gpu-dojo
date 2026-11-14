#include <cuda_runtime.h>

#define TX 32            // columns per block (one warp wide: a row segment is 128 contiguous bytes)
#define TY 8             // row lanes per block
#define MAX_BLOCKS 1024  // target number of blocks in the 2D grid

// Grid: (ceil(C / 32), R). Block (x, y): 32 columns, a chunk of rows strided by R * TY.
// Every pass has the same shape: threads of one warp read 32 consecutive columns of a row (coalesced).

// Pass 1: partial column sums of this block's row chunk -> part_sum[blockIdx.y][column].
__global__ void col_sum(const float* input, float* part_sum, int N, int C) {
    __shared__ float red[TY][TX];
    int c = blockIdx.x * TX + threadIdx.x;
    float s = 0.0f;
    if (c < C)
        for (int n = blockIdx.y * TY + threadIdx.y; n < N; n += gridDim.y * TY) s += input[(size_t)n * C + c];
    red[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        for (int k = 1; k < TY; ++k) s += red[k][threadIdx.x];
        part_sum[(size_t)blockIdx.y * C + c] = s;
    }
}

// Pass 2: the mean of each column = (sum of the R partials) / N, then partial sums of (x - mean)^2.
__global__ void col_sqdev(const float* input, const float* part_sum, float* part_sq, int N, int C) {
    __shared__ float red[TY][TX];
    __shared__ float mean_s[TX];
    int c = blockIdx.x * TX + threadIdx.x;
    if (threadIdx.y == 0) {
        float s = 0.0f;
        if (c < C) for (int r = 0; r < gridDim.y; ++r) s += part_sum[(size_t)r * C + c];
        mean_s[threadIdx.x] = s / N;
    }
    __syncthreads();
    float mean = mean_s[threadIdx.x], q = 0.0f;
    if (c < C)
        for (int n = blockIdx.y * TY + threadIdx.y; n < N; n += gridDim.y * TY) {
            float d = input[(size_t)n * C + c] - mean;
            q += d * d;
        }
    red[threadIdx.y][threadIdx.x] = q;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        for (int k = 1; k < TY; ++k) q += red[k][threadIdx.x];
        part_sq[(size_t)blockIdx.y * C + c] = q;
    }
}

// Pass 3: recompute mean and 1/sqrt(var + eps) for this block's 32 columns, then normalize the row chunk.
__global__ void normalize(const float* input, const float* gamma, const float* beta, const float* part_sum,
                          const float* part_sq, float* output, int N, int C, float eps) {
    __shared__ float mean_s[TX], scale_s[TX], shift_s[TX];
    int c = blockIdx.x * TX + threadIdx.x;
    if (threadIdx.y == 0 && c < C) {
        float s = 0.0f, q = 0.0f;
        for (int r = 0; r < gridDim.y; ++r) { s += part_sum[(size_t)r * C + c]; q += part_sq[(size_t)r * C + c]; }
        float inv = rsqrtf(q / N + eps);
        mean_s[threadIdx.x] = s / N;
        scale_s[threadIdx.x] = gamma[c] * inv;
        shift_s[threadIdx.x] = beta[c];
    }
    __syncthreads();
    if (c >= C) return;
    float mean = mean_s[threadIdx.x], scale = scale_s[threadIdx.x], shift = shift_s[threadIdx.x];
    for (int n = blockIdx.y * TY + threadIdx.y; n < N; n += gridDim.y * TY)
        output[(size_t)n * C + c] = (input[(size_t)n * C + c] - mean) * scale + shift;
}

void solve(const float* input, const float* gamma, const float* beta, float* output, int N, int C, float eps) {
    static float* scratch = nullptr;            // part_sum and part_sq, grown when a larger problem appears
    static size_t cap = 0;
    int bx = (C + TX - 1) / TX;
    int groups = (N + TY - 1) / TY;             // row groups of TY rows
    int R = MAX_BLOCKS / bx;
    if (R < 1) R = 1;
    if (R > groups) R = groups;
    size_t need = 2 * (size_t)R * C;
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need * sizeof(float));
        cap = need;
    }
    float* part_sum = scratch;
    float* part_sq = scratch + (size_t)R * C;
    dim3 grid(bx, R), block(TX, TY);
    col_sum<<<grid, block>>>(input, part_sum, N, C);
    col_sqdev<<<grid, block>>>(input, part_sum, part_sq, N, C);
    normalize<<<grid, block>>>(input, gamma, beta, part_sum, part_sq, output, N, C, eps);
}
