#include <cuda_runtime.h>
#include <math.h>

// "Make it dense, then call dense attention": gather the pages of every sequence into contiguous K and V tensors
// [B][max_len][H][d], then three kernels: scores, softmax, weighted sum of V. The gather copies every cached byte once more
// (read + write), and the scores live in global memory.
__global__ void gather(const float* Kc, const float* Vc, const int* bt, const int* lens, float* Kd, float* Vd,
                       int H, int d, int ps, int max_pages, int max_len) {
    int b = blockIdx.y, t = blockIdx.x;
    if (t >= lens[b]) return;
    size_t src = (((size_t)bt[(size_t)b * max_pages + t / ps] * ps + t % ps) * H) * d;
    size_t dst = (((size_t)b * max_len + t) * H) * d;
    for (int j = threadIdx.x; j < H * d; j += blockDim.x) { Kd[dst + j] = Kc[src + j]; Vd[dst + j] = Vc[src + j]; }
}
__global__ void scores(const float* Q, const float* Kd, const int* lens, float* S, int B, int H, int d, int max_len) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    if (t >= max_len) return;
    if (t >= lens[b]) { S[(size_t)bh * max_len + t] = -INFINITY; return; }
    const float* k = Kd + (((size_t)b * max_len + t) * H + h) * d;
    const float* q = Q + (size_t)bh * d;
    float dot = 0.f;
    for (int j = 0; j < d; ++j) dot += q[j] * k[j];
    S[(size_t)bh * max_len + t] = dot * rsqrtf((float)d);
}
__global__ void softmax_rows(float* S, int max_len) {
    __shared__ float red[256];
    float* row = S + (size_t)blockIdx.x * max_len;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < max_len; i += 256) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
    m = red[0]; __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < max_len; i += 256) { float e = expf(row[i] - m); row[i] = e; s += e; }
    red[threadIdx.x] = s; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    float inv = 1.f / red[0];
    for (int i = threadIdx.x; i < max_len; i += 256) row[i] *= inv;
}
__global__ void weighted_sum(const float* S, const float* Vd, const int* lens, float* out, int H, int d, int max_len) {
    int bh = blockIdx.x, b = bh / H, h = bh % H, e = threadIdx.x;
    if (e >= d) return;
    float acc = 0.f;
    for (int t = 0; t < lens[b]; ++t) acc += S[(size_t)bh * max_len + t] * Vd[(((size_t)b * max_len + t) * H + h) * d + e];
    out[(size_t)bh * d + e] = acc;
}

void solve(const float* Q, const float* K_cache, const float* V_cache, const int* block_table, const int* seq_lens,
           float* output, int B, int H, int d, int page_size, int max_pages, int num_pages) {
    int max_len = max_pages * page_size;
    float *Kd, *Vd, *S;
    size_t dense = (size_t)B * max_len * H * d * sizeof(float);
    cudaMalloc(&Kd, dense); cudaMalloc(&Vd, dense);
    cudaMalloc(&S, (size_t)B * H * max_len * sizeof(float));
    gather<<<dim3(max_len, B), 128>>>(K_cache, V_cache, block_table, seq_lens, Kd, Vd, H, d, page_size, max_pages, max_len);
    scores<<<dim3((max_len + 127) / 128, B * H), 128>>>(Q, Kd, seq_lens, S, B, H, d, max_len);
    softmax_rows<<<B * H, 256>>>(S, max_len);
    weighted_sum<<<B * H, 128>>>(S, Vd, seq_lens, output, H, d, max_len);
    cudaFree(Kd); cudaFree(Vd); cudaFree(S);
}
