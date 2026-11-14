#include <cuda_runtime.h>
#include <cstddef>
#include <algorithm>
#include <vector>

// The weights go to the device once, in server_load, as ONE packed buffer. A request only moves its input batch up and its
// output down; activations ping-pong between two device buffers that grow geometrically (so the number of cudaMalloc calls is
// O(log max_batch) however many requests come), and every layer is ONE kernel (matrix product + bias + ReLU).
struct Server {
    int L;
    std::vector<int> dims;
    std::vector<size_t> w_off, b_off;               // float offsets of W_l and b_l inside d_w
    float* d_w = nullptr;
    float *buf_a = nullptr, *buf_b = nullptr; size_t cap = 0;     // activation buffers (floats each)
    int max_width = 0;
};

enum { ROWS = 16 };   // batch rows handled by one warp: W is read once for 16 rows

// Y[n x out] = act(X[n x in] * W^T + b). One WARP per (output feature, tile of 16 batch rows): the 32 lanes walk the weight row
// together (coalesced), keep 16 partial sums in registers (one per batch row) and combine them with warp shuffles.
__global__ void linear_act(const float* X, const float* W, const float* bias, float* Y, int n, int in, int out, int relu) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int o = blockIdx.x * 8 + warp;
    int r0 = blockIdx.y * ROWS;
    if (o >= out) return;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
    const float* w = W + (size_t)o * in;
    for (int k = lane; k < in; k += 32) {
        float wv = w[k];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            if (r0 + r < n) acc[r] += wv * X[(size_t)(r0 + r) * in + k];
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
    if (lane == 0) {
        float b = bias[o];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            if (r0 + r < n) { float v = acc[r] + b; Y[(size_t)(r0 + r) * out + o] = relu ? fmaxf(v, 0.f) : v; }
    }
}

Server* server_load(const float* h_weights, int n_layers, const int* h_dims) {
    Server* s = new Server;
    s->L = n_layers;
    s->dims.assign(h_dims, h_dims + n_layers + 1);
    size_t total = 0;
    for (int l = 0; l < n_layers; ++l) {
        int in = s->dims[l], out = s->dims[l + 1];
        s->w_off.push_back(total); total += (size_t)out * in;
        s->b_off.push_back(total); total += out;
        s->max_width = std::max(s->max_width, std::max(in, out));
    }
    cudaMalloc(&s->d_w, total * sizeof(float));
    cudaMemcpy(s->d_w, h_weights, total * sizeof(float), cudaMemcpyHostToDevice);        // the only time the weights cross PCIe
    return s;
}

static void ensure_buffers(Server* s, int n) {
    size_t need = (size_t)n * s->max_width;
    if (need <= s->cap) return;
    size_t nc = std::max<size_t>({need, s->cap * 2, (size_t)64 * s->max_width});          // geometric growth
    if (s->buf_a) { cudaFree(s->buf_a); cudaFree(s->buf_b); }
    cudaMalloc(&s->buf_a, nc * sizeof(float));
    cudaMalloc(&s->buf_b, nc * sizeof(float));
    s->cap = nc;
}

void server_infer(Server* s, const float* h_batch, int n, float* h_out) {
    if (n <= 0) return;
    ensure_buffers(s, n);
    cudaMemcpyAsync(s->buf_a, h_batch, (size_t)n * s->dims[0] * sizeof(float), cudaMemcpyHostToDevice);
    float *cur = s->buf_a, *nxt = s->buf_b;
    for (int l = 0; l < s->L; ++l) {
        int in = s->dims[l], out = s->dims[l + 1];
        dim3 grid((out + 7) / 8, (n + ROWS - 1) / ROWS);
        linear_act<<<grid, 256>>>(cur, s->d_w + s->w_off[l], s->d_w + s->b_off[l], nxt, n, in, out, l + 1 < s->L);
        std::swap(cur, nxt);
    }
    cudaMemcpy(h_out, cur, (size_t)n * s->dims[s->L] * sizeof(float), cudaMemcpyDeviceToHost);   // one sync per request, at the very end
}

void server_unload(Server* s) {
    if (!s) return;
    cudaFree(s->d_w);
    if (s->buf_a) { cudaFree(s->buf_a); cudaFree(s->buf_b); }
    delete s;
}
