#include <cuda_runtime.h>
#include <cstddef>
#include <algorithm>
#include <vector>

// Design 1: weights resident (uploaded once), activations in two geometrically growing buffers. The layer itself is the
// textbook version: one thread per output element reads its weight row sequentially (a warp reads 32 different rows: no
// coalescing), the bias and the ReLU are separate kernels, and the host synchronizes after every layer.
struct Server {
    int L;
    std::vector<int> dims;
    std::vector<size_t> w_off, b_off;
    float* d_w = nullptr;
    float *buf_a = nullptr, *buf_b = nullptr; size_t cap = 0;
    int max_width = 0;
};

__global__ void matmul_naive(const float* X, const float* W, float* Y, int n, int in, int out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= out || r >= n) return;
    float acc = 0.f;
    for (int k = 0; k < in; ++k) acc += W[(size_t)j * in + k] * X[(size_t)r * in + k];
    Y[(size_t)r * out + j] = acc;
}
__global__ void add_bias(float* Y, const float* b, int n, int out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * out) Y[i] += b[i % out];
}
__global__ void relu_kernel(float* Y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) Y[i] = fmaxf(Y[i], 0.f);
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
    cudaMemcpy(s->d_w, h_weights, total * sizeof(float), cudaMemcpyHostToDevice);
    return s;
}

static void ensure_buffers(Server* s, int n) {
    size_t need = (size_t)n * s->max_width;
    if (need <= s->cap) return;
    size_t nc = std::max<size_t>({need, s->cap * 2, (size_t)64 * s->max_width});
    if (s->buf_a) { cudaFree(s->buf_a); cudaFree(s->buf_b); }
    cudaMalloc(&s->buf_a, nc * sizeof(float));
    cudaMalloc(&s->buf_b, nc * sizeof(float));
    s->cap = nc;
}

void server_infer(Server* s, const float* h_batch, int n, float* h_out) {
    if (n <= 0) return;
    ensure_buffers(s, n);
    cudaMemcpy(s->buf_a, h_batch, (size_t)n * s->dims[0] * sizeof(float), cudaMemcpyHostToDevice);
    float *cur = s->buf_a, *nxt = s->buf_b;
    for (int l = 0; l < s->L; ++l) {
        int in = s->dims[l], out = s->dims[l + 1];
        matmul_naive<<<dim3((out + 127) / 128, n), 128>>>(cur, s->d_w + s->w_off[l], nxt, n, in, out);
        add_bias<<<(n * out + 255) / 256, 256>>>(nxt, s->d_w + s->b_off[l], n, out);
        if (l + 1 < s->L) relu_kernel<<<(n * out + 255) / 256, 256>>>(nxt, n * out);
        cudaDeviceSynchronize();
        std::swap(cur, nxt);
    }
    cudaMemcpy(h_out, cur, (size_t)n * s->dims[s->L] * sizeof(float), cudaMemcpyDeviceToHost);
}

void server_unload(Server* s) {
    if (!s) return;
    cudaFree(s->d_w);
    if (s->buf_a) { cudaFree(s->buf_a); cudaFree(s->buf_b); }
    delete s;
}
