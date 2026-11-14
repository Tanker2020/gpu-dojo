// Host reference for 114: a multilayer perceptron, double-precision accumulation.
// dims = {d0, d1, ..., dL}; layer l maps d_l -> d_{l+1}: y = W x + b with W row-major (d_{l+1} x d_l), followed by ReLU for
// every layer except the last. The packed weight array holds, layer after layer: W_l (d_{l+1} * d_l floats), then b_l (d_{l+1}).
#include <algorithm>
#include <vector>
struct RefMLP {
    std::vector<int> dims;
    std::vector<float> w;
    RefMLP(const float* weights, int layers, const int* d) : dims(d, d + layers + 1) {
        size_t total = 0;
        for (int l = 0; l < layers; ++l) total += (size_t)dims[l + 1] * dims[l] + dims[l + 1];
        w.assign(weights, weights + total);
    }
    // x: n x d0, out: n x dL
    void infer(const float* x, int n, float* out) const {
        int L = (int)dims.size() - 1;
        std::vector<double> cur, nxt;
        for (int s = 0; s < n; ++s) {
            cur.assign(x + (size_t)s * dims[0], x + (size_t)(s + 1) * dims[0]);
            size_t off = 0;
            for (int l = 0; l < L; ++l) {
                int in = dims[l], o = dims[l + 1];
                nxt.assign(o, 0.0);
                for (int j = 0; j < o; ++j) {
                    double acc = w[off + (size_t)o * in + j];                 // bias
                    const float* row = &w[off + (size_t)j * in];
                    for (int k = 0; k < in; ++k) acc += (double)row[k] * cur[k];
                    nxt[j] = (l + 1 < L) ? std::max(acc, 0.0) : acc;
                }
                off += (size_t)o * in + o;
                cur.swap(nxt);
            }
            for (int j = 0; j < dims[L]; ++j) out[(size_t)s * dims[L] + j] = (float)cur[j];
        }
    }
};
