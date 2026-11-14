#include <cuda_runtime.h>
#include <cstddef>

// An inference server for a multilayer perceptron. All arrays you receive are HOST pointers.
//
//   server_load(weights, n_layers, dims)   dims has n_layers + 1 entries: layer l maps dims[l] -> dims[l+1] features. `weights`
//                                          holds, layer after layer, W_l (dims[l+1] x dims[l], row-major) then b_l (dims[l+1]);
//                                          it is valid only during the call. Computation of layer l: y = W_l x + b_l, then ReLU
//                                          for every layer EXCEPT the last (the output is linear).
//   server_infer(s, batch, n, out)         batch: n x dims[0] row-major; out: n x dims[n_layers] row-major. 0 <= n <= 4096.
//                                          Synchronous. Called many times with different batch sizes.
//   server_unload(s)
//
// Budget: the weights cross PCIe once (in server_load); a request moves only its batch up and its result down; the number of
// cudaMalloc calls stays logarithmic in the largest batch however many requests arrive.
struct Server {
    // TODO
};

Server* server_load(const float* h_weights, int n_layers, const int* h_dims) {
    // TODO
    return new Server;
}

void server_infer(Server* s, const float* h_batch, int n, float* h_out) {
    // TODO
}

void server_unload(Server* s) {
    delete s;
}
