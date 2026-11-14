You are building a model server: a small multilayer perceptron (MLP) is loaded once and then answers inference requests, each with a different batch size (one request may carry a single sample, the next 700). The weights are megabytes and never change, the inputs are fresh for every request. A server that re-sends the weights, or asks the allocator for new buffers on every request, wastes more time than the network itself. The design question is **what lives on the device between requests**.

The network has `n_layers` fully connected layers. Layer `l` maps `dims[l]` features to `dims[l+1]` features: `y = W_l · x + b_l`, where `W_l` is a `dims[l+1] × dims[l]` row-major matrix, followed by a **ReLU** (`max(y, 0)`) for every layer **except the last** (the output of the network is linear and can be negative). The weights of all layers arrive in one packed array: `W_0`, then `b_0`, then `W_1`, then `b_1`, and so on.

## API
```cpp
struct Server;                                  // you define it: device-resident weights, buffers, bookkeeping

// h_weights: HOST pointer (pageable), valid only during the call. Total length = sum over layers of (dims[l+1]*dims[l] + dims[l+1])
// floats, packed as described above. h_dims: HOST pointer with n_layers + 1 ints (copy it if you need it later).
// 1 <= n_layers <= 8, 1 <= dims[i] <= 1024.
Server* server_load(const float* h_weights, int n_layers, const int* h_dims);

// h_batch: HOST pointer, n x dims[0] floats, row-major. h_out: HOST pointer, n x dims[n_layers] floats, row-major.
// 0 <= n <= 4096 (n = 0 does nothing). Synchronous: h_out is complete when the call returns.
void server_infer(Server* s, const float* h_batch, int n, float* h_out);

// Releases everything.
void server_unload(Server* s);
```
All functions have C++ linkage and are called from one host thread. Two servers (different networks) can be loaded at the same time, and requests to them interleave.

## Requirements
### Functional
- `server_infer` returns the outputs of the network for every row of the batch, within `|got - expected| <= 1e-4 + 1e-4 · |expected|` (the reference accumulates in double; any sensible summation order in `float` is inside the tolerance).
- Rows are independent; the batch size can change from call to call (including between very small and very large).

### Non-functional
- Judge-enforced budget (see the resources card), with `weights_up` the bytes of the weights passed to all `server_load` calls, `in_bytes`/`out_bytes` the total bytes of all request batches and results:
  - host→device traffic at most `weights_up + in_bytes + 4 KB`: **the weights cross PCIe once per load, never per request**,
  - device→host traffic at most `out_bytes + 4 KB`: only the results come back, not the intermediate activations,
  - at most `6 × servers + 2 × ceil(log2(largest batch + 1)) + 4` device allocations over the whole run, however many requests there are,
  - peak device memory at most `weights + 8 × (largest batch × widest layer × 4 bytes) + 1 MB`,
  - at most `2 × requests + 4 × servers + 8` memcpy calls,
  - no device memory left allocated after `server_unload`.
- Only CUDA runtime + device code; no external libraries (no cuBLAS). The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence of 500 requests with batch sizes from 1 to 1,024 (70% of them at most 16) on a 512 → 512 → 512 → 10 network, including `server_load` and `server_unload`.

## Example
```
server_load(dims = [2, 2, 1], weights = [1,-1, 2,0,  0,-1,   1,1,  0.5])
       layer 0: W0 = [[1,-1],[2,0]], b0 = [0,-1];   layer 1: W1 = [[1,1]], b1 = [0.5]
infer(batch = [[1,2],[3,1]])  -> [[1.5], [7.5]]
       sample (1,2): layer 0 -> (-1, 1) -> ReLU (0, 1); layer 1 -> 0 + 1 + 0.5 = 1.5
       sample (3,1): layer 0 -> (2, 5) -> ReLU (2, 5); layer 1 -> 2 + 5 + 0.5 = 7.5
server_unload

server_load(dims = [1, 1], weights = [2, -1])          (one layer: y = 2x - 1, no ReLU because it is the last layer)
infer(batch = [[3], [-3]])    -> [[5], [-7]]
infer(batch = [[0.5]])        -> [[0]]
```

## Constraints
- 1 ≤ n_layers ≤ 8
- 1 ≤ dims[i] ≤ 1024
- 0 ≤ n ≤ 4,096 per request
- At most 100,000 requests per sequence
- Weights and inputs are finite floats of moderate magnitude (the tests use weights of order 1/sqrt(fan-in))
