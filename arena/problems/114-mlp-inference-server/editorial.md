## Overview
An inference server is the cleanest example of **state that is constant (weights) versus state that is per request (activations)**. The constant part goes to the device once and stays; the per-request part is a pair of reusable buffers that grow when a bigger batch arrives; each request then costs one small upload, one kernel per layer and one small download, with the host waiting only once, at the very end.

## Clarifying the requirements
- *Access pattern:* the same weights are used by every request; batch sizes vary wildly (here 70% of the requests carry at most 16 samples, 5% carry 129 to 1,024).
- *What dominates cost?* It depends on the batch. For a batch of one the layer is a matrix-vector product: it reads the whole weight matrix (1 MB for 512 x 512) to produce 512 numbers, so it is **bound by weight bandwidth and by launch/latency**, not by arithmetic. For batch 1,000 it is a matrix-matrix product, 1 GFLOP per request, and arithmetic and data reuse start to count. Meanwhile PCIe is cheap here: all 500 requests upload 54 MB (3.0 ms in the profile) and download 0.2 MB. If the weights (2.1 MB, about 0.12 ms at 17.9 GB/s) were re-sent for every request that would add 60 ms, as much as the whole benchmark.
- *Which limits bind?* `h2d <= weights + inputs`: no weight re-upload (**Resource Limit Exceeded** at once, even on a 192-parameter network). `allocations <= 6 x servers + 2 log2(max batch) + 4`: the "Batch sizes 1 .. 130" test makes 130 requests with ever larger batches, so buffers sized exactly for each request would allocate 260 times. Memory is bounded by the weights plus a few times the largest activation.
- *Semantics:* ReLU after every layer except the last (the output can be negative), `n = 0` is legal, two servers can coexist (no global state), reloading after unload works.

## Design 1: resident weights, textbook kernels, a synchronization after every layer
```include cuda/naive.cu
```
The weights are uploaded once and the activation buffers grow geometrically, so every limit is met. Each layer is the textbook decomposition: a matmul kernel with **one thread per output element** (a warp's 32 threads read 32 different weight rows, so the loads are not coalesced and each weight row is re-read for every batch row), a separate bias kernel, a separate ReLU kernel, and a `cudaDeviceSynchronize` after each layer. A request with 3 layers costs 8 launches and 3 host waits. On the benchmark the matmul kernels take 112 ms of GPU time, the bias and ReLU kernels another 2.6 ms, and the 4,000 launches and 1,500 synchronizations add host time.

## Design 2: resident weights, one fused kernel per layer, one sync per request
```include cuda/solution.cu
```
- **Weights:** one packed device buffer, one `cudaMemcpy` in `server_load`; layer offsets are computed on the host.
- **Activations:** two ping-pong buffers (`buf_a`, `buf_b`) sized for `batch x widest layer`; when a batch needs more, both are replaced by buffers at least twice as large (`max(need, 2 x cap, 64 rows)`), so the total number of allocations is logarithmic in the largest batch. Layer `l` reads from one buffer and writes to the other; the pointers swap.
- **Fused layer kernel** (`linear_act`): one *warp* per (output feature, tile of 16 batch rows). The 32 lanes walk the weight row together (consecutive lanes read consecutive weights: coalesced), keep 16 partial sums in registers (one per batch row), then reduce them with `__shfl_down_sync`; lane 0 adds the bias, applies the ReLU (all layers but the last) and writes. The weight row is read once per 16 samples instead of once per sample; bias and ReLU cost no extra kernel and no extra memory pass.
- **No synchronization between layers:** the kernels queue in order on the default stream, the input copy before them is `cudaMemcpyAsync` (from pageable memory it returns once the data is staged), and the host waits only in the final `cudaMemcpy` of the result.

## Resource & performance analysis
```perf-table
```
Measured on the benchmark (500 requests, 54 MB of inputs): Design 2 takes about **80 ms**, Design 1 about **137 ms** (1.7x slower, tier bronze). GPU time of Design 2: the fused kernels take 63.6 ms (1,500 launches, 43 us on average, but the 25 requests with batches of 129 to 1,024 account for most of it: the slowest launch takes 0.73 ms); the transfers are 3.1 ms up and 0.4 ms down. Design 1's matmul kernels take 112 ms (75 us on average), plus 2.6 ms of bias and ReLU. The resource card is identical for both designs: 2.1 MB + 54 MB up (the weights once, then the batches), 0.2 MB down, 11 allocations, no leak. So the designs differ in kernel quality and launch count only; the *design* limits (no weight re-upload, bounded allocations) are met by both, and violating them would be much worse than the 1.7x here: re-sending the weights per request would add 500 x 0.12 ms = 60 ms and an immediate **Resource Limit Exceeded**.

## Trade-offs and alternatives
- **A real GEMM for big batches.** The fused warp-per-row kernel reads the weights once per 16 samples; for batches of hundreds a tiled shared-memory (or tensor-core) kernel as in Puzzles 16 and 23 is several times faster. Production servers dispatch on batch size: a GEMV-style kernel for small batches, a tiled GEMM for large ones.
- **CUDA Graphs:** the layer sequence is fixed, so capturing it as a graph (per batch-size bucket) removes most of the per-layer launch cost, which matters when the batch is 1 and the whole forward pass is a few microseconds.
- **Dynamic batching:** a real server collects requests for a few milliseconds and runs them as one batch, because the weight read is shared; the API here gives you the batches already formed.
- **Streams per model / per request** let several requests overlap their copies with each other's compute; with pageable host memory the copies are partly staged synchronously, so pinned staging buffers are the usual next step.
- **Lower precision (fp16/int8 weights)** halves or quarters the weight traffic, which is the bound for small batches.

## Common mistakes
- Re-uploading the weights for every request: **Resource Limit Exceeded** (`h2d_bytes = 9.89 KB, but at most 7.89 KB` already on a 192-parameter network).
- Allocating (or growing to the exact size) the activation buffers per request: **Resource Limit Exceeded** (`allocations = 261, but at most 26`).
- ReLU after the last layer: **Wrong Answer** (`output 0 = 0, expected -7`).
- Indexing the weight matrix as `W[k * out + o]` (transposed): **Wrong Answer** on the first example.
- Applying the bias of the wrong layer, or reading the packed weights at the wrong offset: **Wrong Answer** from the second layer on.
- Keeping one global weights buffer instead of one per `Server`: **Wrong Answer** or **Runtime Error** in the two-servers test.
- Forgetting to free the weights or the activation buffers in `server_unload`: **Memory Leak**.

## Going further
Look at how TensorRT, ONNX Runtime and Triton Inference Server organize exactly this: weights loaded once per model instance, activation memory planned and reused (a memory pool, as in problem 109), dynamic batching, CUDA Graphs per batch bucket, and streams for concurrency.
