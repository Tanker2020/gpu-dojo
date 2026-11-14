## Overview
AdamW keeps, for every parameter, two running statistics of its gradient: the first moment `m` (a moving average of the gradient) and the second moment `v` (a moving average of its square). The update moves each parameter by `lr * mhat / (sqrt(vhat) + eps)`, where the hats are bias-corrected, plus a decoupled weight decay `lr * wd * param`. Every element is independent, so the kernel is **elementwise and memory-bound**: it reads `grad`, `param`, `m`, `v`, writes `param`, `m`, `v` (7 floats, 28 bytes) and does about 14 flops. In training this runs on billions of parameters per step, so the only thing that matters is not moving more bytes than the 28.

Three details deserve attention:
- **Order of the updates.** `m` and `v` are updated first, and the parameter update uses the *new* `m` and `v`; the weight decay uses the *old* parameter. Doing the moments after the parameter (or decaying the updated parameter) gives different numbers.
- **Bias correction.** `1 - beta^step` is the same for every element, so compute it once on the host (in double, so that `1 - beta^step` loses no digits when `beta^step` is close to 1) and pass the reciprocal to the kernel. It is 1 when `step` is huge and 0.1 for the first step with `beta1 = 0.9`.
- **In-place state.** `param`, `m` and `v` are in/out: the judge restores them between benchmark launches so that every timed call performs the same step.

Relevant earlier puzzles: [2 (zip)](#/puzzles/p02_zip) for several input arrays and [6 (blocks)](#/puzzles/p06_blocks) for the launch configuration. This is the same bandwidth-bound structure as [SAXPY](#/arena/saxpy), with more arrays.

## Approach 1: three separate kernels
### Intuition
Write each assignment as its own kernel: one for `m`, one for `v`, one for `param`. The last kernel recomputes the bias corrections with `powf` for every element.

### Implementation
```include cuda/naive.cu
```

### Complexity
Traffic: `m` kernel reads `m, grad` and writes `m` (3 floats), `v` kernel the same, `param` kernel reads `param, m, v` and writes `param` (4 floats): 10 floats per element against the 7 of the fused version (+43%). Two extra launches and a `powf` pair per element on top.

## Approach 2: one fused kernel, bias corrections computed once (the solution)
### Intuition
Load the four inputs into registers, compute the two moments, the update and the three results, and store: each array is touched exactly once. The reciprocals of the bias corrections are scalar kernel arguments computed in double on the host.

### Implementation
```include cuda/solution.cu
```

### Complexity
28 bytes per element, nothing to reduce. At 16.7M elements the kernel moves 470 MB.

## Approach 3: variants that do not help
Two natural refinements were measured and are kept as alternatives: the same fused kernel with **per-element `powf`** (`alt_fused_scalar.cu`) and the fused kernel with **`float4` vector loads** (`alt_float4.cu`).

```include cuda/alt_float4.cu
```

Neither is faster than the plain fused kernel: the `powf` pair is computed once per thread on data that are already in flight, and the memory system is already saturated with 4-byte coalesced accesses, so vector loads do not buy a thing on this GPU. It is a good reminder to measure: the thing that matters here is fusion.

## Performance on your GPU
```perf-table
```
N = 16,777,216, step 1000: the fused kernel takes 0.783 ms (600 GB/s counted with the 28 bytes per element, about 88% of the 672 GB/s DRAM peak), the three-kernel version 1.107 ms (1.4 times slower; its own traffic is 43% higher, so it moves more than the figure shows). N = 24,000,001, step 1: 1.117 ms against 1.564 ms (1.4 times). The scalar-with-`powf` and the `float4` versions measure 0.762 ms and 0.797 ms on the first benchmark: equal within noise.

## Common mistakes
- **Using the old `m` or `v` in the parameter update** (computing the hats before the moments are updated): the first example already fails. *Wrong Answer*.
- **Forgetting to square the gradient in `v`**, or using `beta1` in the `v` update: *Wrong Answer*.
- **Skipping the bias correction** or using `step - 1` as the exponent: *Wrong Answer* (the error is largest in the first steps; a test with `step = 1` and one with `step = 100000` are included).
- **Decaying the updated parameter** (`q = p - lr*update; q -= lr*wd*q`): the difference is of order `lr² · wd`, invisible at typical hyper-parameters, so the tests include `lr = 0.1, wd = 1`. *Wrong Answer*.
- **`eps` inside the square root**, or missing: harmless when gradients are `O(1)`, wrong when they are tiny and `eps` dominates the denominator. The tiny-gradient test (`|g| ~ 1e-9`, `eps = 1e-8`) catches both. *Wrong Answer*.
- **Not storing a result** (`v` forgotten) or not guarding the last block: *Wrong Answer*; an unguarded last block writes past the arrays and the harness canary reports it.
- **A launch that rounds the grid down** (`N / 256`): *Runtime Error* for small `N` (empty grid) and unprocessed tail elements for others.
- **Ignoring in-place semantics in your own tests**: if you call `solve` twice on the same buffers, the second call is a second step. The judge restores the state before every timed call for this reason.

## Going further
Real training stacks fuse the optimizer step with gradient clipping and loss scaling, use "multi-tensor" kernels that update many parameter tensors in one launch to avoid launch overhead, keep `m` and `v` in lower precision (bf16/8-bit) to cut the 28 bytes, and shard the optimizer state across GPUs (ZeRO). The bandwidth-bound structure is the same for SGD with momentum, Lion or Adafactor. Related: [SAXPY](#/arena/saxpy), [Mean Squared Error](#/arena/mean-squared-error), [SwiGLU](#/arena/swiglu) (another fused elementwise kernel).
