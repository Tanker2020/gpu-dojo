Write a program that computes the **cross-entropy loss of a linear classifier** without ever storing the full matrix of scores.

`X` is an `N × D` matrix of activations (one row per token), `W` is a `C × D` matrix of classifier weights (one row per class, for example one per word of a vocabulary), and `labels` holds the correct class `labels[i]` ∈ [0, C) of every row. All matrices are row-major (element `(i, d)` of `X` is `X[i * D + d]`, element `(c, d)` of `W` is `W[c * D + d]`). The **logits** are `z[i][c] = Σ over d of X[i][d] * W[c][d]` (that is `Z = X · Wᵀ`), and the loss is the mean over rows of the softmax cross-entropy:

`loss = (1/N) · Σ over i of ( log(Σ over c of exp(z[i][c])) − z[i][labels[i]] )`

Write the single float `loss` to `loss[0]`. There is no `ignore_index`: every label is a valid class. The loss is compared with a double-precision reference with an absolute tolerance of `2e-3` plus a relative tolerance of `2e-4`.

This is the output layer of every language model, and it is the place where training runs out of memory first: with 32,768 tokens and a vocabulary of 131,072 classes, the logits matrix `Z` is 4.3 billion floats, **17 GB**, more than this GPU has (16 GB). Even when it fits, writing it and reading it back costs more memory traffic than the matrix multiplication's own inputs. Fused implementations compute the logits tile by tile and reduce each tile into per-row statistics immediately. The numerically sound way is the *online softmax* (a running maximum and a rescaled running sum), because the logits in the tests reach several hundred and `exp(100)` is already `inf` in float.

**About the memory rule.** The judge does not count your allocations; the rule is enforced by physics. The largest test (`N = 32,768`, `C = 131,072`) would need 17.2 GB of logits, which cannot be allocated on this GPU, and a solution that tries gets a failed `cudaMalloc` and with it a Runtime Error or Wrong Answer. Working in chunks (a few hundred rows of logits at a time) is allowed and works, it is just slower than not materializing anything; the editorial measures how much.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `X`, `W` and `labels` must not be modified. `loss` is a device pointer to one float; you must write it (it is uninitialized when `solve` is called).
- Use ordinary FP32 arithmetic (no TF32, no half).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned; rows of `X` and `W` are 16-byte aligned only when `D` is a multiple of 4.
- The result must not depend on the order of floating-point additions beyond the tolerance (atomic float additions are fine).

## Constraints
- 1 ≤ N ≤ 65,536; 1 ≤ D ≤ 4,096; 1 ≤ C ≤ 200,000
- 0 ≤ labels[i] < C; the tests include labels at class 0 and at class C - 1, and C = 1
- Logits reach magnitudes of several hundred in the tests (`|z| < 1000`)
- Performance is measured with N = 8,192, D = 128, C = 32,768 and with N = 2,048, D = 1,024, C = 16,384
