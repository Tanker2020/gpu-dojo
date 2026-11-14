Write a program that performs one **AdamW** optimizer step on a vector of `N` parameters.

Inputs are the gradient `grad`, and the three state arrays `param` (the weights), `m` (first moment) and `v` (second moment), which are **updated in place**. The scalars are the step number `step` (1-based), the learning rate `lr`, the decay rates `beta1` and `beta2`, `eps` and the weight decay `wd`. For every element:

`m ← beta1 · m + (1 − beta1) · grad`
`v ← beta2 · v + (1 − beta2) · grad²`
`mhat = m / (1 − beta1^step)`, `vhat = v / (1 − beta2^step)` (computed from the NEW `m` and `v`)
`param ← param − lr · ( mhat / (√vhat + eps) + wd · param )`

where the `param` in the last line is the value from before this update (decoupled weight decay, as in AdamW). Optimizer steps are memory-bound: every element touches four arrays and writes three, and a training run does this for billions of parameters thousands of times, so a fused single pass over the data is the whole point. `grad` must not be modified. Results are compared with a double-precision reference (absolute tolerance `1e-6` + relative `1e-5` for `param`, similar for `m` and `v`).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `param`, `m` and `v` are read and written in place; `grad` is read only. The four arrays never alias each other.
- `step ≥ 1`. The bias corrections `1 - beta^step` are computed once per call; computing them per element with `powf` gives the right answer slowly.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 100,000,000; 1 ≤ step ≤ 1,000,000
- 0 ≤ lr ≤ 1; 0 ≤ beta1 < 1; 0 ≤ beta2 < 1; 0 ≤ eps ≤ 1; 0 ≤ wd ≤ 1; if eps = 0 then every gradient in the call is non-zero or its v is positive
- -1.0 ≤ grad, param ≤ 1.0; |m| ≤ 0.1; 0 ≤ v ≤ 0.01
- Performance is measured with N = 16,777,216 (step 1000) and with N = 24,000,001 (step 1)
