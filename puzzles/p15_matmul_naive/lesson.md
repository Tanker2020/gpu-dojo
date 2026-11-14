# Puzzle 15: Naive Matrix Multiply

## What you will be able to do

Write the simplest matrix multiply, with one thread for each number of the result, and say what limits it, using measured numbers.

## See it

A [[matrix multiply]] computes C = A × B. A has M rows and K columns, B has K rows and N columns, and C has M rows and N columns. Each number of C is the [[dot product]] of a row of A and a column of B.

No number of C depends on another number of C. So each [[thread]] computes one number of C. The threads form a 2D [[grid]] of [[block|blocks]].

```viz
{"type": "step-kernel", "title": "One thread computes C[1][0] of a 2 x 3 times 3 x 2 product", "code": {"cuda": "int col = blockIdx.x * blockDim.x + threadIdx.x;\nint row = blockIdx.y * blockDim.y + threadIdx.y;\nfloat acc = 0.0f;\nfor (int k = 0; k < K; ++k)\n    acc += A[row * K + k] * B[k * N + col];\nC[row * N + col] = acc;"},
 "state": {"A": [[1, 2, 3], [4, 5, 6]], "B": [[7, 8], [9, 10], [11, 12]], "acc": null, "C": [[null, null], [null, null]]},
 "steps": [
  {"line": 2, "who": "the thread with row 1 and col 0", "note": "This thread works on C[1][0]. Here M = 2, N = 2 and K = 3."},
  {"line": 3, "who": "the thread with row 1 and col 0", "note": "The running sum starts at 0. It lives in a register.", "set": {"acc": 0}},
  {"line": 5, "who": "the thread with row 1 and col 0", "note": "k = 0. A[row * K + k] is A[3], which is A[1][0] = 4. B[k * N + col] is B[0], which is B[0][0] = 7. acc = 0 + 4 * 7 = 28.", "set": {"acc": 28}, "read": ["A[1][0]", "B[0][0]"]},
  {"line": 5, "who": "the thread with row 1 and col 0", "note": "k = 1. The index in A grew by 1, to A[4] = 5. The index in B grew by N = 2, to B[2] = 9. acc = 28 + 5 * 9 = 73.", "set": {"acc": 73}, "read": ["A[1][1]", "B[1][0]"]},
  {"line": 5, "who": "the thread with row 1 and col 0", "note": "k = 2. A[5] = 6 and B[4] = 11. acc = 73 + 6 * 11 = 139.", "set": {"acc": 139}, "read": ["A[1][2]", "B[2][0]"]},
  {"line": 6, "who": "the thread with row 1 and col 0", "note": "The thread stores its sum once, at C[row * N + col] = C[2], which is C[1][0].", "set": {"C[1][0]": 139}}
 ]}
```

Step through it. The matrices are stored row by row in flat arrays. When `k` grows by 1, the index in A grows by 1, but the index in B jumps by `N`, a whole row.

## The idea

Each thread does `K` multiply-adds and `2 * K` loads. For 1024 × 1024 × 1024, all threads together load {{traffic.bytes / 4000000000 : 1}} billion numbers, which is {{traffic.bytes / 1000000000 : 1}} GB.

If every load came from [[global memory]] at the memory's theoretical peak of {{device.peak_gbs : 0}} GB/s, that would take {{traffic.ms_at_peak : 1}} ms. This is computed, not measured. Measured on the {{times.machine.gpu}}, the [[kernel]] took {{times.series.1024.value : 2}} ms.

So most loads never reached global memory. The profiler says the [[L1 cache]] already held {{profile.rows.naive_1024.l1_hit_pct : 0}} percent of the requested data. The kernel did {{times.series.1024.gflops : 0}} GFLOP/s, that is billion floating-point operations per second. The profiler did not split the other {{100 - profile.rows.naive_1024.l1_hit_pct : 0}} percent between the [[L2 cache]] and memory.

What the kernel does issue is {{profile.rows.naive_1024.global_ld_instructions / 1000000 : 1}} million load instructions. Puzzle 16 cuts that number.

**Why x is the column:** the 32 threads of a [[warp]] have consecutive `threadIdx.x`. If x is the column, they read neighbouring numbers of B and write neighbouring numbers of C, which is [[coalesced]].

```viz
{"type": "chart-measured", "title": "The same kernel with x as the column and x as the row (1024 cubed)", "data": "xrow", "relativeTo": "x_col"}
```

With x as the row, the kernel took {{xrow.series.x_row.value / xrow.series.x_col.value : 1}} times as long.

## The code you need

```cuda compile
__global__ void skeleton(float* C, const float* A, const float* B, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // x is the column
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // y is the row
    // if (row < M && col < N):
    //     float acc = 0.0f, then for each k < K: acc += A[row * K + k] * B[k * N + col]
    //     C[row * N + col] = acc          (one store, after the loop)
}
```

`K` is the length of a row of A and the height of B. A row of B and a row of C each have `N` numbers. Keep `acc` in a [[register]] and store once, because storing inside the loop would be `K` stores.

## Your task

Implement `matmul_naive(float* C, const float* A, const float* B, int M, int N, int K)`.

- All matrices are row-major `float`s: A is M × K, B is K × N and C is M × N.
- The launch is `dim3 block(16, 16)` and `dim3 grid(ceil(N / 16), ceil(M / 16))`. The grid is rounded up, so threads past the edge of C must do nothing. This kernel has no [[barrier]], so an `if` around the work is fine.
- The inputs are random numbers from -1 to 1. Sums in another order differ in the last bits, so the checker allows `atol` 1e-3 and `rtol` 1e-4.
- Tests: M, N, K = 2, 2, 2 (20 points); 17, 33, 9 (35); 40, 24, 50 (25); and 256, 256, 256 (20).
- The checker also runs the memory check of [[compute-sanitizer]]. A clean report is worth 30 of the 100 points, once all tests pass.

## Common mistakes

- **Mixing up rows and columns:** With x as the row, the test 17, 33, 9 fails: "C[0][32] expected 0.253094 but got -2.87352e-16". The harness says this tiny number is its fill pattern for memory that was never written, so no thread wrote that place. The 2, 2, 2 and 256, 256, 256 tests still pass, because their matrices are square.
- **A wrong stride:** `B[k * M + col]` or `A[row * N + k]` also passes both square tests. The two odd-shaped tests fail, and the memory check reports "Invalid __global__ read of size 4 bytes".
- **No guard:** threads past the edge write [[out of bounds]]. The 2, 2, 2 test fails: "Out-of-bounds write! Something wrote after the end of `C`".

:::details Going deeper
Libraries such as cuBLAS and CUTLASS add more levels of [[tile|tiling]], keep small blocks of results in registers and use tensor cores. They are far faster than this kernel on large matrices.

The roofline model compares a kernel's speed with two limits: peak arithmetic, and peak memory speed times the work done per byte. This kernel's loads are mostly served by the cache, so the memory limit above does not apply.
:::
