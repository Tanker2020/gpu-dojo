# Puzzle T10: Dot on a tile

## What you will be able to do

Multiply two small matrices with one `tl.dot`, and choose the precision that keeps the answer inside a tight tolerance.

## See it

A **matrix multiply** computes C = A @ B. Each entry of C is the [[dot product]] of a row of A and a column of B.

A **tile** is a small piece of a matrix. Here A and B are 64 x 64, and one [[program]] computes the whole [[tile]] of C.

```viz
{"type": "step-kernel", "title": "A 2 x 2 sketch (masks omitted)", "code": {"triton": "rows = tl.arange(0, BLOCK_M)\ncols = tl.arange(0, BLOCK_N)\nks = tl.arange(0, BLOCK_K)\na = tl.load(a_ptr + rows[:, None] * K + ks[None, :])\nb = tl.load(b_ptr + ks[:, None] * N + cols[None, :])\nacc = tl.dot(a, b, input_precision=\"ieee\")\ntl.store(out_ptr + rows[:, None] * N + cols[None, :], acc)"}, "state": {"a": [[1, 2], [3, 4]], "b": [[5, 6], [7, 8]], "c": [[null, null], [null, null]], "out": [[null, null], [null, null]]}, "steps": [{"line": 4, "who": "{group} 0", "note": "The program loads its whole A tile.", "read": ["a[0][0]", "a[0][1]", "a[1][0]", "a[1][1]"]}, {"line": 5, "who": "{group} 0", "note": "It loads its whole B tile.", "read": ["b[0][0]", "b[0][1]", "b[1][0]", "b[1][1]"]}, {"line": 6, "who": "{group} 0", "note": "tl.dot multiplies the pairs and adds along K: 1 x 5 + 2 x 7 = 19, and so on.", "set": {"c[0][0]": 19, "c[0][1]": 22, "c[1][0]": 43, "c[1][1]": 50}}, {"line": 7, "who": "{group} 0", "note": "The program stores the tile.", "set": {"out[0][0]": 19, "out[0][1]": 22, "out[1][0]": 43, "out[1][1]": 50}}]}
```

The picture is 2 x 2; `tl.dot` needs K at least 8. The chart compares two errors against the same float64 product:

```viz
{"type": "chart-measured", "title": "Largest absolute error at 64 x 64 x 64", "data": "accuracy", "series": ["tf32_64_64_64", "ieee_64_64_64"], "relativeTo": "ieee_64_64_64"}
```

`tl.dot`'s default [[precision]] for float32 inputs is off by {{accuracy.series.tf32_64_64_64.value : 4}}. `input_precision="ieee"` is off by {{accuracy.series.ieee_64_64_64.value : 6}}, {{accuracy.series.tf32_64_64_64.value / accuracy.series.ieee_64_64_64.value : 0}} times smaller.

## The idea

`tl.dot` takes two 2D [[block|blocks]] and returns their product. Its default float32 path uses the [[tensor core|tensor cores]] and the **TF32** format.

TF32 keeps 19 bits: 1 sign, 8 exponent and a 10-bit **mantissa** (the significant digits). Float32 keeps 23 [[mantissa]] bits, so TF32 rounds the inputs before it multiplies.

**Precision** is how many digits a number keeps, so how much rounding error it can make. With `input_precision="ieee"`, `tl.dot` uses ordinary float32 multiply-adds on the CUDA cores instead: slower, but exact.

You can also write the rule out with [[broadcasting]]: `tl.sum(a[:, :, None] * b[None, :, :], axis=1)`. The first block is (M, K), the second (K, N), and axis 1 is K.

Measured on the {{times.machine.gpu}}, all three medians were {{times.series.ms_ieee.value : 4}} ms; rounds ran {{times.series.ms_sum.min : 4}} to {{times.series.ms_tf32.max : 4}} ms:

```viz
{"type": "chart-measured", "title": "One 64 x 64 x 64 tile, three ways", "data": "times", "series": ["ms_tf32", "ms_ieee", "ms_sum"], "relativeTo": "ms_ieee"}
```

The timings overlap; the error decides. This puzzle scores no perf points.

## The code you need

```python compile
@triton.jit
def tile_dot_kernel(out_ptr, a_ptr, b_ptr, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    # 1. rows = pid * BLOCK_M + tl.arange(0, BLOCK_M); cols and ks are the other two sides
    # 2. a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=..., other=0.0)
    # 3. b = tl.load(b_ptr + ks[:, None] * N + cols[None, :], mask=..., other=0.0)
    # 4. acc = tl.dot(a, b, input_precision="ieee")
    # 5. tl.store(out_ptr + rows[:, None] * N + cols[None, :], acc, mask=...)
    pass
```

- `tl.arange(0, BLOCK)` numbers the [[lane|lanes]] of one block side. `rows[:, None]` makes a column and `cols[None, :]` a row, so the two axes give every offset of the tile.
- `tl.dot` needs M and N at least 1, and K at least 8. `tl.arange` needs a power-of-two length, so `triton.next_power_of_2` gives each block side.
- `other=0.0` fills masked lanes, so padding adds nothing.
- The store needs a [[mask]].
- **Row-major** means element (r, c) sits at `r * C + c`: C is K for A, and N for B and `out`.

## Your task

Write `tile_dot_kernel` and `tile_dot(out, a, b, M, N, K)` for `out = a @ b`, with one program. `out` is preallocated: write into it and return nothing.

- `a` is M x K, `b` is K x N and `out` is M x N, all float32 and row-major. M, N and K are at most 64.
- The tests use M×N×K = 16×16×16, 32×16×64, 64×32×16, 20×24×17, 1×32×16, 32×1×16 and 64×64×64. The last is timed.
- Tolerance: atol 1.2e-5 (the allowed absolute error), rtol 0 (no relative allowance); the `ieee` run's largest error was {{accuracy.series.ieee_64_64_64.value : 6}}.
- Rules: every `tl.load` and `tl.store` needs a mask, every masked load needs `other=`, every `tl.dot` passes `input_precision="ieee"`, and no torch operation may compute the answer. Call `tl.program_id(0)` even though the [[grid]] is `(1,)`.
- The memory check cannot detect these, so a bug there may pass silently. It cannot see reads [[out of bounds|out-of-bounds]], small overruns inside the allocator's block, writes beyond the [[guard zone]], or [[race condition|data races]].

## Common mistakes

- **`tl.dot` without `input_precision="ieee"`** takes the [[TF32]] path. The checker said "out: 255 of 256 values are wrong (max error 0.00323844). First: out[0][0] expected 0.436401 but got 0.436032".
- **Multiplying the result by 1.0001.** This shows how tight the tolerance is: the checker said "out: 236 of 256 values are wrong (max error 0.000385761). First: out[0][0] expected 0.436401 but got 0.436445".
- **No [[mask]] on the store** wrote about 296 elements past `out` on 20 x 24 x 17. The checker said "out: 40 of 480 values are wrong (max error 3.26406). First: out[2][0] expected 0.912454 but got 0".

:::details The same thing in CUDA
[CUDA Puzzle 15](#/puzzles/p15_matmul_naive) computes the same product with one [[thread]] per entry of C. [CUDA Puzzle 10](#/puzzles/p10_dot_product) does a vector dot product with a [[tree reduction]].

```cuda compile
__global__ void matmul_naive(float* C, const float* A, const float* B, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}
```

The CUDA [[kernel]] keeps full float32 [[precision]]: each `acc +=` is a float32 multiply-add with no TF32 default. A Triton `tl.dot` is different: its default float32 path is TF32 on the tensor cores. `input_precision="ieee"` computes with float32 multiply-adds on the CUDA cores instead.
:::
