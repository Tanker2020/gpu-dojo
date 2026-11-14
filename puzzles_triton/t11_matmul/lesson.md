# Puzzle T11: Tiled matmul

## What you will be able to do

Multiply two matrices with a 2D grid, each program owning a tile of C and looping along K with `tl.dot`.

## See it

A **tile** is a small piece of a matrix. Each [[program]] owns one [[tile]] of C and walks along K tile by tile.

The picture counts [[cache hit|hits]] and [[cache miss|misses]]; they are simulated.

```viz
{"type": "tile-walk", "title": "Naive and tiled matrix multiply, from a simulated cache", "n": 8, "tile": 4, "line": 4, "cacheLines": [2, 4, 8, 16, 32], "defaultLines": 4}
```

## The idea

The [[grid]] gives each program its tile: `tl.program_id(0)` picks the row tile, `tl.program_id(1)` the column tile.

Each program keeps a `BLOCK_M x BLOCK_N` [[accumulator]] in [[register|registers]]. It walks along K in `BLOCK_K` steps: load a tile of A and one of B, then add `tl.dot(a, b)`.

The edges are not whole [[tile|tiles]]. Both loads take a 2D [[mask]] and `other=0.0`, so a missing element adds 0; the store takes its own M x N mask.

The six **strides** are arguments: `stride_am` is the distance between two rows of A, `stride_ak` between two columns. The launch passes all six from `.stride(0)` and `.stride(1)`, so a transposed matrix works.

Measured on the {{times.machine.gpu}}, the 1024 x 1024 x 1024 multiply took:

```viz
{"type": "chart-measured", "title": "One 1024 x 1024 x 1024 multiply", "data": "times", "series": ["torch_ms", "triton_ms", "naive_ms"], "relativeTo": "triton_ms"}
```

`torch.matmul` with [[TF32]] off took {{times.series.torch_ms.value : 4}} ms and the Triton reference {{times.series.triton_ms.value : 4}} ms. The naive [[kernel]] took {{times.series.naive_ms.value : 4}} ms with 16 x 64 x 16 tiles, {{times.series.naive_ms.value / times.series.triton_ms.value : 2}} times the Triton reference.

## The code you need

```python compile
@triton.jit
def matmul_tiled_kernel(c_ptr, a_ptr, b_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)                  # the row tiles
    pid_n = tl.program_id(1)                  # the column tiles
    # 1. rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M); rn and rk are the other two sides
    # 2. acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # 3. for k in range(0, tl.cdiv(K, BLOCK_K)):
    #        kk = k * BLOCK_K + rk
    #        a = tl.load(a_ptr + rm[:, None] * stride_am + kk[None, :] * stride_ak,
    #                    mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
    #        b = tl.load(b_ptr + kk[:, None] * stride_bk + rn[None, :] * stride_bn,
    #                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
    #        acc += tl.dot(a, b, input_precision="ieee")
    # 4. tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc,
    #             mask=(rm[:, None] < M) & (rn[None, :] < N))
    pass


# the launch: matmul_tiled_kernel[grid](out, a, b, M, N, K, a.stride(0), a.stride(1),
#     b.stride(0), b.stride(1), out.stride(0), out.stride(1), BLOCK_M=..., ...)
```

- `rm[:, None]` is a column of rows and `rn[None, :]` a row of columns. `rm[:, None] * stride_am` moves down A, `rn[None, :] * stride_cn` across C.
- `kk = k * BLOCK_K + rk` is the K vector for step k. A's mask uses `kk[None, :]` (K is its second axis) and B's uses `kk[:, None]` (its first).
- `tl.cdiv(K, BLOCK_K)` rounds the loop up; the last step's mask gives its missing entries 0.
- `acc` starts as zeros shaped like the C tile.
- `tl.dot` needs M, N at least 1 and K at least 8; the masks handle the edges.
- The store [[mask]] is `(rm[:, None] < M) & (rn[None, :] < N)`, so a tile past the end writes nothing.

## Your task

Write `matmul_tiled_kernel` and `matmul_tiled(out, a, b, M, N, K)` for `out = a @ b`.

- `a` is M x K, `b` is K x N and `out` is M x N, all float32, row-major and 2D. Pass the six [[stride|strides]].
- Tests use M×N×K = 1×1×1, 3×5×7, 1×129×65, 129×1×65, 100×70×50, 64×64×33 and 300×500×65.
- One test uses transposed views of `a` and `b`; another a column slice for `out`.
- The 1024 x 1024 x 1024 test is timed. Tolerance atol 3.3e-4, rtol 0; the reference kernel's largest error was {{accuracy.series.ieee_max.value : 5}}.
- Tests are 50 points, memory 20 and perf 30. Every load and store needs a mask, every masked load `other=`, and every `tl.dot` passes `input_precision="ieee"` for full float32. Start from 128 x 128 tiles with `BLOCK_K=32`, 8 [[warp|warps]] and 3 stages.
- The launch only computes the [[grid]] and passes strides; torch arithmetic fails. Import `triton`, `torch` and `math`.
- The memory check cannot detect these, so a bug may pass. It cannot see reads [[out of bounds|out-of-bounds]], small overruns, writes beyond the [[guard zone]], or [[race condition|data races]].

## Common mistakes

- **The wrong row stride for A** uses `rm * N` instead of `rm * stride_am`. The checker said "C: 10 of 15 values are wrong (max error 1.97073). First: C[1][0] expected -0.342987 but got -0.852145".
- **Stopping before the partial K step**: `range(0, K // BLOCK_K)` drops the last step when K is not a multiple of `BLOCK_K`. The checker said "C: 1 of 1 values are wrong (max error 0.742643). First: C[0] expected -0.742643 but got 0".
- **No mask on the store on a 1 x 1 output: both strides are 1.** The 128 x 128 tile covers 255 addresses and about 254 land past the buffer, damaging a [[guard zone]]. The checker reported "Memory check (partial): 9 guard zone(s) damaged".

:::details The same thing in CUDA
[CUDA Puzzle 16](#/puzzles/p16_matmul_tiled) stages tiles of A and B in [[shared memory]] with two [[barrier|barriers]] per K step.

```cuda compile
__global__ void matmul_tiled(float* C, const float* A, const float* B, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        // As[ty][tx] = A element, Bs[ty][tx] = B element, 0.0f outside the matrix
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
}
```

The CUDA [[kernel]] declares the two tile arrays, loads one element per [[thread]] and waits at each barrier. Triton has no `__shared__` declaration: the compiler stages the tiles of `tl.dot` in [[shared memory]] itself. You write the masks and the strides.
:::
