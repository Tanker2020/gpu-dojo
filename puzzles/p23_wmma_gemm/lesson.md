# Puzzle 23: Tensor Core GEMM

## What you will be able to do

Multiply two half-precision matrices on the tensor cores with the WMMA calls, and say what the tests do and do not check.

## See it

A **tensor core** multiplies two small matrices and adds a third in one instruction: `D = A * B + C`. The third matrix is the **accumulator**, which collects the running sum. With the WMMA calls the matrices are 16 x 16, and all 32 [[lane|lanes]] of a [[warp]] issue the instruction together.

The warp holds each 16 x 16 [[tile]] in its [[register|registers]], spread over the lanes. This piece is a **fragment**. You never index into it, because which lane holds which element is not part of the CUDA specification. The picture shows what one GPU did.

```viz
{"type": "fragment-layout", "title": "Which lane holds which element of a fragment", "data": "layout", "matrix": "acc", "controls": ["matrix"]}
```

Step through the lanes. Each holds 8 elements of the accumulator. Here lanes 4g to 4g + 3 share rows g and g + 8 of matrix_a and the accumulator, and columns g and g + 8 of matrix_b.

## The idea

The inputs are in **half precision**: 16 bits, about three decimal digits, largest value 65504. The accumulator is a 32-bit float.

The checker rounds the inputs to half first, computes the expected result from the rounded values in double precision, and allows an error of 0.05 plus 0.01 times the value. Measured on the {{precision.machine.gpu}} for 2048 x 2048 x 2048, with results of root-mean-square {{precision.result_rms : 1}}:

- A float accumulator: error at most {{precision.series.wmma_float_acc.max : 5}}, on average {{precision.series.wmma_float_acc.mean / precision.series.scalar_float.mean : 1}} times that of a scalar float loop.
- A half accumulator: error at most {{precision.series.wmma_half_acc.max : 3}}, on average {{precision.series.wmma_half_acc.mean / precision.series.wmma_float_acc.mean : 0}} times that of the float accumulator.

A warp owns one 16 x 16 tile of C. It walks along K in steps of 16, loads a tile of A and one of B, and calls `mma_sync` to add their product to the accumulator.

A [[block]] has 128 [[thread|threads]]: 4 warps in a 2 x 2 arrangement, covering a 32 x 32 piece of C. When `M` or `N` is not a multiple of 32, some warps own a tile completely outside C. They must do nothing.

```viz
{"type": "chart-measured", "title": "Time of a 2048 x 2048 x 2048 multiply", "data": "times", "relativeTo": "wmma"}
```

The reference [[kernel]] reached {{times.series.wmma.tflops : 1}} TFLOP/s, against {{times.series.naive.tflops : 1}} for scalar multiply-adds. It loads every fragment from [[global memory]]. `cublasGemmEx` from the CUDA toolkit reached {{times.series.cublas.tflops : 0}}, {{times.series.wmma.value / times.series.cublas.value : 1}} times faster.

## The code you need

```cuda compile
#include <mma.h>
using namespace nvcuda;
__global__ void skeleton(const __half* A, const __half* B, float* C, int M, int N, int K) {
    int warp = threadIdx.x / 32;
    int row0 = (blockIdx.y * 2 + warp / 2) * 16;     // first row of this warp's tile of C
    int col0 = (blockIdx.x * 2 + warp % 2) * 16;     // first column
    // 1. if (row0 >= M || col0 >= N) return;   (the whole warp leaves together)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    // 2. for k0 = 0, 16, 32 ... below K:
    //      wmma::load_matrix_sync(a, A + row0 * K + k0, K)
    //      wmma::load_matrix_sync(b, B + k0 * N + col0, N)
    //      wmma::mma_sync(acc, a, b, acc)
    // 3. wmma::store_matrix_sync(C + row0 * N + col0, acc, N, wmma::mem_row_major)
}
```

`ldm` is the **leading dimension**: the distance in elements between two rows of the whole matrix in memory. It is not 16. All 32 lanes must make each call.

## Your task

Implement `wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K)`: `C = A * B`. `A` is M x K and `B` is K x N, both half; `C` is M x N, float; all row-major. `M`, `N` and `K` are multiples of 16.

- The launch has 128 threads per block and `(ceil(N / 32), ceil(M / 32))` blocks. Your source must use `mma_sync`.
- The inputs are random numbers from -1 to 1, rounded to half.
- Tests: 16 x 16 x 16 (20 points), M 48, N 80, K 32 (40; some warps lie outside C), 256 cubed (20) and 2048 cubed (20; also timed).
- [[compute-sanitizer]] runs the memory check. A clean report is worth 20 of 100 points.
- Gold is within 15 percent of the reference.

## Common mistakes

- **Warps outside C do not return.** Their store writes [[out of bounds]]: "Out-of-bounds write! Something wrote after the end of `C`". The memory check reports "Invalid __global__ write of size 8 bytes".
- **Wrong arguments, no error.** Declaring `matrix_b` as `col_major` gives "C[0][1] expected -0.610307 but got 0.615016". A leading dimension of `N` for A passes the square tests and fails the third: "C[1][0] expected 1.18035 but got 0.408939".
- **A half accumulator.** It passed {{checks.rows.half_acc.tests_passed : 0}} of {{checks.rows.half_acc.tests_total : 0}} tests and failed only the 2048 one.

:::details Going deeper
Rounding the inputs to half costs more than any accumulation: the result differed from the sum of the unrounded inputs by up to {{precision.series.wmma_vs_unrounded_inputs.max : 3}}.

Everything above about layout and precision was run on the {{layout.machine.gpu}} with nvcc {{layout.machine.nvcc}}. Another GPU or CUDA version may lay the fragments out differently.

Faster kernels stage tiles in [[shared memory]] (puzzle 16) and reuse them across several warps.
:::
