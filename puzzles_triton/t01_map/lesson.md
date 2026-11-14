# Puzzle T01: Map

## What you will be able to do

Write a Triton kernel in which each program adds 10 to one block of an array.

## See it

A GPU runs many copies of one function at once. The function is called a **kernel**, and in [[Triton]] each copy is called a **program**. A program works on a **block** of neighbouring elements, not on one element.

```viz
{"type": "thread-grid", "title": "{blocks} programs, each with a block of {blockSize} elements", "threads": 16, "blockSize": 4, "values": [3, 8, 1, 6, 2, 9, 4, 7, 5, 0, 6, 2, 8, 1, 9, 4], "op": "x + 10", "controls": ["blockSize"]}
```

Select a [[lane]], or press Tab and use the arrow keys. The slider changes `BLOCK_SIZE`, and the same sixteen elements need a different number of programs.

## The idea

Each program needs to know which block it owns. The call `tl.program_id(0)` returns the program's number: 0 for the first program, 1 for the next.

A block of `BLOCK_SIZE` elements starts at `pid * BLOCK_SIZE`. The call `tl.arange(0, BLOCK_SIZE)` returns 0, 1, 2 and so on, one number for each [[lane]]. Add the start and the lane numbers and you have the **offsets**: `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`. For `pid` = 2 and `BLOCK_SIZE` = 4 they are 8, 9, 10 and 11.

A [[pointer]] plus the offsets gives the address of every element in the block. `tl.load` reads all of them at once, and `tl.store` writes all of them at once.

You write the code for one program. Triton turns it into code for many [[thread|threads]] and chooses them for you. The kernel contains no thread number.

Triton compiles a kernel the first time it is launched. Measured on the {{first_launch.machine.gpu}}, the first launch took {{first_launch.series.first_ms.value : 0}} ms and a later launch took {{first_launch.series.later_ms.value : 3}} ms. A compile error in your kernel therefore appears when the checker first launches it, and it is reported as a compile error.

## The code you need

A kernel is a Python function marked `@triton.jit`. Its tensor arguments arrive as pointers to their first element.

```python compile
@triton.jit
def add_ten_kernel(out_ptr, a_ptr, BLOCK_SIZE: tl.constexpr):
    # this body runs once in every program
    pass
```

`BLOCK_SIZE: tl.constexpr` is a [[constexpr]]. Its value is fixed when the kernel is compiled, and `tl.arange` needs it.

The launch gives the **grid**, the number of programs, in square brackets. The harness does this for you in this puzzle.

```python
add_ten_kernel[(4,)](out, a, BLOCK_SIZE=64)   # 4 programs, each with a block of 64 elements
```

- `tl.program_id(0)` is this program's number.
- `tl.arange(0, BLOCK_SIZE)` is the vector 0 to `BLOCK_SIZE - 1`. `BLOCK_SIZE` must be a power of 2.
- `x = tl.load(a_ptr + offsets)` returns one value `x` for each offset.
- `tl.store(out_ptr + offsets, values)` writes one value for each offset.
- `x + 10.0` adds 10 to every value of `x` at once.

## Your task

Fill in the body of `add_ten_kernel` so that `out[i] = a[i] + 10` for every `i`.

- The input `a` and the output `out` are float32 arrays of `n` elements.
- The harness launches `n // BLOCK_SIZE` programs. `n` is always a whole number of blocks, so no [[mask]] is needed yet.
- The tests use `n` = 64 with `BLOCK_SIZE` 64, `n` = 512 with 128, and `n` = 4096 with 256.
- A result counts as right when it is within 1e-5 of the expected value, absolute or relative.
- The checker puts a [[guard zone]] around the output and looks at it after your kernel ran. That is worth 30 of the 100 points.
- The checker reads your code. The kernel must be a `@triton.jit` function and no torch operation may compute the answer.
- Not checked in Triton: [[out of bounds]] reads and [[race condition|data races]]. A race shows up only as a wrong answer.

## Common mistakes

- **Forgetting the program number.** With `offsets = tl.arange(0, BLOCK_SIZE)` every program handles the first block. The checker said "384 of 512 values are wrong".
- **Leaving out `tl.constexpr`.** Without it Triton cannot compile `tl.arange`. The checker reported a compile error: "arange's arguments must be of type tl.constexpr".

:::details The same thing in CUDA
[CUDA Puzzle 01](#/puzzles/p01_map) writes the code for one [[thread]]. The thread number is one element.

```cuda compile
__global__ void add_ten(float* out, const float* a, int size) {
    int i = threadIdx.x;
    out[i] = a[i] + 10.0f;
}
```

In Triton the `offsets` hold the `i` of a whole block at once. By default Triton runs a program on {{first_launch.default_threads}} threads. In CUDA you choose the threads in the launch.
:::
