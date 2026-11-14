# Puzzle T02: Zip

## What you will be able to do

Write a Triton kernel and its launch for two input arrays, and say why such a kernel is limited by memory and not by arithmetic.

## See it

A **zip** [[kernel]] combines two arrays element by element: `out[i] = a[i] + b[i]`. A [[program]] loads one [[block]] of `a`, the block of `b` at the same place, and stores one block of `out`.

```viz
{"type": "step-kernel", "title": "Program 1 of 3 adds its block of four elements", "code": {"triton": "pid = tl.program_id(0)\noffsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\na = tl.load(a_ptr + offsets)\nb = tl.load(b_ptr + offsets)\ntl.store(out_ptr + offsets, a + b)"},
 "state": {"pid": null, "offsets": [null, null, null, null], "a_ptr": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], "b_ptr": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120], "a": [null, null, null, null], "b": [null, null, null, null], "out_ptr": [null, null, null, null, null, null, null, null, null, null, null, null]},
 "steps": [{"line": 1, "who": "program 1", "note": "this program asks for its number.", "set": {"pid": 1}},
           {"line": 2, "who": "program 1", "note": "1 * 4 + 0, 1, 2, 3 are the element numbers of its block.", "set": {"offsets[0]": 4, "offsets[1]": 5, "offsets[2]": 6, "offsets[3]": 7}},
           {"line": 3, "who": "program 1", "note": "one load reads a[4] to a[7].", "set": {"a[0]": 5, "a[1]": 9, "a[2]": 2, "a[3]": 6}, "read": ["a_ptr[4]", "a_ptr[5]", "a_ptr[6]", "a_ptr[7]"]},
           {"line": 4, "who": "program 1", "note": "the same offsets read b[4] to b[7].", "set": {"b[0]": 50, "b[1]": 60, "b[2]": 70, "b[3]": 80}, "read": ["b_ptr[4]", "b_ptr[5]", "b_ptr[6]", "b_ptr[7]"]},
           {"line": 5, "who": "program 1", "note": "the same offsets write out[4] to out[7].", "set": {"out_ptr[4]": 55, "out_ptr[5]": 69, "out_ptr[6]": 72, "out_ptr[7]": 86}}]}
```

The same `offsets` address `a`, `b` and `out`, because the three arrays have the same shape.

## The idea

`a_ptr` is the address of `a[0]`. The expression `a_ptr + offsets` is the address of every element of the block.

This time you also write the launch. A Python function calls `kernel[grid](...)`. The **grid** is the number of programs. With `BLOCK_SIZE` elements per program, `n` elements need `n // BLOCK_SIZE` programs. The operator `//` divides and drops the remainder, and in this puzzle there is none.

Choose `BLOCK_SIZE` with care: 1024 is a good value here. A program for each element wastes the GPU. Measured on the {{blocks.machine.gpu}} over {{blocks.n / 1000000 : 0}} million elements, `BLOCK_SIZE` 1 took {{blocks.series.b1.value : 1}} ms and `BLOCK_SIZE` 1024 took {{blocks.series.b1024.value : 2}} ms.

```viz
{"type": "chart-measured", "title": "The same addition with different block sizes", "data": "blocks", "relativeTo": "b1024"}
```

A zip kernel is **memory-bound**: its speed depends on how fast data moves, not on arithmetic. One program reads two blocks and writes one, and adds once per element. Test it by adding arithmetic to every element.

```viz
{"type": "chart-measured", "title": "Adding two arrays, with extra arithmetic on every element", "data": "zip", "relativeTo": "f0"}
```

The plain addition moved {{zip.series.f0.gbs : 0}} GB/s. Adding 256 multiply-adds left the time at {{zip.series.f256.value / zip.series.f0.value : 2}} times the plain addition. Only 1024 extra multiply-adds made the kernel slower.

## The code you need

Nothing is new inside the kernel. Two things are new around it: a third pointer, and the launch.

```python compile
@triton.jit
def vector_add_kernel(out_ptr, a_ptr, b_ptr, BLOCK_SIZE: tl.constexpr):
    pass


def vector_add(out, a, b, n):
    BLOCK_SIZE = 1024
    # choose the grid, then launch
```

- The output pointer comes first. This course always does that.
- Tensors are passed to the kernel as they are: `vector_add_kernel[grid](out, a, b, BLOCK_SIZE=BLOCK_SIZE)`.
- The grid is a tuple. A tuple with one number needs a comma: `(4,)` is a tuple, `(4)` is only the number 4.
- `BLOCK_SIZE` must be a power of 2, because `tl.arange` needs one.

## Your task

Write `vector_add_kernel` and `vector_add(out, a, b, n)` so that `out[i] = a[i] + b[i]` for every `i`.

- The arrays `a`, `b` and `out` are float32 with `n` elements. The harness calls `vector_add`.
- `n` is 4096, 1048576 or {{zip.n : 0}}, always a multiple of 4096. No [[mask]] is needed yet.
- The third test is timed. Your time is compared with the reference solution on the same GPU. Within 1.15 times the reference is gold. Perf is worth 30 of the 100 points.
- The checker looks at a [[guard zone]] around the output. It is not the same as the glossary's guard. That is worth 20 points.
- The launch function must not compute with torch. The kernel must be `@triton.jit`.
- Not checked in Triton: [[out of bounds]] reads, because a read leaves no trace in memory, and [[race condition|data races]], because no tool finds them.

## Common mistakes

- **Reading `b` at the wrong place.** With `tl.arange(0, BLOCK_SIZE)` and no program number, only the first block is right. The checker said "3058 of 4096 values are wrong".
- **One program too many.** A grid of `n // BLOCK_SIZE + 1` starts a program past the end. Its writes land in the guard zone, and the checker said "Out-of-bounds write!".
- **A `BLOCK_SIZE` that is not a power of 2.** Triton reported "arange's range must be a power of 2".

:::details The same thing in CUDA
[CUDA Puzzle 02](#/puzzles/p02_zip) launches one block of [[thread|threads]], and each thread adds one pair.

```cuda compile
__global__ void vector_add(float* out, const float* a, const float* b, int size) {
    int i = threadIdx.x;
    out[i] = a[i] + b[i];
}
```

In CUDA you pick the number of threads in the launch. In Triton you pick `BLOCK_SIZE` and the grid, and Triton picks the [[thread|threads]].
:::
