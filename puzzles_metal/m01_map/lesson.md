# Puzzle M01: Map

## What you will be able to do

Write a Metal kernel in which every thread adds 10 to one element of an array.

## See it

A GPU runs many copies of one function. Each copy is a [[thread]]. Metal gives every thread a number, and the thread uses that number to choose its element.

```viz
{"type": "thread-grid", "title": "{elements} elements in threadgroups of {blockSize} threads", "threads": 16, "blockSize": 4, "values": [3, 8, 1, 6, 2, 9, 4, 7, 5, 0, 6, 2, 8, 1, 9, 4], "op": "x + 10", "controls": ["blockSize"]}
```

Move the slider. The work does not change; the launch groups the same threads in a different way.

## The idea

A Metal compute function is a [[kernel]]. It is marked with `kernel void` and it runs once for every thread in a [[grid]]. The [[grid]] is the collection of threads in one launch.

The [[thread]] number arrives as an argument. Declare it as `uint i` followed by the attribute `thread_position_in_grid` in double brackets. For a one-dimensional launch, `i` is 0 for the first thread, 1 for the next, and so on.

The arrays arrive as **buffers**. A `device float*` argument points at a buffer on the GPU.

The attribute in double brackets that contains `buffer(0)` says which argument slot the buffer uses. The number inside the brackets matches the order of the buffers in the launch.

A **threadgroup** is a small set of threads that the GPU schedules together. You do not need it in this puzzle. This harness passes a threadgroup size of 64, capped by the pipeline's `maxTotalThreadsPerThreadgroup`, and `dispatchThreads` makes the last threadgroup partial when `n` is not a multiple.

## The code you need

The [[kernel]] signature has two buffer arguments and one thread number.

```metal
kernel void add_ten(device float* out [[buffer(0)]],
                    const device float* a [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    // read a at i, then write out at i
}
```

- `kernel void` makes this a compute kernel.
- `device float*` is a pointer into a GPU buffer. Use `const device float*` for an input you only read.
- The double-bracket attributes with `buffer(0)` and `buffer(1)` bind the two arguments to buffer slots 0 and 1.
- The `thread_position_in_grid` attribute gives this thread its element number.
- `out[i] = ...` writes one float, and `a[i]` reads one float.

The harness in this puzzle creates the buffers, builds a pipeline for `add_ten`, and calls `dispatchThreads` with one thread per element. The dispatch is not in your file.

## Your task

Fill in the body of `add_ten` so that `out[i] = a[i] + 10` for every `i`.

- The input `a` and output `out` are float arrays of `n` elements.
- The harness launches exactly `n` threads. The tests include `n` that is not a multiple of the threadgroup size, so some threadgroups are shorter.
- The tests use 4, 32, 1000 and 65537 elements. The benchmark uses 4,194,304 elements.
- A result counts as right when it is within 1e-5 of the expected value, absolute or relative.
- The checker puts a [[guard zone]] around the output and looks at it after the kernel. It also checks that `a` was not changed.
- The memory check does not cover **out of bounds** reads or **race condition**s. Metal has no checker for races, so a [[race condition|race]] shows up only as a wrong answer.
- The performance tier compares the kernel with the reference solution on this Mac. The first run measures the reference and stores the result in `build/`.

## Common mistakes

- **Using the wrong built-in.** `threadgroup_position_in_grid` gives a threadgroup number, not a thread number. Most elements then keep the fill pattern and the result is wrong.
- **Swapping the buffer attributes.** If `out` uses buffer slot 1 and `a` uses buffer slot 0, the kernel writes into the input. The unchanged-input check reports damage.
- **Reading past the end.** `dispatchThreads` starts exactly `n` threads, so this kernel needs no bounds check. A later puzzle launches whole threadgroups and then a check is required.

:::details Going deeper
`dispatchThreads` uses the `threadsPerThreadgroup` value you pass and creates a partial final threadgroup when `n` is not divisible by it. `dispatchThreadgroups` instead starts a whole number of fixed-size threadgroups; the kernel must then test `i < n` itself.

Metal compiles the `.metal` source when the puzzle runs. A syntax error or a missing `add_ten` appears as a compile error with the line in your file.
:::
