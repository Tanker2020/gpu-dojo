# Puzzle 01: Map

## What you will be able to do

Write a kernel in which each copy of the function handles one element of an array.

## See it

A GPU runs the same function thousands of times at once. This function is called a **kernel**.

Each copy is called a **thread**. Each thread gets its own number, and it uses that number to pick which element to work on.

```viz
{"type": "thread-grid", "title": "Eight threads add 10 to eight numbers", "threads": 8, "blockSize": 8, "values": [3, 8, 1, 6, 2, 9, 4, 7], "op": "x + 10"}
```

Select a thread, or press Tab and use the arrow keys. Thread 3 reads `a[3]`, adds 10, and writes `out[3]`. No other thread touches those two elements.

## The idea

This pattern is called a **map**: there is one thread per element, and every thread runs the same code.

Your program has two sides. The **host** is the CPU and its memory. The **device** is the GPU and its own memory.

A kernel can only access device memory. The test harness copies the data over before the kernel starts, and copies the result back afterwards. You do not write that copying.

A **block** is a group of threads. In this puzzle all the threads are in one block.

Each thread can read its own number from the built-in variable `threadIdx.x`. Thread 0 sees 0, thread 1 sees 1, and so on.

One block holds at most {{device.max_threads_per_block}} threads on the {{device.machine.gpu}}. This limit was read from the CUDA runtime. The tests use at most 1000 threads.

## The code you need

A kernel is a function marked `__global__`. It returns `void`. Its pointer arguments point into [[device]] memory.

```cuda compile
__global__ void add_ten(float* out, const float* a, int size) {
    // this body runs once in every thread
}
```

The [[host]] starts the [[kernel]] with a launch. The first number inside `<<< >>>` is the number of [[block|blocks]]. The second is the number of threads in each block.

```cuda
add_ten<<<1, size>>>(d_out, d_a, size);   // 1 block with `size` threads
```

The launch returns at once while the GPU works. The harness waits for the kernel to finish before it reads the result.

Inside the kernel, `threadIdx.x` is the thread's number. Use it as the index into `a` and `out`. Thread 5, for example, handles `a[5]` and `out[5]`.

The harness launches exactly `size` threads, so every `threadIdx.x` is a valid index. This puzzle needs no bounds check.

## Your task

Fill in the body of `add_ten` so that `out[i] = a[i] + 10` for every `i` from 0 to `size - 1`.

- The input is `a`, with `size` floats. The output is `out`, with `size` floats.
- The harness launches exactly `size` threads in one block. There is one thread per element.
- The tests use `size` = 4, 32 and 1000.
- The [[thread|threads]] run in no fixed order, and none waits for another. Your code must not depend on an order.

## Common mistakes

- **Every thread writes `out[0]`.** You did not use the thread number. The checker reports that `out[1]` was never written.
- **Writing into `a`.** The input is `const`, so `a[i] = ...` fails to compile with "expression must be a modifiable lvalue". Write into `out` instead.

:::details Going deeper
Reading memory takes a long time compared with arithmetic. A GPU stays busy by switching to another [[thread]] while one is waiting. This is why GPU programs start far more threads than the GPU has arithmetic units.

For the formal description, read the chapter "Programming Model" in the CUDA C++ Programming Guide.
:::
