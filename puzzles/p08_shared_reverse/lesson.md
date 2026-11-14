# Puzzle 08: Shared Reverse

## What you will be able to do

Let the threads of one block pass values to each other, and know where the wait goes that makes it safe.

## See it

Eight **threads** form one **block**: a group of threads that run together on one part of the GPU. Each thread loads one number. Then each thread writes the number that a different thread loaded.

```viz
{"type": "step-kernel", "title": "One block reverses eight numbers", "code": {"cuda": "__shared__ float tile[8];\nint t = threadIdx.x;\ntile[t] = a[t];\n__syncthreads();\nout[t] = tile[7 - t];"},
 "state": {"a": [1, 2, 3, 4, 5, 6, 7, 8], "tile": [null, null, null, null, null, null, null, null], "out": [null, null, null, null, null, null, null, null]},
 "steps": [
  {"line": 3, "who": "all eight threads", "note": "Each thread copies its own element of a into its own slot of tile.", "set": {"tile[0]": 1, "tile[1]": 2, "tile[2]": 3, "tile[3]": 4, "tile[4]": 5, "tile[5]": 6, "tile[6]": 7, "tile[7]": 8}, "read": ["a[0]", "a[1]", "a[2]", "a[3]", "a[4]", "a[5]", "a[6]", "a[7]"]},
  {"line": 4, "who": "all eight threads", "note": "Every thread waits here until all eight have finished line 3. This wait is {barrier}."},
  {"line": 5, "who": "all eight threads", "note": "Each thread reads the slot of its mirror partner and writes it to out.", "set": {"out[0]": 8, "out[1]": 7, "out[2]": 6, "out[3]": 5, "out[4]": 4, "out[5]": 3, "out[6]": 2, "out[7]": 1}, "read": ["tile[7]", "tile[6]", "tile[5]", "tile[4]", "tile[3]", "tile[2]", "tile[1]", "tile[0]"]}
 ]}
```

Step through it. Thread 0 ends up reading a number that thread 7 loaded. That is only safe because of the wait in step 2.

## The idea

A thread's own variables live in a **register**. No other thread can read a register.

To pass a value to another thread, use **shared memory**. It is a small, fast memory that every thread of one block can read and write.

Each [[block]] gets its own copy. Block 3 cannot see block 7's copy.

[[shared memory|Shared memory]] is closer to the cores than **global memory**, the large main memory of the GPU.

Measured on the {{latency.machine.gpu}}: a load from shared memory took {{latency.series.shared.value : 1}} ns. A load from [[global memory]] took {{latency.series.dram.value : 0}} ns, about {{latency.series.dram.value / latency.series.shared.value : 0}} times as long.

```viz
{"type": "memory-path", "title": "Where does a load come from?", "data": "latency",
 "levels": [{"key": "dram", "label": "Global memory", "note": "Large and slow. Every thread and the host can reach it."}, {"key": "l2", "label": "L2 cache", "note": "One cache for the whole GPU."}, {"key": "l1", "label": "L1 cache", "note": "One cache per part of the GPU."}, {"key": "shared", "label": "Shared memory", "note": "You choose what goes in. One copy per block."}, {"key": "reg", "label": "Register", "note": "Private to one thread."}],
 "scenarios": [{"name": "Load from global memory", "from": "dram"}, {"name": "Load from shared memory", "from": "shared"}]}
```

Now the danger. Threads run at different speeds. The GPU runs a block as **warps**, which are groups of 32 threads that run together. A block of 256 threads is 8 warps, and the warps run independently.

Suppose thread 0 reads a slot before thread 7 has written it. Thread 0 then reads garbage. This is a **race condition**: the result depends on timing.

The fix is a **barrier**: a line where each thread waits until every thread of the block has reached it. In CUDA it is `__syncthreads()`.

Try it below. Remove the barrier, then run the reader first.

```viz
{"type": "race", "title": "Thread 7 writes a slot, thread 0 reads it", "vars": {"tile7": null, "got": null},
 "threads": [{"name": "thread 7", "steps": [{"text": "tile[7] = a[7]   (the number 8)", "do": "tile7 = 8"}, {"barrier": true}]},
             {"name": "thread 0", "steps": [{"barrier": true}, {"text": "got = tile[7]", "do": "got = tile7"}]}],
 "orders": [{"name": "reader first", "order": [1, 1, 0, 0]}, {"name": "writer first", "order": [0, 0, 1, 1]}],
 "check": {"expr": "got == 8", "good": "thread 0 read the number thread 7 wrote.", "bad": "thread 0 read a slot that nobody had written yet."}}
```

A barrier is cheap. On the {{barrier.machine.gpu}} one took about {{barrier.series.8.value : 0}} clock cycles in a block of 8 threads, and about {{barrier.series.256.value : 0}} in a block of 256.

## The code you need

```cuda compile
__global__ void demo(float* out, const float* a) {
    __shared__ float tile[TPB];       // one array per block
    int t = threadIdx.x;
    tile[t] = a[t];                   // write my own slot
    __syncthreads();                  // wait for every thread of the block
    out[t] = tile[TPB - 1 - t];       // read a slot that another thread wrote
}
```

`TPB` is the number of threads per block. The harness defines it as 8, because the size of a `__shared__` array must be known when the code is compiled.

**Guard the work, not the barrier.** Every [[thread]] of the block must reach `__syncthreads()`. If only some do, the result is undefined.

Put the `if` around the loads and stores, never around the barrier. In this puzzle `size` is a multiple of 8, so the `if` never skips anyone, but write it anyway.

```cuda compile
__global__ void guarded(float* out, const float* a, int size) {
    __shared__ float tile[TPB];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;   // t: position in the block, i: position in the whole array
    if (i < size) tile[t] = a[i];          // guard the store
    __syncthreads();                       // no guard here
    if (i < size) out[i] = tile[TPB - 1 - t];
}
```

## Your task

Implement `block_reverse(float* out, const float* a, int size)`. Each block reverses its own chunk of `TPB` elements: `out[blk * TPB + t] = a[blk * TPB + (TPB - 1 - t)]`.

- `TPB` is 8. The launch is `<<<size / TPB, TPB>>>`, so `size` is a multiple of 8.
- Your source must contain `__shared__` and `__syncthreads()`.
- Tests: `size` = 8, 64 and 8192 (1024 blocks).
- The checker also runs **compute-sanitizer**, NVIDIA's tool that reports races and barrier mistakes. A clean report is part of the score.

```diagram
@ TPB = 8, size = 16 (2 blocks). Each chunk is reversed on its own.
a   | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16
out | !8 | !7 | !6 | !5 | !4 | !3 | !2 | !1 | #16 | #15 | #14 | #13 | #12 | #11 | #10 | #9
```

## Common mistakes

- **No barrier.** The tests still pass, because the eight threads of this puzzle are one warp. The bug is still real. With 256 threads and no barrier, {{nobarrier.series.256_nobar.value : 1}} percent of the output values were wrong in a measurement on the {{nobarrier.machine.gpu}}.
- **A "Potential RAW hazard" report from [[compute-sanitizer]].** RAW means read after write. One thread read a slot that another thread wrote, with no barrier between them. Add the barrier between the store and the load. You lose the sanitizer points until the report is clean.
- **The barrier inside an `if`.** If some threads skip it, the output is wrong. In a test where one thread skipped it, that thread's output was 0 in almost every block, and the race check reported hazards.

:::details Going deeper
Shared memory lets a block replace many slow trips to global memory with one trip plus many fast reads. Matrix multiply, reductions and convolutions all load a piece of the data into shared memory, wait at a barrier, compute, and repeat.

The next puzzles use this pattern. Puzzle 16 shows how much it helps, and how much it does not.
:::
