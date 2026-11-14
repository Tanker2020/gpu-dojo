# Puzzle 03: Guards

## What you will be able to do

Launch more [[threads]] than you have elements, and stop the extra threads from touching memory they do not own.

## See it

You choose how many [[threads]] to launch, and the number is often larger than the number of elements. The extra threads still run your code. Their index points past the end of the array.

```viz
{"type": "thread-grid", "title": "Eight threads, four elements", "threads": 4, "blockSize": 8, "values": [3, 8, 1, 6], "op": "x + 10", "guardToggle": true}
```

Switch the guard off. Threads 4 to 7 now write after the end of `out`. Switch it on and they do nothing.

## The idea

An access is **out of bounds** when its index lies outside the array. On a CPU this often stops the program. On a GPU it usually shows nothing.

The write lands in whatever memory is next to your array, and the program prints a plausible answer.

The harness catches this in two ways. It surrounds each output array with extra memory filled with a known pattern, and checks that the pattern is intact.

It also runs [[compute-sanitizer]], which reports the thread that went too far. For a program without a guard, a report starts like this:

```
Invalid __global__ read of size 4 bytes
    at add_ten_guarded(float *, const float *, int)+0x50 in your_code.cu:3
    by thread (4,0,0) in block (0,0,0)
    Access to 0x10013400010 is out of bounds
```

Read it as: which [[kernel]], which line, which thread. Here it is thread 4, the first one past an array of four.

The fix is a **guard**: an `if` that lets only the threads that own an element touch memory.

A guard costs almost nothing. Measured on the {{guard.machine.gpu}}, over {{guard.n / 1000000 : 0}} million elements, a kernel with the guard took {{guard.series.ten_guard.value : 3}} ms and the same kernel without it took {{guard.series.ten_noguard.value : 3}} ms. The size was a multiple of the [[block]] size, so the unguarded kernel was safe to run.

```viz
{"type": "chart-measured", "title": "The same kernel with and without the guard", "data": "guard"}
```

## The code you need

```cuda compile
__global__ void add_ten_guarded(float* out, const float* a, int size) {
    int i = threadIdx.x;
    if (i < size) {
        // only threads with i < size read a[i] or write out[i]
    }
}
```

Put both the load and the store inside the `if`. The index `i` is valid exactly when `i < size`.

An early exit does the same: `if (i >= size) return;`. It works here. Puzzle 8 explains why it is risky once a kernel has a [[barrier]].

## Your task

Implement `add_ten_guarded(float* out, const float* a, int size)` so that `out[i] = a[i] + 10` for every `i` from 0 to `size - 1`.

- Both arrays hold exactly `size` floats. The input `a` is 1, 2, 3, and so on.
- The launch is `<<<1, threads>>>` with more threads than elements: `size` 4 with 8 threads, `size` 100 with 128, and `size` 1000 with 1024.
- Spare threads must not read or write outside the first `size` elements.
- A test fails if the pattern after `out` was changed. The checker also runs [[compute-sanitizer]], worth 30 of the 100 points.

## Common mistakes

- **No guard.** Every test failed with "Out-of-bounds write". The sanitizer named thread (4,0,0).
- **`i <= size` instead of `i < size`.** One thread too many gets through. The checker said "about 1 element(s) past the end".

:::details Going deeper
`compute-sanitizer` has more tools than the memory check used here. Puzzle 8 uses `racecheck` and `synccheck`. The tool `initcheck` reports reads of memory that was never written.

Whenever a result looks wrong for no reason, run the program under the memory check first.
:::
