# Puzzle 02: Zip

## What you will be able to do

Write a kernel that reads two arrays and writes a third, and say why such a kernel is limited by memory and not by arithmetic.

## See it

A **zip** [[kernel]] combines two arrays element by element: `out[i] = a[i] + b[i]`. [[Thread]] `i` reads position `i` of both inputs and writes position `i` of the output.

```viz
{"type": "thread-grid", "title": "Six threads add two arrays", "threads": 6, "blockSize": 6, "values": [1, 2, 3, 4, 5, 6], "values2": [10, 20, 30, 40, 50, 60], "op": "x + y"}
```

Select thread 4. It reads `a[4]` and `b[4]`, and writes `out[4]`. No thread reads what another thread wrote, so the [[threads|threads]] can run in any order.

## The idea

One thread does two loads, one addition and one store. That is 12 bytes of memory traffic (three floats of 4 bytes each) for a single arithmetic operation.

A [[kernel]] is **memory-bound** when its speed is limited by how fast data moves, not by arithmetic. Test this by adding work. The chart adds multiply-adds to every element before the result is stored.

```viz
{"type": "chart-measured", "title": "Adding two arrays, with extra arithmetic on every element", "data": "zip", "relativeTo": "add"}
```

Measured on the {{zip.machine.gpu}}, over {{zip.n / 1000000 : 0}} million elements: the plain addition took {{zip.series.add.value : 2}} ms, which is {{zip.series.add.gbs : 0}} GB/s of [[bandwidth]]. The memory's peak, computed from its clock and bus width, is {{device.peak_gbs : 0}} GB/s.

Adding 256 multiply-adds to each element left the time at {{zip.series.add_256.value / zip.series.add.value : 2}} times the plain addition. The arithmetic was free, because the threads were waiting for memory anyway. Only at 1024 extra multiply-adds did the time grow, to {{zip.series.add_1024.value : 2}} ms.

So making the `+` faster would change nothing here. The only way to speed this kernel up is to move fewer bytes.

## The code you need

Nothing is new in the language. The signature has one more pointer.

```cuda compile
__global__ void vector_add(float* out, const float* a, const float* b, int size) {
    int i = threadIdx.x;      // threadIdx.x is this thread's number
    // read a[i] and b[i], write out[i]
}
```

- `const float*` marks an input. Writing through it is a compile error.
- The output pointer comes first. This is this course's convention.
- `a[i]` and `b[i]` are two independent loads. Both use the same index `i`.

The harness launches one [[block]] with exactly `size` threads, so `i` is always valid and no bounds check is needed. One [[block|block]] holds at most {{device.max_threads_per_block}} threads.

## Your task

Implement `vector_add(float* out, const float* a, const float* b, int size)` so that `out[i] = a[i] + b[i]` for every `i` from 0 to `size - 1`.

- The inputs `a` and `b` and the output `out` each hold `size` floats.
- The launch is `<<<1, size>>>`: one thread per element.
- Tests: `size` = 4, 32 and 1000. The input `a` is 0, 1, 2, and so on. The input `b` is random in the range -5 to 5.
- A result counts as right when it is within 1e-5 of the expected value, absolute or relative.
- The checker also runs [[compute-sanitizer]]. A clean report is worth 30 of the 100 points.

## Common mistakes

- **Reading `a` twice.** `out[i] = a[i] + a[i]` fails every test. The checker said "4 of 4 values are wrong".
- **Reading `b` at the wrong position.** With `b[0]` for every thread, only the first value is right. For `size` = 1000 the checker said "996 of 1000 values are wrong".

:::details Going deeper
The ratio of arithmetic operations to bytes moved is called the **arithmetic intensity**. In this kernel it is one operation per 12 bytes.

The chart shows where memory stops being the limit: between 256 and 1024 extra multiply-adds per element on the {{zip.machine.gpu}}. Matrix multiply, in puzzle 16, reuses each loaded value many times, so its intensity is much higher.
:::
