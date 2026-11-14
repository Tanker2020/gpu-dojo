# Puzzle T08: Pooling

## What you will be able to do

Compute each output as the sum of a three-element window, with three shifted masked loads of one block.

## See it

**Sum pooling** computes each output by adding a window of neighbouring inputs. The window here is a [[stencil]] that looks backwards: `out[i] = a[i-2] + a[i-1] + a[i]`. A term with a negative index counts as 0.

The picture uses `BLOCK_SIZE` 4. Program 1 owns outputs 4 to 7.

It loads its four values, then the four values one place to the left (`a[i-1]`). Then it loads the four values two places to the left (`a[i-2]`). The second and third loads reach into program 0's part of the array.

```viz
{"type": "step-kernel", "title": "Program 1 loads three shifted copies of its block", "code": {"triton": "i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\nmask = i < n\nmid = tl.load(a_ptr + i, mask=mask, other=0.0)\nleft1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=0.0)\nleft2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=0.0)\ntl.store(out_ptr + i, mid + left1 + left2, mask=mask)"}, "state": {"a": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], "i": [4, 5, 6, 7], "mid": [null, null, null, null], "left1": [null, null, null, null], "left2": [null, null, null, null], "out": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null]}, "steps": [{"line": 3, "who": "{group} 1", "note": "The program loads its own four values, a[4] to a[7]. The end mask is true for all four.", "set": {"mid[0]": 5, "mid[1]": 9, "mid[2]": 2, "mid[3]": 6}, "read": ["a[4]", "a[5]", "a[6]", "a[7]"]}, {"line": 4, "who": "{group} 1", "note": "It also loads the four values one place to the left. a[3] belongs to the program before it, but a load reads any address its mask allows.", "set": {"left1[0]": 1, "left1[1]": 5, "left1[2]": 9, "left1[3]": 2}, "read": ["a[3]", "a[4]", "a[5]", "a[6]"]}, {"line": 5, "who": "{group} 1", "note": "And two places to the left: a[2] to a[5]. Neighbouring programs load overlapping data.", "set": {"left2[0]": 4, "left2[1]": 1, "left2[2]": 5, "left2[3]": 9}, "read": ["a[2]", "a[3]", "a[4]", "a[5]"]}, {"line": 6, "who": "{group} 1", "note": "Add the three values of each output and store: out[4] = 5 + 1 + 4, and so on.", "set": {"out[4]": 10, "out[5]": 15, "out[6]": 16, "out[7]": 17}, "read": ["mid[0]", "mid[1]", "mid[2]", "mid[3]", "left1[0]", "left1[1]", "left1[2]", "left1[3]", "left2[0]", "left2[1]", "left2[2]", "left2[3]"]}]}
```

The three loads together span `BLOCK_SIZE` + 2 elements, so adjacent programs' read ranges overlap by two.

## The idea

Each interior input feeds three outputs. One program could load its [[block]] once, but Triton gives no explicit shared-memory array and no cheap shift of a loaded block. Instead it loads the same block three times, shifted by 0, 1 and 2 places.

The three copies overlap almost completely, and the [[cache]] serves the repeats.

The [[mask|masks]] handle both ends. At the start, `a[i-1]` and `a[i-2]` lie before the array. The load of `a[i-1]` combines `i >= 1` with the end mask using `&`, and the load of `a[i-2]` adds `i >= 2`.

At the end, `i < n` guards the [[lane]] past the array. The store needs only the end mask, because `i` is built from `program_id * BLOCK_SIZE + arange`, which is never negative. `other=0.0` gives every masked lane 0; on the shifted loads that is the missing term.

For the middle load, the masked lanes are past `n` and the store discards them, so 0 is a filler.

Measured on the {{pool.machine.gpu}} over {{pool.n / 1000000 : 0}} million numbers, `BLOCK_SIZE` 1024 took {{pool.series.b1024.value : 3}} ms and `BLOCK_SIZE` 32 took {{pool.series.b32.value : 3}} ms.

```viz
{"type": "chart-measured", "title": "Sliding-window sums at several block sizes", "data": "pool", "series": ["b8", "b16", "b32", "b64", "b128", "b256", "b512", "b1024", "b2048", "b4096", "b8192", "b16384", "b32768", "b65536"], "relativeTo": "b1024"}
```

The curve is flat from 128 to 8192. Below 128 the time climbs steeply, and above 8192 it rises again.

## The code you need

```python compile
@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 1. i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # 2. mask = i < n
    # 3. mid = load a_ptr + i with the mask and other=0.0
    # 4. left1 = load a_ptr + i - 1 with mask & (i >= 1) and other=0.0
    # 5. left2 = load a_ptr + i - 2 with mask & (i >= 2) and other=0.0
    # 6. store mid + left1 + left2 at out_ptr + i with the mask
    pass


def pool3(out, a, n):
    # 7. choose BLOCK_SIZE, a power of two
    # 8. grid = (triton.cdiv(n, BLOCK_SIZE),)
    # 9. launch pool3_kernel[grid](out, a, n, BLOCK_SIZE=BLOCK_SIZE)
    pass
```

- Each shifted load reads `a[i]`, `a[i-1]` or `a[i-2]`. The start masks `i >= 1` and `i >= 2` remove the negative indices.
- The end mask `i < n` removes the [[lane|lanes]] past the array. The store needs only this mask, because `i` is never negative.
- `other=0.0` is the missing term at both ends.
- `triton.cdiv(n, BLOCK_SIZE)` rounds the division up, so the [[grid]] includes one program for the last partial block.

## Your task

Write `pool3_kernel` and `pool3(out, a, n)` so that `out[i] = a[i-2] + a[i-1] + a[i]`. A term with a negative index counts as 0.

- `a` and `out` are 1-D float32 torch tensors on the GPU. `out` is preallocated; write into it and return nothing.
- `a` holds whole numbers from -9 to 9, so every sum is exact. The tests use n = 1, 2, 3, 8, 20, 1024, 2048, 10000 and 33554437.
- The last test is timed. Tests are 50 of the 100 points, the memory check 20 and perf 30. Start at `BLOCK_SIZE` 1024.
- Every `tl.load` and `tl.store` needs a mask. The launch function may not call any torch function or tensor method.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **Mask only `i < n` on the shifted loads.** Program 0 reads `a[-1]` and `a[-2]`, which are guard bytes; the checker fills the [[guard zone]] with a byte pattern that reads as [[NaN]]. It said "out[0] expected -2 but got nan", a [[NaN]] value.
- **A forward window.** `out[i] = a[i] + a[i+1] + a[i+2]` is a different [[stencil]]. On a different test input, the checker said "out[0] expected 4 but got 6".
- **`other=1.0`.** Each missing term adds 1. The checker said "out[0] expected -2 but got 0".

:::details The same thing in CUDA
[CUDA Puzzle 09](#/puzzles/p09_pooling) loads a [[tile]] plus its [[halo]] into [[shared memory]].

```cuda compile
__global__ void pool3(float* out, const float* a, int size) {
    __shared__ float tile[TPB + 2];
    int t = threadIdx.x;
    int start = blockIdx.x * blockDim.x;
    int i = start + t;
    tile[t + 2] = (i < size) ? a[i] : 0.0f;
    if (t < 2) { int h = start - 2 + t; tile[t] = (h >= 0) ? a[h] : 0.0f; }
    __syncthreads();
    if (i < size) out[i] = tile[t] + tile[t + 1] + tile[t + 2];
}
```

The CUDA [[block]] loads its [[tile]] plus two [[halo]] values once and shares them through [[shared memory]]. The Triton [[program]] loads three overlapping blocks, and the [[cache]] serves the repeats. Both use the same edge rule: a negative index or an index past `n` counts as 0.
:::
