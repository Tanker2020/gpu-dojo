Write a program that computes a **segmented inclusive prefix sum**. The array `values` of `N` floats is cut into *segments* by the array `flags` (`N` bytes): index `i` **starts a new segment** if `flags[i] != 0`. Index `0` always starts a segment, whatever `flags[0]` says. The output is the inclusive prefix sum *restarted at every segment start*:

`output[i] = values[h] + values[h+1] + ... + values[i]`, where `h` is the largest index `≤ i` that starts a segment.

For example `values = [1,2,3,4,5,6]` with `flags = [1,0,0,1,0,1]` has the segments `[1,2,3]`, `[4,5]`, `[6]` and the output `[1,3,6,4,9,6]`.

Segment lengths are arbitrary: with random flags most segments are short, but one segment can span the whole array, and a segment may start or end exactly at the boundary of your thread blocks' tiles. Because floating-point addition is not associative, the check allows each output an error of `1e-5 · (|values[h]| + ... + |values[i]|) + 1e-4` compared to the exact sum (computed in double precision).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `values` and `flags` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 50,000,000
- -1000.0 ≤ values[i] ≤ 1000.0 in the tests
- flags[i] is any byte (non-zero means a segment start)
- Performance is measured with N = 40,000,000 and a segment start with probability 1/128
