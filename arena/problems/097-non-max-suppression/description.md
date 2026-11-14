Write **non-maximum suppression (NMS)**, the step that turns an object detector's thousands of overlapping candidate boxes into a clean list of detections.

You are given `N` axis-aligned boxes `(x1, y1, x2, y2)` (row-major, box `i` is `boxes[4*i .. 4*i+3]`), one `score` per box and a threshold `thr`. All coordinates are integers in `[0, 512]` stored as floats, with `x1 ≤ x2` and `y1 ≤ y2` (boxes of zero width, zero height or both are allowed). `thr` is a multiple of `1/16` in `[0, 1]`.

The rule (greedy NMS):

1. **Visit** the boxes in order of **score descending**; boxes with equal scores are visited in **index ascending** order.
2. A visited box is **kept** unless it is suppressed by a box that was **already kept**. A box that was itself suppressed suppresses nothing.
3. Box `j` **suppresses** box `i` when their intersection over union is **strictly greater** than `thr`. Precisely, with `area(b) = (x2 - x1) · (y2 - y1)` (no `+1`), `inter = max(0, min(x2) - max(x1)) · max(0, min(y2) - max(y1))` and `union = area(i) + area(j) - inter`, the test is `inter > thr · union`. Written without a division, it is also correct when `union = 0`: two boxes of zero area never suppress each other (not even two identical ones), and boxes that merely touch have `inter = 0` and never suppress with any `thr ≥ 0`. (A division `inter / union > thr` gives the same answers on these inputs.)

Output: `keep[0 .. count-1]` are the indices of the kept boxes **in visiting order** (highest score first, ties by lower index) and `keep[count .. N-1]` are `-1`; `count[0]` is the number of kept boxes. The highest-scored box (lowest index among ties) is always kept, so `count ≥ 1`. The output is checked exactly.

**The test is exact.** Coordinates are small integers, so `inter`, `area` and `union` are integers below `2^20`, and `thr · union` is an integer times `k/16`, which is exact in `float`: there are no rounding differences, and cases where the IoU equals `thr` exactly (the box is **kept**) are part of the tests. Think about chains: if `A` overlaps `B` and `B` overlaps `C` but `A` does not overlap `C`, and `A`, `B`, `C` are visited in this order with `B` suppressed by `A`, then `C` is kept, because `B` suppresses nothing.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `boxes` and `scores` must not be modified; `keep` and `count` are uninitialized on entry and must be fully written (including the `-1` padding).
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- Scores are finite floats (no NaN). They may be negative and may have many ties.

## Constraints
- 1 ≤ N ≤ 32,768
- coordinates are integers with 0 ≤ x1 ≤ x2 ≤ 512 and 0 ≤ y1 ≤ y2 ≤ 512; `thr` is a multiple of 1/16 with 0 ≤ thr ≤ 1
- Performance is measured with N = 10,000 (chains), N = 20,000 (clusters) and N = 30,000 (many small boxes with tied scores)
