Write a program that renders the **Mandelbrot set**. For a `W × H` image and the complex-plane window `[x_min, x_max] × [y_min, y_max]`, pixel `(col, row)` (row 0 on top, element at `counts[row * W + col]`) maps to the complex number `c = cr + i·ci`, computed in **single-precision float**:

```
dx = (x_max - x_min) / W        dy = (y_max - y_min) / H
cr = x_min + (col + 0.5) * dx   ci = y_min + (row + 0.5) * dy
```

Starting from `z = 0` (`zr = zi = 0`), repeat up to `max_iter` times: if `zr*zr + zi*zi > 4` stop; otherwise `(zr, zi) = (zr*zr - zi*zi + cr, 2*zr*zi + ci)` and increase the counter. The output is the number of completed updates, so points that never escape get `max_iter`.

**Checking.** Near the boundary of the set the iteration is chaotic: a fused multiply-add (which the GPU compiler uses freely) rounds differently from the CPU reference and can change the count of a pixel. The checker therefore accepts an answer in which **at most 1 % of the pixels (rounded down) differ** from the reference. Every other pixel must match exactly. Tiny images (under 100 pixels) must match exactly.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `counts` has `W * H` ints and every element must be written.
## Constraints
- 1 ≤ W, H ≤ 8192
- 1 ≤ max_iter ≤ 10,000
- -3.0 ≤ x_min < x_max ≤ 3.0 and -3.0 ≤ y_min < y_max ≤ 3.0
- Performance is measured with W = 3072, H = 2048, max_iter = 1000 over x in [-2.2, 0.8], y in [-1.2, 1.2]
