Write a program that blurs a grayscale image with a **separable** 2D filter built from a given 1D weight vector, treating the border with **clamp-to-edge**.

`image` is `H × W` floats (row-major), `weights` has `2R + 1` floats `w[0..2R]` (the filter is centred at `w[R]`), and `out` is `H × W`:

`out[y][x] = sum over dy, dx in [-R, R] of  w[dy + R] · w[dx + R] · image[ cy(y + dy) ][ cx(x + dx) ]`

where `cy(t) = min(max(t, 0), H − 1)` and `cx(t) = min(max(t, 0), W − 1)` clamp the coordinates to the image: a pixel outside the image takes the value of the nearest edge pixel. The weights are an arbitrary array (a Gaussian in real use, but the tests also use asymmetric, unnormalised weights, so index `dy + R` and `dx + R` exactly as written).

Because the 2D weight `w[dy+R] · w[dx+R]` factors into a product of two 1D weights, the filter can be applied as a horizontal 1D pass followed by a vertical 1D pass: `2(2R+1)` multiplications per pixel instead of `(2R+1)²`. That is the standard way Gaussian blur is implemented in image libraries and in the first stages of feature detectors. Results are compared with a double-precision reference with an absolute tolerance of `1e-2` plus a relative tolerance of `2e-4` (pixel values go up to 255 and the weights are up to 1, so outputs reach tens of thousands).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `H · W` floats and is uninitialized when `solve` is called; `image` and `weights` must not be modified.
- Allowed trick: `cudaMemcpyToSymbol(symbol, weights, bytes, 0, cudaMemcpyDeviceToDevice)` copies the device-resident weights into constant memory.
- The radius can exceed the image size: coordinates are clamped independently per axis, however far out they are.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ H, W ≤ 16,384, H · W ≤ 40,000,000
- 0 ≤ R ≤ 15 (so `weights` has at most 31 entries)
- 0 ≤ image[i] ≤ 255, 0 ≤ weights[i] ≤ 1 in the tests
- Performance is measured with a 6144 x 6144 image with R = 3 and a 4096 x 4096 image with R = 15
