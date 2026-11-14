You are building the image front end of an edge-detection service. Images arrive as large interleaved RGB buffers in host memory. For each image the service must produce a binary edge map: a `uint8` image that is `255` where there is a strong edge and `0` elsewhere.

The pipeline has four stages, all in **integer arithmetic** so the output is bit-exact:
1. **Grayscale:** `gray = (77·R + 150·G + 29·B) >> 8`.
2. **Blur:** a 5×5 binomial filter with weights `w = {1, 4, 6, 4, 1}`: `blur = (Σ_dy Σ_dx w[dy]·w[dx]·gray(y+dy, x+dx) + 128) >> 8`. Out-of-range coordinates are clamped to the nearest edge pixel.
3. **Sobel magnitude** on `blur` (3×3, clamp-to-edge): `gx = (p(y-1,x+1) + 2p(y,x+1) + p(y+1,x+1)) − (p(y-1,x-1) + 2p(y,x-1) + p(y+1,x-1))`, `gy = (p(y+1,x-1) + 2p(y+1,x) + p(y+1,x+1)) − (p(y-1,x-1) + 2p(y-1,x) + p(y-1,x+1))`, `mag = |gx| + |gy|`.
4. **Threshold:** `out = 255` if `mag > T`, else `0`.

Pixel `(y, x)` of the RGB image is at `h_rgb[3·(y·W + x) + {0,1,2}]`; the output is `h_out[y·W + x]` (row-major).

## API
```cpp
// h_rgb: HOST pointer (pageable memory), H*W*3 bytes. h_out: HOST pointer, H*W bytes, uninitialized on entry.
// You own all device allocations. Single-threaded caller. solve() is synchronous: h_out is complete when it returns.
void solve(const uint8_t* h_rgb, uint8_t* h_out, int H, int W, int T);
```
`solve` has C++ linkage.

## Requirements
### Functional
- Produce exactly the output of the four stages above for every `1 ≤ H, W`.
- `solve` is called many times (the benchmark repeats it): leave no state behind.

### Non-functional
- Host memory is **pageable**.
- **Intermediates stay on the device.** Judge-enforced budget (see the resources card):
  - host→device traffic at most `1.02 ×` the RGB input bytes (upload the image once),
  - device→host traffic at most `1.02 ×` the output bytes (download the final edge map once),
  - peak device memory at most `8·H·W` bytes plus 1 MB,
  - at most 8 device allocations,
  - no device memory left allocated after `solve` returns.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured end to end on an 8192 × 8192 image (192 MB in, 64 MB out), including transfers.

## Example
```
H = 3, W = 4, T = 300
h_rgb = 3 rows of: (10,10,10) (10,10,10) (250,250,250) (250,250,250)
h_out = [0, 255, 255, 0,
         0, 255, 255, 0,
         0, 255, 255, 0]

H = 1, W = 1, T = 0, h_rgb = [100, 100, 100]
h_out = [0]
```

## Constraints
- 1 ≤ H ≤ 16,384
- 1 ≤ W ≤ 16,384
- 0 ≤ T ≤ 2,040
- 0 ≤ h_rgb[i] ≤ 255
