#include <cuda_runtime.h>
#include <cstdint>

// TODO: kernels for gray, blur, sobel+threshold.

// h_rgb: HOST pointer, H*W*3 bytes, interleaved R,G,B, row-major.  h_out: HOST pointer, H*W bytes (0 or 255).
// You manage all device memory. Intermediate images must stay on the device.
void solve(const uint8_t* h_rgb, uint8_t* h_out, int H, int W, int T) {
    // TODO: cudaMalloc, one upload, the stages, one download, cudaFree
}
