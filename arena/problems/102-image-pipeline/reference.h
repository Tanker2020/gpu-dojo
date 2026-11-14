// CPU reference for 102 (all integer arithmetic, so the GPU must match bit for bit).
//   gray  = (77 R + 150 G + 29 B) >> 8                         (uint8)
//   blur  = (sum over the 5x5 window of w[dy] w[dx] gray + 128) >> 8,  w = {1,4,6,4,1}, clamp-to-edge
//   mag   = |gx| + |gy| of the 3x3 Sobel operator on blur, clamp-to-edge
//   out   = mag > T ? 255 : 0
#include <cstdint>
#include <algorithm>
#include <vector>
inline void reference(const uint8_t* rgb, uint8_t* out, int H, int W, int T) {
    std::vector<uint8_t> gray((size_t)H * W), blur((size_t)H * W);
    for (size_t i = 0; i < (size_t)H * W; ++i)
        gray[i] = (uint8_t)((77 * rgb[3 * i] + 150 * rgb[3 * i + 1] + 29 * rgb[3 * i + 2]) >> 8);
    static const int w[5] = {1, 4, 6, 4, 1};
    std::vector<int> hs((size_t)H * W);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int s = 0;
            for (int k = -2; k <= 2; ++k) s += w[k + 2] * gray[(size_t)y * W + std::min(std::max(x + k, 0), W - 1)];
            hs[(size_t)y * W + x] = s;
        }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int s = 0;
            for (int k = -2; k <= 2; ++k) s += w[k + 2] * hs[(size_t)std::min(std::max(y + k, 0), H - 1) * W + x];
            blur[(size_t)y * W + x] = (uint8_t)((s + 128) >> 8);
        }
    auto B = [&](int y, int x) { return (int)blur[(size_t)std::min(std::max(y, 0), H - 1) * W + std::min(std::max(x, 0), W - 1)]; };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int gx = (B(y - 1, x + 1) + 2 * B(y, x + 1) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y, x - 1) + B(y + 1, x - 1));
            int gy = (B(y + 1, x - 1) + 2 * B(y + 1, x) + B(y + 1, x + 1)) - (B(y - 1, x - 1) + 2 * B(y - 1, x) + B(y - 1, x + 1));
            int mag = std::abs(gx) + std::abs(gy);
            out[(size_t)y * W + x] = mag > T ? 255 : 0;
        }
}
