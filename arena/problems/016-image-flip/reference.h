// CPU reference: horizontal flip of an H x W x C uint8 image (channels interleaved)
inline void reference(const uint8_t* image, uint8_t* out, int H, int W, int C) {
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            for (int k = 0; k < C; ++k)
                out[((long long)r * W + c) * C + k] = image[((long long)r * W + (W - 1 - c)) * C + k];
}
