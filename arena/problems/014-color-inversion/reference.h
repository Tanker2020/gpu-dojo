// CPU reference: invert R, G, B of an RGBA uint8 image in place; leave alpha alone
inline void reference(uint8_t* image, int H, int W) {
    for (long long p = 0; p < (long long)H * W; ++p) {
        image[4 * p + 0] = 255 - image[4 * p + 0];
        image[4 * p + 1] = 255 - image[4 * p + 1];
        image[4 * p + 2] = 255 - image[4 * p + 2];
    }
}
