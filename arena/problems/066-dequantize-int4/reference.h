// CPU reference: unpack int4 (stored with a zero point of 8) and apply the group scale.
inline void reference(const uint8_t* packed, const float* scales, float* out, int N, int G) {
    for (int i = 0; i < N; ++i) {
        int byte = packed[i >> 1];
        int q = (i & 1) ? (byte >> 4) : (byte & 15);
        out[i] = (float)(q - 8) * scales[i / G];
    }
}
