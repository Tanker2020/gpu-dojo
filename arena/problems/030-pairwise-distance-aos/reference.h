// CPU reference: distance between point i of p and point i of q; points are interleaved (x, y, z).
inline void reference(const float* p, const float* q, float* out, int N) {
    for (int i = 0; i < N; ++i) {
        double dx = (double)p[3 * i] - q[3 * i], dy = (double)p[3 * i + 1] - q[3 * i + 1], dz = (double)p[3 * i + 2] - q[3 * i + 2];
        out[i] = (float)std::sqrt(dx * dx + dy * dy + dz * dz);
    }
}
