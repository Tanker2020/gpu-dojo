// CPU reference: escape-time iteration in single precision (no fused multiply-add).
inline void reference(int* counts, int W, int H, float x_min, float x_max, float y_min, float y_max, int max_iter) {
    volatile float dxv = (x_max - x_min) / (float)W, dyv = (y_max - y_min) / (float)H;
    float dx = dxv, dy = dyv;
    for (int row = 0; row < H; ++row)
        for (int col = 0; col < W; ++col) {
            volatile float crv = x_min + ((float)col + 0.5f) * dx;
            volatile float civ = y_min + ((float)row + 0.5f) * dy;
            float cr = crv, ci = civ, zr = 0.f, zi = 0.f;
            int n = 0;
            while (n < max_iter) {
                volatile float a = zr * zr, b = zi * zi;
                if (a + b > 4.0f) break;
                volatile float t = a - b + cr, u = 2.0f * zr * zi + ci;
                zr = t; zi = u; ++n;
            }
            counts[(size_t)row * W + col] = n;
        }
}
// At most 1% of the pixels (rounded down) may differ; images under 100 pixels must match exactly.
inline bool check_counts(const Case& c, std::string& msg) {
    size_t n = (size_t)c.W * c.H, bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < n; ++i)
        if (c.counts_got[i] != c.counts_exp[i]) { if (first == (size_t)-1) first = i; ++bad; }
    size_t allowed = n / 100;
    if (bad > allowed) {
        char b[240];
        snprintf(b, sizeof b, "%zu of %zu pixels differ (at most %zu allowed); first at (row %zu, col %zu): got %d, expected %d",
                 bad, n, allowed, first / c.W, first % c.W, c.counts_got[first], c.counts_exp[first]);
        msg = b; return false;
    }
    return true;
}
