// CPU reference: direct summation in double.
inline void reference(const float* pos, float* acc, int N, float eps) {
    double e2 = (double)eps * eps;
    for (int i = 0; i < N; ++i) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < N; ++j) {
            double dx = (double)pos[4 * j] - pos[4 * i], dy = (double)pos[4 * j + 1] - pos[4 * i + 1], dz = (double)pos[4 * j + 2] - pos[4 * i + 2];
            double r2 = dx * dx + dy * dy + dz * dz + e2;
            if (j == i) continue;
            double inv = 1.0 / (r2 * std::sqrt(r2));
            double s = (double)pos[4 * j + 3] * inv;
            ax += s * dx; ay += s * dy; az += s * dz;
        }
        acc[3 * i] = (float)ax; acc[3 * i + 1] = (float)ay; acc[3 * i + 2] = (float)az;
    }
}

// Default bodies: positions uniform in [-1, 1]^3, masses uniform in [0.5, 1.5].
inline void gen_bodies(Case& c, std::mt19937& rng) {
    c.pos.resize((size_t)4 * c.N);
    std::uniform_real_distribution<float> p(-1.f, 1.f), m(0.5f, 1.5f);
    for (int i = 0; i < c.N; ++i) { c.pos[4 * i] = p(rng); c.pos[4 * i + 1] = p(rng); c.pos[4 * i + 2] = p(rng); c.pos[4 * i + 3] = m(rng); }
}
// Clustered: all bodies within a cube of side 0.1 (strong, nearly cancelling forces).
inline void gen_clustered(Case& c, std::mt19937& rng) {
    c.pos.resize((size_t)4 * c.N);
    std::uniform_real_distribution<float> p(-0.05f, 0.05f), m(0.5f, 1.5f);
    for (int i = 0; i < c.N; ++i) { c.pos[4 * i] = p(rng); c.pos[4 * i + 1] = p(rng); c.pos[4 * i + 2] = p(rng); c.pos[4 * i + 3] = m(rng); }
}
// Coincident: every body at the same point (0.25, -0.5, 0.75).
inline void gen_coincident(Case& c, std::mt19937& rng) {
    c.pos.resize((size_t)4 * c.N);
    std::uniform_real_distribution<float> m(0.5f, 1.5f);
    for (int i = 0; i < c.N; ++i) { c.pos[4 * i] = 0.25f; c.pos[4 * i + 1] = -0.5f; c.pos[4 * i + 2] = 0.75f; c.pos[4 * i + 3] = m(rng); }
}
