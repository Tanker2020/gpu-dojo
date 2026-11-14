// CPU reference: brute force, exact (integer-valued floats), lowest index wins ties.
inline void reference(const float* points, const float* queries, int* nearest, int P, int Q, int D) {
    for (int q = 0; q < Q; ++q) {
        double best = 1e300; int bi = 0;
        for (int p = 0; p < P; ++p) {
            double s = 0;
            for (int k = 0; k < D; ++k) { double d = (double)points[(size_t)p * D + k] - queries[(size_t)q * D + k]; s += d * d; }
            if (s < best) { best = s; bi = p; }
        }
        nearest[q] = bi;
    }
}

// Queries copied from random data points (so the nearest distance is 0).
inline void gen_copy_points(Case& c, std::mt19937& rng) {
    c.queries.resize((size_t)c.Q * c.D);
    for (int q = 0; q < c.Q; ++q) {
        int p = (int)(rng() % (unsigned)c.P);
        for (int k = 0; k < c.D; ++k) c.queries[(size_t)q * c.D + k] = c.points[(size_t)p * c.D + k];
    }
}
