// CPU reference: the mean of the squared differences, accumulated in double.
inline void reference(const float* pred, const float* target, float* out, int N) {
    double s = 0;
    for (int i = 0; i < N; ++i) {
        double d = (double)pred[i] - (double)target[i];
        s += d * d;
    }
    out[0] = (float)(s / N);
}

// Custom generator: target = a copy of pred (so the exact answer is 0).
inline void gen_copy_pred(Case& c, std::mt19937&) { c.target = c.pred; }
