// CPU reference: AdamW in double (decoupled weight decay).
inline void reference(const float* grad, float* param, float* m, float* v, int N, int step, float lr, float beta1, float beta2, float eps, float wd) {
    double bc1 = 1.0 - std::pow((double)beta1, (double)step), bc2 = 1.0 - std::pow((double)beta2, (double)step);
    for (int i = 0; i < N; ++i) {
        double g = grad[i];
        double mi = (double)beta1 * m[i] + (1.0 - (double)beta1) * g;
        double vi = (double)beta2 * v[i] + (1.0 - (double)beta2) * g * g;
        double mhat = mi / bc1, vhat = vi / bc2;
        double p = param[i];
        param[i] = (float)(p - (double)lr * (mhat / (std::sqrt(vhat) + (double)eps) + (double)wd * p));
        m[i] = (float)mi;
        v[i] = (float)vi;
    }
}
