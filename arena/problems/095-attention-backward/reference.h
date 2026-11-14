// CPU reference (double): single-head attention  O = softmax(scale * Q K^T) V  with scale = 1/sqrt(d), and its gradients for a given dO.
// Per query row i, with P the softmax row and dP[j] = dO[i] . V[j]:   D_i = sum_j P[j] dP[j],   dS[j] = P[j] (dP[j] - D_i)   (gradient w.r.t. the scaled score)
//   dV[j] += P[j] dO[i]      dQ[i] = scale * sum_j dS[j] K[j]      dK[j] += scale * dS[j] Q[i]
// (checked against central finite differences of the forward pass during development).
inline void reference(const float* Q, const float* K, const float* V, const float* dO, float* dQ, float* dK, float* dV, int M, int N, int d, int dv) {
    const double scale = 1.0 / std::sqrt((double)d);
    std::vector<double> aK((size_t)N * d, 0.0), aV((size_t)N * dv, 0.0), s(N), dp(N), qa(d);
    for (int i = 0; i < M; ++i) {
        const float* q = Q + (size_t)i * d;
        const float* o = dO + (size_t)i * dv;
        double mx = -1e300;
        for (int j = 0; j < N; ++j) {
            double a = 0;
            for (int c = 0; c < d; ++c) a += (double)q[c] * (double)K[(size_t)j * d + c];
            s[j] = a * scale;
            if (s[j] > mx) mx = s[j];
            double b = 0;
            for (int c = 0; c < dv; ++c) b += (double)o[c] * (double)V[(size_t)j * dv + c];
            dp[j] = b;
        }
        double z = 0;
        for (int j = 0; j < N; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
        double Di = 0;
        for (int j = 0; j < N; ++j) { s[j] /= z; Di += s[j] * dp[j]; }
        for (int c = 0; c < d; ++c) qa[c] = 0;
        for (int j = 0; j < N; ++j) {
            const double p = s[j], ds = p * (dp[j] - Di);
            for (int c = 0; c < dv; ++c) aV[(size_t)j * dv + c] += p * (double)o[c];
            for (int c = 0; c < d; ++c) { qa[c] += scale * ds * (double)K[(size_t)j * d + c]; aK[(size_t)j * d + c] += scale * ds * (double)q[c]; }
        }
        for (int c = 0; c < d; ++c) dQ[(size_t)i * d + c] = (float)qa[c];
    }
    for (size_t t = 0; t < aK.size(); ++t) dK[t] = (float)aK[t];
    for (size_t t = 0; t < aV.size(); ++t) dV[t] = (float)aV[t];
}
