#include <cuda_runtime.h>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// X: N x D (activations), W: C x D (the classifier weights, one row per class), labels: N class indices in [0, C), all row-major device pointers.
// logits[i][c] = sum over d of X[i][d] * W[c][d];  loss = mean over i of ( log(sum over c of exp(logits[i][c])) - logits[i][labels[i]] ).
// Write the single float `loss` to loss[0]. Do not allocate the whole N x C logits matrix at once: for the large tests it does not fit.
void solve(const float* X, const float* W, const int* labels, float* loss, int N, int D, int C) {
    // TODO: launch your kernel(s)
}
