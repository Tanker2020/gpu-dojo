"""Cross-entropy of a linear classifier without materializing the logits.

X is float32 (N, D), W is float32 (C, D) row-major (one row per class),
labels is int32 (N,) with 0 <= labels[i] < C, and loss is one float32 that
starts uninitialized. N, D and C are Python ints with N <= 65,536, D <= 4,096
and C <= 200,000.

loss = mean_i ( logsumexp_c(X[i] . W[c]) - X[i] . W[labels[i]] ).

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch matmul/logsumexp may compute the answer on the host.
"""
import triton
import triton.language as tl


@triton.jit
def zero_loss(loss_ptr):
    # TODO: write 0.0 to loss[0].
    pass


@triton.jit
def ce_kernel(x_ptr, w_ptr, labels_ptr, loss_ptr, N, D, C,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TODO: one program owns BM rows. Loop over class tiles (BN columns) and
    # D chunks (BK wide), accumulate z = X_tile . W_tile^T with tl.dot, fold
    # each class tile into a running max/sum (online softmax), capture the
    # label logit with a column mask, then atomic-add the block's mean loss.
    pass


def solve(X, W, labels, loss, N, D, C):
    BM, BN, BK = 32, 64, 64
    zero_loss[(1,)](loss)
    ce_kernel[(triton.cdiv(N, BM),)](X, W, labels, loss, N, D, C,
                                     BM=BM, BN=BN, BK=BK)
