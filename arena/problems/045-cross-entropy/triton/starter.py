"""Mean cross-entropy over rows: out[0] = mean_i(logsumexp(logits[i]) - logits[i, label[i]]).

logits is float32 (N, C), labels is int32 (N), out is one float and starts
uninitialized. logits reach +/-500, so use a stable max-subtracted log-sum-exp.
C can be 200,000 and N*C up to 70,000,000. The label logit is a gather.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def ce_row_kernel(x_ptr, labels_ptr, losses_ptr, n, c, BLOCK: tl.constexpr):
    # TODO: one program owns one row: stable max, sum exp(x-max), then
    # lse - logits[row, label] into the per-row loss array.
    pass


def solve(logits, labels, out, N, C):
    # TODO: row losses, then reduce them to their mean in out[0].
    pass
