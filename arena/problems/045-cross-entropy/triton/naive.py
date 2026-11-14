# This naive version is slower because one program owns one row and walks it
# with three scalar passes; with 2048 long rows only 2048 programs exist and
# every row is read with uncoalesced scalar loads. It also does one atomic per
# row into out.
import triton
import triton.language as tl


@triton.jit
def zero_kernel(out_ptr):
    tl.store(out_ptr, 0.0)


@triton.jit
def ce_naive_kernel(x_ptr, labels_ptr, out_ptr, n, c):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    mx = tl.load(x_ptr + row64 * c)
    for j in range(1, c):
        mx = tl.maximum(mx, tl.load(x_ptr + row64 * c + j))
    s = 0.0
    for j in range(0, c):
        s += tl.exp(tl.load(x_ptr + row64 * c + j) - mx)
    label = tl.load(labels_ptr + row)
    logit = tl.load(x_ptr + row64 * c + label.to(tl.int64))
    loss = mx + tl.log(s) - logit
    tl.atomic_add(out_ptr, loss / n)


def solve(logits, labels, out, N, C):
    zero_kernel[(1,)](out)
    ce_naive_kernel[(N,)](logits, labels, out, N, C)
