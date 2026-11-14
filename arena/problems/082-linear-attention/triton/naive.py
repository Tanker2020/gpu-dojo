# This naive version is slower because one program owns one head and walks the
# whole sequence token by token: it updates the d x d state and builds the
# output row in scalar/vector steps, so only H programs run instead of the
# solution's H * ceil(S/64) chunk programs.
import triton
import triton.language as tl


@triton.jit
def linear_naive_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, d, BD: tl.constexpr):
    h = tl.program_id(0)
    offs = tl.arange(0, BD)
    mask = offs < d
    base = h.to(tl.int64) * S * d
    state = tl.zeros([BD, BD], tl.float32)
    z = tl.zeros([BD], tl.float32)
    for i in range(0, S):
        k = tl.load(k_ptr + base + i.to(tl.int64) * d + offs, mask=mask, other=0.0)
        q = tl.load(q_ptr + base + i.to(tl.int64) * d + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + base + i.to(tl.int64) * d + offs, mask=mask, other=0.0)
        fk = tl.where(mask, tl.where(k > 0.0, k + 1.0, tl.exp(k)), 0.0)
        fq = tl.where(mask, tl.where(q > 0.0, q + 1.0, tl.exp(q)), 0.0)
        state += fk[:, None] * v[None, :]
        z += fk
        num = tl.sum(fq[:, None] * state, axis=0)
        den = tl.sum(fq * z, axis=0) + 1e-6
        tl.store(o_ptr + base + i.to(tl.int64) * d + offs, num / den, mask=mask)


def solve(Q, K, V, output, H, S, d):
    BD = max(16, triton.next_power_of_2(d))
    linear_naive_kernel[(H,)](Q, K, V, output, S, d, BD=BD,
                              num_warps=8 if BD >= 64 else 4)
