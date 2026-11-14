# This naive version is slower because one program owns one body and walks all
# N bodies with scalar loads, so the O(N^2) work is not tiled and the loads are
# not shared across a block.
import triton
import triton.language as tl


@triton.jit
def nbody_naive_kernel(pos_ptr, acc_ptr, n, eps2):
    i = tl.program_id(0)
    xi = tl.load(pos_ptr + 4 * i.to(tl.int64))
    yi = tl.load(pos_ptr + 4 * i.to(tl.int64) + 1)
    zi = tl.load(pos_ptr + 4 * i.to(tl.int64) + 2)
    ax = 0.0
    ay = 0.0
    az = 0.0
    for j in range(0, n):
        xj = tl.load(pos_ptr + 4 * j.to(tl.int64))
        yj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 1)
        zj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 2)
        mj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 3)
        dx = xj - xi
        dy = yj - yi
        dz = zj - zi
        inv = tl.rsqrt(dx * dx + dy * dy + dz * dz + eps2)
        s = mj * inv * inv * inv
        ax += dx * s
        ay += dy * s
        az += dz * s
    tl.store(acc_ptr + 3 * i.to(tl.int64), ax)
    tl.store(acc_ptr + 3 * i.to(tl.int64) + 1, ay)
    tl.store(acc_ptr + 3 * i.to(tl.int64) + 2, az)


def solve(pos, acc, N, eps):
    nbody_naive_kernel[(N,)](pos, acc, N, eps * eps)
