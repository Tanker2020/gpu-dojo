import triton
import triton.language as tl


@triton.jit
def nbody_kernel(pos_ptr, acc_ptr, n, eps2, BI: tl.constexpr, BJ: tl.constexpr):
    i = tl.program_id(0) * BI + tl.arange(0, BI)
    mask_i = i < n
    xi = tl.load(pos_ptr + 4 * i.to(tl.int64), mask=mask_i, other=0.0)
    yi = tl.load(pos_ptr + 4 * i.to(tl.int64) + 1, mask=mask_i, other=0.0)
    zi = tl.load(pos_ptr + 4 * i.to(tl.int64) + 2, mask=mask_i, other=0.0)
    ax = tl.zeros((BI,), tl.float32)
    ay = tl.zeros((BI,), tl.float32)
    az = tl.zeros((BI,), tl.float32)
    for base in range(0, n, BJ):
        j = base + tl.arange(0, BJ)
        mask_j = j < n
        xj = tl.load(pos_ptr + 4 * j.to(tl.int64), mask=mask_j, other=0.0)
        yj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 1, mask=mask_j, other=0.0)
        zj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 2, mask=mask_j, other=0.0)
        mj = tl.load(pos_ptr + 4 * j.to(tl.int64) + 3, mask=mask_j, other=0.0)
        dx = xj[None, :] - xi[:, None]
        dy = yj[None, :] - yi[:, None]
        dz = zj[None, :] - zi[:, None]
        r2 = dx * dx + dy * dy + dz * dz + eps2
        inv = tl.rsqrt(r2)
        s = mj[None, :] * inv * inv * inv
        ax += tl.sum(dx * s, axis=1)
        ay += tl.sum(dy * s, axis=1)
        az += tl.sum(dz * s, axis=1)
    tl.store(acc_ptr + 3 * i.to(tl.int64), ax, mask=mask_i)
    tl.store(acc_ptr + 3 * i.to(tl.int64) + 1, ay, mask=mask_i)
    tl.store(acc_ptr + 3 * i.to(tl.int64) + 2, az, mask=mask_i)


def solve(pos, acc, N, eps):
    BI, BJ = 32, 64
    nbody_kernel[(triton.cdiv(N, BI),)](pos, acc, N, eps * eps, BI=BI, BJ=BJ)
