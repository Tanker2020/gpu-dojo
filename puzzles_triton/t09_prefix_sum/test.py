import numpy as np

import harness_triton as pz


def run_case(n, perf=False):
    a = pz.rand_ints(n, 0, 3, 99 + n)                 # largest prefix sum is at most 3 * n
    expected = np.cumsum(a.astype(np.float64)).astype(np.float32)   # below 2^24: exact in any order
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    launch = lambda: pz.user().prefix_sum(d_out.t, d_a.t, n)
    launch()
    pz.show("a", a)
    pz.expect_equal("out", d_out.array(), expected)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"prefix sum, {n} floats", 16.0 * n, 2.0 * n, launch)


pz.warmup(lambda: run_case(8))
pz.add_test("n = 1", 8, lambda: run_case(1))
pz.add_test("n = 2", 8, lambda: run_case(2))
pz.add_test("n = 3", 8, lambda: run_case(3))
pz.add_test("n = 8", 8, lambda: run_case(8))
pz.add_test("n = 1024", 8, lambda: run_case(1024))
pz.add_test("n = 3000", 10, lambda: run_case(3000))
pz.add_test("n = 100003", 10, lambda: run_case(100003))
pz.add_test("n = 1048576 (the documented cap)", 20, lambda: run_case(1048576))
pz.add_test("n = 1048573 (also timed)", 20, lambda: run_case(1048573, True), heavy=True)
