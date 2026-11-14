import harness_triton as pz

PERF_N = 1 << 25


def run_case(n, perf=False):
    a, b = pz.arange(n), pz.rand_floats(n, -5.0, 5.0, 42)
    expected = a + b
    d_a, d_b, d_out = pz.Buf(a), pz.Buf(b), pz.Buf(n=n)
    launch = lambda: pz.user().vector_add(d_out.t, d_a.t, d_b.t, n)
    launch()
    pz.show("a", a)
    pz.show("b", b)
    pz.expect_close("out", d_out.array(), expected)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    pz.check_input_unchanged(d_b, "b")
    if perf:
        pz.bench(f"zip, {n} floats", 12.0 * n, 1.0 * n, launch)


pz.warmup(lambda: run_case(4096))
pz.add_test("n = 4096", 30, lambda: run_case(4096))
pz.add_test("n = 1048576", 30, lambda: run_case(1 << 20))
pz.add_test(f"n = {PERF_N} (also timed)", 40, lambda: run_case(PERF_N, True), heavy=True)
