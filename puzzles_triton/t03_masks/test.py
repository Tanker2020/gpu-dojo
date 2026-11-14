import harness_triton as pz

PERF_N = (1 << 25) + 5


def run_case(n, perf=False):
    a = pz.arange(n, 1)
    expected = a + 10.0
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    launch = lambda: pz.user().add_ten_masked(d_out.t, d_a.t, n)
    launch()
    pz.show("a", a)
    pz.expect_close("out", d_out.array(), expected)
    pz.check_guards(d_out, "out")
    pz.check_input_unchanged(d_a, "a")
    if perf:
        pz.bench(f"add ten, {n} floats", 8.0 * n, 1.0 * n, launch)


pz.warmup(lambda: run_case(5))
pz.add_test("n = 5 (fewer elements than one block)", 20, lambda: run_case(5))
pz.add_test("n = 1000", 20, lambda: run_case(1000))
pz.add_test("n = 100003", 30, lambda: run_case(100003))
pz.add_test(f"n = {PERF_N} (also timed)", 30, lambda: run_case(PERF_N, True), heavy=True)
