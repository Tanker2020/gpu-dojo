#include "harness_metal.h"

static void run_case(int n, bool bench = false) {
    auto a = pz::arange(n);
    std::vector<float> expected(n);
    for (int i = 0; i < n; ++i) expected[i] = a[i] + 10.0f;

    pz::MBuf<float> d_a(a), d_out(n);
    auto pso = pz::pipeline("add_ten");
    pz::info("elements", std::to_string(n));
    pz::launch(pso, (NSUInteger)n, d_out, d_a);
    pz::sync();

    if (!bench) pz::show("a", a);
    pz::expect_close("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
    pz::check_input_unchanged(d_a, a, "a");

    if (bench) pz::bench("n = 4194304", 2.0 * 4.0 * n, 0,
                         [&] { pz::launch(pso, (NSUInteger)n, d_out, d_a); });
}

int main(int argc, char** argv) {
    pz::add_test("4 elements", 10, [] { run_case(4); });
    pz::add_test("32 elements", 10, [] { run_case(32); });
    pz::add_test("1000 elements (not a multiple of the threadgroup size)", 15, [] { run_case(1000); });
    pz::add_test("65537 elements", 15, [] { run_case(65537); });
    pz::add_test("benchmark 4194304 elements", 20, [] { run_case(4194304, true); }, true);
    return pz::run_all(argc, argv);
}
