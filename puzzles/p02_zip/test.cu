#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::arange(size);
    auto b = pz::rand_floats(size, -5.f, 5.f, 42);
    std::vector<float> expected(size);
    for (int i = 0; i < size; ++i) expected[i] = a[i] + b[i];

    pz::DBuf<float> d_a(a), d_b(b), d_out(size);
    pz::launch_info(1, size);
    vector_add<<<1, size>>>(d_out.ptr(), d_a.ptr(), d_b.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::show("b", b);
    pz::expect_close("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 4", 30, [] { run_case(4); });
    pz::add_test("size = 32 (one warp)", 30, [] { run_case(32); });
    pz::add_test("size = 1000", 40, [] { run_case(1000); });
    return pz::run_all(argc, argv);
}
