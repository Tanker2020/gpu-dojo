#include "harness.cuh"
#define TPB 256
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::rand_ints(size, 0, 9, 31 + size);
    std::vector<float> expected(size);
    double s = 0;
    for (int i = 0; i < size; ++i) { s += a[i]; expected[i] = (float)s; }

    pz::DBuf<float> d_a(a), d_out(size);
    pz::launch_info(1, TPB);
    prefix_sum_block<<<1, TPB>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 8, TPB = 256", 30, [] { run_case(8); });
    pz::add_test("size = 100, TPB = 256 (not a power of two)", 35, [] { run_case(100); });
    pz::add_test("size = 256, TPB = 256 (full block)", 35, [] { run_case(256); });
    return pz::run_all(argc, argv);
}
