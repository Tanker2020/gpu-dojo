#include "harness.cuh"
#define TPB 8
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::rand_ints(size, -9, 9, 1234 + size);
    std::vector<float> expected(size);
    for (int i = 0; i < size; ++i) {
        float s = a[i];
        if (i >= 1) s += a[i - 1];
        if (i >= 2) s += a[i - 2];
        expected[i] = s;
    }

    pz::DBuf<float> d_a(a), d_out(size);
    unsigned blocks = pz::ceil_div(size, TPB);
    pz::launch_info(blocks, TPB);
    pool3<<<blocks, TPB>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 8, TPB = 8 (1 block)", 25, [] { run_case(8); });
    pz::add_test("size = 20, TPB = 8 (3 blocks, last one partial)", 35, [] { run_case(20); });
    pz::add_test("size = 10000, TPB = 8 (1250 blocks)", 40, [] { run_case(10000); }, true);
    return pz::run_all(argc, argv);
}
