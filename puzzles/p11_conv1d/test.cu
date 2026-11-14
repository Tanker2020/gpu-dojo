#include "harness.cuh"
#define TPB 8
#define MAX_CONV 8
#include "user_kernel.cu"

static void run_case(int a_size, int b_size) {
    auto a = pz::rand_ints(a_size, -9, 9, 5 + a_size);
    auto b = pz::rand_ints(b_size, -4, 4, 9 + b_size);
    std::vector<float> expected(a_size);
    for (int i = 0; i < a_size; ++i) {
        double s = 0;
        for (int j = 0; j < b_size && i + j < a_size; ++j) s += (double)a[i + j] * b[j];
        expected[i] = (float)s;
    }

    pz::DBuf<float> d_a(a), d_b(b), d_out(a_size);
    unsigned blocks = pz::ceil_div(a_size, TPB);
    pz::launch_info(blocks, TPB);
    pz::info("b_size", std::to_string(b_size));
    conv1d<<<blocks, TPB>>>(d_out.ptr(), d_a.ptr(), d_b.ptr(), a_size, b_size);
    pz::sync();

    pz::show("a", a);
    pz::show("b (filter)", b);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("a_size = 6, b_size = 3 (1 partial block)", 20, [] { run_case(6, 3); });
    pz::add_test("a_size = 15, b_size = 4 (2 blocks)", 25, [] { run_case(15, 4); });
    pz::add_test("a_size = 40, b_size = 8 (longest filter, 5 blocks)", 25, [] { run_case(40, 8); });
    pz::add_test("a_size = 10000, b_size = 7", 30, [] { run_case(10000, 7); }, true);
    return pz::run_all(argc, argv);
}
