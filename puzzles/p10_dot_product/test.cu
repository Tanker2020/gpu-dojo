#include "harness.cuh"
#define TPB 256
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::rand_ints(size, -9, 9, 11 + size);
    auto b = pz::rand_ints(size, -9, 9, 77 + size);
    double s = 0;
    for (int i = 0; i < size; ++i) s += (double)a[i] * b[i];
    std::vector<float> expected{(float)s};

    pz::DBuf<float> d_a(a), d_b(b), d_out(1);
    pz::launch_info(1, TPB);
    pz::info("threads without data", std::to_string(TPB - size));
    dot<<<1, TPB>>>(d_out.ptr(), d_a.ptr(), d_b.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::show("b", b);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 8, TPB = 256 (248 idle threads)", 30, [] { run_case(8); });
    pz::add_test("size = 200, TPB = 256 (not a power of two)", 35, [] { run_case(200); });
    pz::add_test("size = 256, TPB = 256 (full block)", 35, [] { run_case(256); });
    return pz::run_all(argc, argv);
}
