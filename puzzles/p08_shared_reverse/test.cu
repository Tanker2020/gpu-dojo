#include "harness.cuh"
#define TPB 8
#include "user_kernel.cu"

static void run_case(int size) {
    auto a = pz::arange(size, 1);
    std::vector<float> expected(size);
    for (int i = 0; i < size; ++i) {
        int blk = i / TPB, t = i % TPB;
        expected[i] = a[blk * TPB + (TPB - 1 - t)];
    }

    pz::DBuf<float> d_a(a), d_out(size);
    int blocks = size / TPB;
    pz::launch_info(blocks, TPB);
    pz::info("shared memory", std::to_string(TPB * sizeof(float)) + " bytes per block");
    block_reverse<<<blocks, TPB>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::expect_equal("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 8, TPB = 8 (1 block)", 25, [] { run_case(8); });
    pz::add_test("size = 64, TPB = 8 (8 blocks)", 35, [] { run_case(64); });
    pz::add_test("size = 8192, TPB = 8 (1024 blocks)", 40, [] { run_case(8192); }, true);
    return pz::run_all(argc, argv);
}
