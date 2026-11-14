#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const uint8_t* h_rgb, uint8_t* h_out, int H, int W, int T);

// A picture with edges: big checker cells plus small noise.
static std::vector<uint8_t> make_image(int H, int W, unsigned seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> v((size_t)H * W * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            bool cell = ((x / 37) + (y / 53)) & 1;
            for (int c = 0; c < 3; ++c) {
                int base = cell ? 200 - 20 * c : 40 + 30 * c;
                v[((size_t)y * W + x) * 3 + c] = (uint8_t)std::min(255, base + (int)(g() % 16));
            }
        }
    return v;
}

static void run_case(const std::string& name, int H, int W, int T, const std::vector<uint8_t>* lit = nullptr, bool heavy = false) {
    std::vector<uint8_t> img = lit ? *lit : make_image(H, W, 7 + H * 31 + W);
    size_t n = (size_t)H * W;
    std::vector<uint8_t> exp(n);
    reference(img.data(), exp.data(), H, W, T);
    arena::HostBuf<uint8_t> in(3 * n, false), out(n + 64, false);
    memcpy(in.p, img.data(), 3 * n);
    memset(out.p, 0x7F, n + 64);
    pz::param("H", std::to_string(H)); pz::param("W", std::to_string(W)); pz::param("T", std::to_string(T));
    if (n <= 64) pz::show("h_rgb", img, 1, 3 * W);
    arena::var("H", H); arena::var("W", W); arena::var("rgb_bytes", 3.0 * n); arena::var("out_bytes", (double)n);
    arena::tracked(name, [&] { solve(in.p, out.p, H, W, T); });
    std::vector<int> got(out.p, out.p + n), want(exp.begin(), exp.end());
    pz::expect_equal("h_out", got, want, H, W);
    bool canary = true;
    for (int i = 0; i < 64; ++i) canary &= (out.p[n + i] == 0x7F);
    pz::expect_true("h_out bounds", canary, canary ? "no writes past the end of h_out" : "something wrote past the end of h_out");
    if (heavy) arena::bench_wall(name, 4.0 * n, 0, [&] { solve(in.p, out.p, H, W, T); }, 7);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    // Example 1: a 3x4 image, left half dark, right half bright.
    std::vector<uint8_t> e1{10,10,10, 10,10,10, 250,250,250, 250,250,250,
                            10,10,10, 10,10,10, 250,250,250, 250,250,250,
                            10,10,10, 10,10,10, 250,250,250, 250,250,250};
    std::vector<uint8_t> e2{100,100,100};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 3, 4, 300, &e1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 1, 1, 0, &e2); }, false, true);
    pz::add_test("1 x 7", 1, [] { run_case("1 x 7", 1, 7, 50); });
    pz::add_test("5 x 1", 1, [] { run_case("5 x 1", 5, 1, 50); });
    pz::add_test("33 x 65 (not multiples of the block size)", 1, [] { run_case("33 x 65 (not multiples of the block size)", 33, 65, 200); });
    pz::add_test("301 x 517", 1, [] { run_case("301 x 517", 301, 517, 120); });
    pz::add_test("8192 x 8192 (192 MB image)", 1, [] { run_case("8192 x 8192 (192 MB image)", 8192, 8192, 300, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
