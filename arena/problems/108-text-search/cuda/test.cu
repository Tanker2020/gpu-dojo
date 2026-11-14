#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const char* h_text, long long n, const char* h_pattern, int m, long long* h_count);

static uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Text over {a, b}: P(a) = thr/256. Then copies of the pattern are planted around every power-of-two boundary
// from 1 MiB to 64 MiB (any sensible chunk size is one of those): some cross it, some start at or just after it.
static void make_text(char* t, long long n, const std::string& pat, int thr, uint64_t seed, bool plant) {
    uint64_t s = seed;
    for (long long i = 0; i < n; i += 8) {
        uint64_t r = splitmix(s);
        for (int b = 0; b < 8 && i + b < n; ++b) t[i + b] = ((r >> (8 * b)) & 255) < (uint64_t)thr ? 'a' : 'b';
    }
    int m = (int)pat.size();
    if (plant && m >= 2)
        for (int sh = 20; sh <= 26; ++sh)
            for (long long j = 1; (j << sh) < n; ++j) {
                long long pos = (j & 1) ? (j << sh) - (1 + (j * 7 + sh) % (m - 1))   // odd j: starts before the boundary, crosses it
                                        : (j << sh) + (j * 5 + sh) % (m - 1);        // even j: starts at or just after it
                if (pos >= 0 && pos + m <= n) memcpy(t + pos, pat.data(), m);
            }
}

static void run_case(const std::string& name, long long n, const std::string& pat, int thr, bool plant, const std::string* lit = nullptr,
                     bool heavy = false) {
    arena::HostBuf<char> text(n, true), pb(pat.size(), true);
    if (lit) memcpy(text.p, lit->data(), n); else make_text(text.p, n, pat, thr, 31 + n, plant);
    memcpy(pb.p, pat.data(), pat.size());
    int m = (int)pat.size();
    long long exp = count_occurrences(text.p, n, pat.data(), m);
    long long got = -12345;
    pz::param("n", std::to_string(n)); pz::param("m", std::to_string(m));
    if (n <= 64) pz::show("h_text", std::vector<int>(text.p, text.p + n));
    arena::var("n", (double)n);
    arena::tracked(name, [&] { solve(text.p, n, pb.p, m, &got); });
    char b[200];
    snprintf(b, sizeof b, "count is %lld, expected %lld%s", got, exp, got == exp ? "" : (got < exp ? " (matches were lost: a boundary between chunks?)" : " (matches were counted twice?)"));
    pz::expect_true("h_count", got == exp, b);
    if (heavy) arena::bench_wall(name, (double)n, 0, [&] { solve(text.p, n, pb.p, m, &got); }, 5);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::string t1 = "abracadabra abracadabra", t2 = "aaaa";
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", (long long)t1.size(), "abra", 0, false, &t1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", (long long)t2.size(), "aa", 0, false, &t2); }, false, true);
    pz::add_test("n = 1, m = 1", 1, [] { std::string s = "a"; run_case("n = 1, m = 1", 1, "a", 0, false, &s); });
    pz::add_test("pattern longer than the text", 1, [] { std::string s = "abc"; run_case("pattern longer than the text", 3, "abcab", 0, false, &s); });
    pz::add_test("n = 100,003, pattern of 64 bytes", 1, [] { run_case("n = 100,003, pattern of 64 bytes", 100003, std::string(63, 'a') + "b", 250, false); });
    pz::add_test("n = 1,000,000, overlapping pattern", 1, [] { run_case("n = 1,000,000, overlapping pattern", 1000000, "abaab", 150, false); });
    pz::add_test("n = 70,000,003, matches across chunk boundaries", 1, [] { run_case("n = 70,000,003, matches across chunk boundaries", 70000003, std::string(11, 'a') + "b", 230, true); }, true);
    pz::add_test("n = 536,870,912 (512 MiB)", 1, [] { run_case("n = 536,870,912 (512 MiB)", 536870912LL, std::string(31, 'a') + "b", 230, true, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
