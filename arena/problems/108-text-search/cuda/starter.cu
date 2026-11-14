#include <cuda_runtime.h>

// TODO: a kernel that counts the positions s in a chunk where the pattern matches text[s .. s+m).

// h_text: HOST pointer to PINNED memory, n bytes. h_pattern: HOST pointer, m bytes (1 <= m <= 64). h_count: HOST pointer, one long long.
// Count ALL occurrences of the pattern, overlapping ones included ("aa" occurs 3 times in "aaaa").
// The text is much larger than the device budget (128 MB), so process it in chunks - and think about matches that
// cross a chunk boundary: each match must be counted exactly once.
void solve(const char* h_text, long long n, const char* h_pattern, int m, long long* h_count) {
    // TODO
}
