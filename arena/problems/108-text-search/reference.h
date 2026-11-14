// CPU reference for 108: the number of (possibly overlapping) occurrences of pattern[0..m) in text[0..n), by KMP in O(n + m).
#include <vector>
#include <cstddef>
inline long long count_occurrences(const char* t, long long n, const char* p, int m) {
    if (m <= 0 || n < m) return 0;
    std::vector<int> fail(m, 0);
    for (int i = 1, k = 0; i < m; ++i) {
        while (k > 0 && p[i] != p[k]) k = fail[k - 1];
        if (p[i] == p[k]) ++k;
        fail[i] = k;
    }
    long long count = 0;
    for (long long i = 0, k = 0; i < n; ++i) {
        while (k > 0 && t[i] != p[k]) k = fail[k - 1];
        if (t[i] == p[k]) ++k;
        if (k == m) { ++count; k = fail[k - 1]; }
    }
    return count;
}
