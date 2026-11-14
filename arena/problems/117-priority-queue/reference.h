// Host reference for 117: a max-priority queue over (score, id). Order: higher score first; equal scores -> LOWER id first.
#include <set>
#include <utility>
struct RefPQ {
    struct Cmp {
        bool operator()(const std::pair<float, int>& a, const std::pair<float, int>& b) const {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        }
    };
    std::set<std::pair<float, int>, Cmp> s;
    void push(const float* scores, const int* ids, int n) { for (int i = 0; i < n; ++i) s.insert({scores[i], ids[i]}); }
    // removes and returns the best min(k, size) items in order
    int pop(int k, int* ids, float* scores) {
        int c = 0;
        while (c < k && !s.empty()) { auto it = s.begin(); ids[c] = it->second; scores[c] = it->first; s.erase(it); ++c; }
        return c;
    }
    int size() const { return (int)s.size(); }
};
