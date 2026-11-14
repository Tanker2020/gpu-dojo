// Host reference for 111: the same API on std::unordered_map. Insertion is sequential, so when a key occurs several
// times in one batch (or in several batches) the LAST occurrence wins. Missing keys look up as (found = 0, value = 0).
#include <cstdint>
#include <unordered_map>
struct RefMap {
    std::unordered_map<uint32_t, uint32_t> m;
    void insert(const uint32_t* keys, const uint32_t* vals, int n) { for (int i = 0; i < n; ++i) m[keys[i]] = vals[i]; }
    void lookup(const uint32_t* keys, int n, uint32_t* vals, uint8_t* found) const {
        for (int i = 0; i < n; ++i) {
            auto it = m.find(keys[i]);
            found[i] = it != m.end(); vals[i] = it != m.end() ? it->second : 0;
        }
    }
    void erase(const uint32_t* keys, int n) { for (int i = 0; i < n; ++i) m.erase(keys[i]); }
    int size() const { return (int)m.size(); }
};
