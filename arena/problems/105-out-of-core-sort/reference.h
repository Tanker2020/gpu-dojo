// CPU reference for 105: ascending sort of uint32 (std::sort). The big test is checked by order + a multiset hash instead.
#include <cstdint>
#include <algorithm>
inline void reference(uint32_t* data, long long n) { std::sort(data, data + n); }
