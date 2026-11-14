Write a program that **counts the elements of an int array that are equal to `K`**: `count = #{ i : data[i] == K }`. The result is a single `int` written to `count[0]`.

Counting is the simplest reduction, and the first problem where many threads must combine their results. Think about how a million threads can contribute to one number without serializing.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `data` must not be modified. `count` is a single `int` whose initial contents are undefined: your code must set it.
- The result is an integer and is compared exactly. The count can reach `N` (up to 50 million), so use an integer counter.
## Constraints
- 1 ≤ N ≤ 100,000,000
- -1,000,000,000 ≤ data[i], K ≤ 1,000,000,000
- Performance is measured with N = 50,000,000 (values 0..9, K = 4, about 10 % of the elements match)
