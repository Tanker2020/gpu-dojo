"""The simple cache model behind the `tile-walk` visual. web/viz/tile_walk.js implements the same model; the browser
test compares its counters with this file's output.

Model (a teaching simplification, not a GPU simulator):
  - C = A * B with n x n matrices of floats, computed by (n/tile)^2 thread blocks of tile x tile threads, run one after
    another in row-major block order on one core with one cache.
  - Every thread-level load of A or B is one request. (Real GPUs merge the loads of a warp; this model does not.)
  - The cache is fully associative with LRU replacement. A line holds `line` consecutive floats. A and B are laid out
    row-major, B starting right after A.
  - naive: for each k, every thread (row-major thread order) loads A[row][k], then B[k][col].
  - tiled: for each tile step t, every thread loads one element of the A tile and one of the B tile (into shared
    memory, so later reads of the tile are not global requests).
"""
from collections import OrderedDict


def trace(n, tile, mode):
    """Yield (block, step, address, matrix) for every global request, in order."""
    a_base, b_base = 0, n * n
    for by in range(n // tile):
        for bx in range(n // tile):
            if mode == "naive":
                for k in range(n):
                    for ty in range(tile):
                        for tx in range(tile):
                            row, col = by * tile + ty, bx * tile + tx
                            yield (by * (n // tile) + bx, k, a_base + row * n + k, "A")
                            yield (by * (n // tile) + bx, k, b_base + k * n + col, "B")
            else:
                for t in range(n // tile):
                    for ty in range(tile):
                        for tx in range(tile):
                            row, col = by * tile + ty, bx * tile + tx
                            yield (by * (n // tile) + bx, t, a_base + row * n + t * tile + tx, "A")
                            yield (by * (n // tile) + bx, t, b_base + (t * tile + ty) * n + col, "B")


def run(n, tile, line, cache_lines, mode):
    cache = OrderedDict()
    hits = misses = 0
    for _blk, _step, addr, _m in trace(n, tile, mode):
        ln = addr // line
        if ln in cache:
            hits += 1
            cache.move_to_end(ln)
        else:
            misses += 1
            cache[ln] = True
            if len(cache) > cache_lines:
                cache.popitem(last=False)
    return {"requests": hits + misses, "hits": hits, "misses": misses}


if __name__ == "__main__":
    import json
    import sys
    n, tile, line = 8, 4, 4
    for lines in (2, 4, 8, 16, 32):
        print(lines, "naive", run(n, tile, line, lines, "naive"), "tiled", run(n, tile, line, lines, "tiled"))
