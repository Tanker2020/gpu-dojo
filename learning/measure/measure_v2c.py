#!/usr/bin/env python3
"""Measures the numbers used in the V2 batch 3 lessons (p18 to p23) and writes puzzles/<id>/data.json.
  python3 learning/measure/measure_v2c.py [--scratch DIR] [--skip-checks] [--only 18,19] [--refresh-checks]

Programs: learning/measure/v2c/*.cu (they include the puzzle's own solution.cu and naive.cu). Wrong solutions: learning/measure/v2c/mistakes/.
Timings: the GPU is woken first, each value is the median of 15 samples of back-to-back launches (CUDA events), the program is run 5 times, the stored
value is the median of the 5 and min/max show the spread. A value is marked not reliable if its 5 results differ by more than 15 percent; the set is
retried up to 3 times. Counters (Nsight Compute) and the values read back from the GPU come from one run each. Run it with nothing else using the GPU.
Checks: every file in learning/measure/v2c/mistakes/ is a wrong solution that was run through `python3 pz.py check --file` with a scratch PZ_WORKSPACE
(never workspace/); the verdicts and sanitizer lines are stored, and the lessons quote them."""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_v2b as b2  # noqa: E402  (helpers: sh, machine, med, stable, agg, run_check, repeat_until_stable)

ROOT, P = b2.ROOT, b2.P
V = HERE / "v2c"
sh, med, stable, agg, machine, repeat_until_stable, write = b2.sh, b2.med, b2.stable, b2.agg, b2.machine, b2.repeat_until_stable, b2.write

CHECKS = {
    "p18_reduce_sum": [("no_loop", "No grid-stride loop: each thread adds one element"), ("no_barrier", "No barrier before the first warp reads the warp sums"),
                       ("drop_last", "The loop stops one element early"), ("unguarded_lane", "Lanes 8 to 31 read warp_sums[lane] past the end of the array"),
                       ("atomic_thread", "One atomicAdd per thread, no shuffles"), ("atomic_warp", "One atomicAdd per warp, no shared memory")],
    "p19_filter": [("early_return", "Threads past the end return before the ballot"), ("rank_inclusive", "The rank counts the thread itself"),
                   ("no_barrier", "No barrier between the warp counts and their use"), ("no_warp_offset", "The warp offset is missing from the slot"),
                   ("warp_level", "A correct solution with one atomic per warp, no shared memory")],
    "p20_transpose": [("no_swap", "The block indices are not swapped for the output tile"), ("no_transposed_read", "The tile is read in the orientation it was written"),
                      ("no_barrier", "No barrier between filling the tile and reading it"), ("no_padding", "tile[32][32] without padding")],
    "p21_histogram": [("plain_increment", "local[x] += 1 in the private histogram, no atomic"), ("plain_global", "bins[x] += 1 in global memory, no atomic"),
                      ("no_zero_barrier", "No barrier after zeroing the private histogram"), ("no_count_barrier", "No barrier between counting and merging")],
    "p22_softmax": [("no_max", "exp of the raw score, no maximum subtracted"), ("max_from_zero", "The running maximum starts at 0"),
                    ("no_scratch_barrier", "No barrier before the scratch array is reused"), ("early_return", "Threads without a column return early")],
    "p23_wmma_gemm": [("no_guard", "Warps whose tile is outside C do not return"), ("b_col_major", "matrix_b declared col_major"),
                      ("wrong_ldm", "The leading dimension of A is N, not K"), ("half_acc", "Half accumulator instead of float")],
}


def run_checks(pid, m, ws):
    rows = []
    for key, label in CHECKS[pid]:
        f = V / "mistakes" / f"{pid[:3]}_{key}.cu"
        r = b2.run_check(pid, f, ws)
        rows.append({"key": key, "label": label, "file": f"learning/measure/v2c/mistakes/{f.name}", **r})
        print(f"  {pid} {key}: {r['tests_passed']}/{r['tests_total']} tests, {r['sanitizer']}")
    return {"what": "Wrong solutions run through `python3 pz.py check --file`: how many of the puzzle's tests each passes and what the sanitizers say", "machine": m,
            "source": "learning/measure/v2c/mistakes/ and pz.py check",
            "method": "Each file in learning/measure/v2c/mistakes/ is a copy of the reference solution with one likely mistake. It was checked with the puzzle's own tests and sanitizers (nvcc -O2 -lineinfo). "
                      "The check ran once per file; the verdicts of a race can change between runs.", "rows": rows}


def build(tmp, name, src, pid, flags=("-O3",), extra=()):
    cmd = ["nvcc", *flags, "-std=c++17", "-arch=native", *extra, f'-DSOLUTION_FILE="{P / pid / "solution.cu"}"', f'-DNAIVE_FILE="{P / pid / "naive.cu"}"', "-o", str(tmp / name), str(V / src)]
    sh(cmd)
    return str(tmp / name)


def runs_json(exe, n=5):
    return [json.loads(sh([exe])) for _ in range(n)]


def ncu(exe, args, metrics, regex, launch_count=None):
    """-> {kernel name: {metric: value}} for the first launch of every kernel matching regex (or the first launch_count launches)."""
    lc = ["--launch-count", str(launch_count)] if launch_count else []
    out = sh(["ncu", "--metrics", ",".join(metrics), "-k", f"regex:{regex}", *lc, str(exe), *args])
    res, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"\s{2}(\w+)\(", line)
        if m:
            cur = m.group(1)
            res.setdefault(cur, {})
            continue
        m = re.match(r"\s{4}(\S+)\s+(?:\S+\s+)?([\d.,]+)$", line)
        if m and cur and m.group(1) in metrics:
            res[cur].setdefault(m.group(1), float(m.group(2).replace(",", "")))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--refresh-checks", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated puzzle numbers, e.g. 18,19")
    a = ap.parse_args()
    tmp = Path(a.scratch or tempfile.mkdtemp(prefix="pz_measure_v2c_"))
    tmp.mkdir(parents=True, exist_ok=True)
    ws = tmp / "ws"
    ws.mkdir(exist_ok=True)
    m = machine()
    only = set(a.only.split(",")) if a.only else None
    want = lambda n: only is None or str(n) in only
    if a.refresh_checks:
        for pid in CHECKS:
            if want(pid[1:3]):
                f = P / pid / "data.json"
                d = json.loads(f.read_text())
                d["measurements"]["checks"] = run_checks(pid, m, ws)
                f.write_text(json.dumps(d, indent=1) + "\n")
                print("updated checks in", f)
        return
    common = ("The GPU is first woken with a busy kernel of about one second. Each value is the median of 15 samples, each sample the time of several back-to-back launches measured "
              "with CUDA events. The program is run 5 times; the value is the median of those 5, min and max show the spread. A value is marked not reliable if its 5 results differ by more than 15 percent. Compiled with nvcc -O3.")

    def meas(what, unit, source, method, series, **extra):
        return {"what": what, "unit": unit, "machine": m, "source": source, "method": method, "series": series, **extra}

    def device(src, peak, sms=None):
        d = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": src, "peak_gbs": peak,
             "peak_gbs_how": "2 x memory clock x bus width / 8, from the values the driver reports (the theoretical peak, not a measurement)"}
        if sms:
            d["sms"] = sms
        return d

    def finish(pid, out):
        if not a.skip_checks:
            out["checks"] = run_checks(pid, m, ws)
        write(pid, out)

    # ================================================================ p18
    if want(18):
        pid = "p18_reduce_sum"
        exe = build(tmp, "reduce18", "reduce18.cu", pid)
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x[k + "_ms"] for x in r]) for k in ("block", "warp", "thread", "elem")) and
                                 all(stable([x["grid"][j]["t_ms"] for x in r]) for j in range(9)))
        n, peak = rs[0]["n"], rs[0]["peak_gbs"]
        gb = lambda ms: round(4.0 * n / (ms * 1e-3) / 1e9, 0)
        labels = [("block", "One atomic per block (the reference)"), ("warp", "One atomic per warp"), ("thread", "One atomic per thread"), ("elem", "One atomic per element (naive.cu)")]
        series = []
        for k, lb in labels:
            v = agg([x[k + "_ms"] for x in rs], 1, 4)
            series.append({"key": k, "label": lb, **v, "gbs": gb(v["value"])})
        blocks = 1024
        atomics = {"block": blocks, "warp": blocks * 8, "thread": blocks * 256, "elem": n}
        for s in series:
            s["atomics"] = atomics[s["key"]]
        variants = meas(f"Time of a sum of {n} floats (zero-mean random numbers) with {blocks} blocks of 256 threads, for four ways to combine the partial sums", "ms", "learning/measure/v2c/reduce18.cu",
                        common + " 5 launches per sample, each with the memset of out that the puzzle's benchmark includes. 'block' is puzzles/p18_reduce_sum/solution.cu, unmodified; 'elem' is naive.cu, unmodified. "
                        "'warp' and 'thread' are the reference's loop followed by one atomicAdd per warp (after the shuffle tree) or per thread (right after the loop). 'atomics' counts atomicAdd calls issued, computed from the launch (not measured); "
                        "'gbs' is 4 bytes per element divided by the time. All four results were compared with a double-precision sum.", series, n=n, blocks=blocks)
        gs = []
        for j, g in enumerate(rs[0]["grid"]):
            v = agg([x["grid"][j]["t_ms"] for x in rs], 1, 4)
            gs.append({"key": str(g["blocks"]), "label": f"{g['blocks']} blocks" + (" (one element per thread, no loop)" if g["blocks"] == (n + 255) // 256 else ""), **v, "blocks": g["blocks"], "gbs": gb(v["value"])})
        grid = meas(f"Time of the reference reduce_sum on {n} floats for different numbers of blocks of 256 threads", "ms", "learning/measure/v2c/reduce18.cu",
                    common + " The kernel is unmodified; only the number of blocks in the launch changes. The GPU has " + str(rs[0]["sms"]) + " streaming multiprocessors.", gs, sms=rs[0]["sms"])
        rep = {"what": "The float result of 40 runs on the same input, for four variants, against the sum in double precision", "machine": m, "source": "learning/measure/v2c/reduce18.cu",
               "method": "The program ran each variant 40 times on the same data (1024 blocks) and counted the different float results. The program was run 5 times; the 5 runs are in 'runs'.",
               "tolerance": rs[0]["repeat"]["tolerance"], "expected_sum": rs[0]["expected_sum"], "abs_sum": rs[0]["abs_sum"],
               "runs": [{k: x["repeat"][k] for k in ("block", "warp", "thread", "elem")} for x in rs],
               "distinct_block": max(x["repeat"]["block"]["distinct"] for x in rs), "distinct_elem": min(x["repeat"]["elem"]["distinct"] for x in rs),
               "worst_error_elem": max(x["repeat"]["elem"]["worst_abs_error"] for x in rs), "worst_error_block": max(x["repeat"]["block"]["worst_abs_error"] for x in rs)}
        out = {"device": device("learning/measure/v2c/reduce18.cu", peak, rs[0]["sms"]), "variants": variants, "grid": grid, "repeat": rep}
        finish(pid, out)

    # ================================================================ p19
    if want(19):
        pid = "p19_filter"
        exe = build(tmp, "filter19", "filter19.cu", pid, flags=("-O3", "-lineinfo"))
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["variants"][j]["t_ms"] for x in r]) for j in range(3)))
        assert all(v["wrong"] == 0 for r in rs for v in r["variants"]), "a variant gave a wrong result"
        n, kept, peak = rs[0]["n"], rs[0]["kept"], rs[0]["peak_gbs"]
        prof = ncu(tmp / "filter19", ["ncu"], ["l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum"], "^filter_")
        reqs = {"elem": prof["filter_naive"], "warp": prof["filter_warp"], "block": prof["filter_positive"]}
        series = []
        for j, (k, lb) in enumerate([("elem", "One atomic per kept element in the source (naive.cu)"), ("warp", "One atomic per warp, written by hand"), ("block", "One atomic per block (the reference)")]):
            v = agg([x["variants"][j]["t_ms"] for x in rs], 1, 4)
            series.append({"key": k, "label": lb, **v, "gbs": round((4.0 * n + 4.0 * kept) / (v["value"] * 1e-3) / 1e9, 0),
                           "atomic_requests": int(reqs[k]["l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum"] + reqs[k]["l1tex__t_requests_pipe_lsu_mem_global_op_red.sum"])})
        variants = meas(f"Time of the filter on {n} floats, about half of them positive ({kept}), for three ways to reserve output slots", "ms", "learning/measure/v2c/filter19.cu",
                        common + " 3 launches per sample for the naive kernel and 10 for the others, each with the memset of count that the puzzle's benchmark includes. 'elem' is puzzles/p19_filter/naive.cu, unmodified; "
                        "'block' is solution.cu, unmodified; 'warp' is the first version in the lesson (ballot, popcount, one atomic by the lowest kept lane, shuffle). 'atomic_requests' is the number of warp-wide atomic "
                        "instructions of the kernel (Nsight Compute, l1tex__t_requests_pipe_lsu_mem_global_op_atom plus _red, first launch). Every variant's output was checked: the same count and the same set of values as the input. "
                        "'gbs' counts 4 bytes read per element and 4 bytes written per kept element.", series, n=n, kept=kept, blocks=n // 256, warps=n // 32)
        r0 = rs[0]["variants"]
        order = {"what": "How the output of each variant is ordered compared with the input", "machine": m, "source": "learning/measure/v2c/filter19.cu",
                 "method": "The input holds index + 1 in every kept position, so each output value says where it came from. The program walked the output and counted adjacent pairs that go backwards in the input. 'within_warp' and 'within_block' count such pairs "
                           "whose two values come from the same warp or the same block. Counts are from one run (5 runs gave the counts in 'runs'; they vary slightly because the order in which blocks reach the atomic varies).",
                 "pairs": rs[0]["kept"] - 1, "blocks": n // 256, "series": []}
        for j, k in enumerate(("elem", "warp", "block")):
            order["series"].append({"key": k, "backwards": med([x["variants"][j]["descents"] for x in rs]), "within_warp": max(x["variants"][j]["descents_same_warp"] for x in rs),
                                    "within_block": max(x["variants"][j]["descents_same_block"] for x in rs), "backwards_min": min(x["variants"][j]["descents"] for x in rs),
                                    "backwards_max": max(x["variants"][j]["descents"] for x in rs)})
        out = {"device": device("learning/measure/v2c/filter19.cu", peak), "variants": variants, "order": order}
        finish(pid, out)

    # ================================================================ p20
    if want(20):
        pid = "p20_transpose"
        exe = build(tmp, "transpose20", "transpose20.cu", pid, flags=("-O3", "-lineinfo"))
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["variants"][j]["t_ms"] for x in r]) for j in range(4)) and stable([x["tput32_cycles"] for x in r]) and stable([x["chain32_cycles"] for x in r]))
        assert all(v["wrong"] == 0 for r in rs for v in r["variants"])
        N, peak = rs[0]["n"], rs[0]["peak_gbs"]
        series = []
        for j, (k, lb) in enumerate([("copy", "Plain copy, same launch (the speed limit)"), ("naive", "Naive: coalesced read, strided write"), ("unpadded", "Tiled, tile[32][32]"), ("padded", "Tiled, tile[32][33] (the reference)")]):
            v = agg([x["variants"][j]["t_ms"] for x in rs], 1, 4)
            series.append({"key": k, "label": lb, **v, "gbs": round(2.0 * 4 * N * N / (v["value"] * 1e-3) / 1e9, 0)})
        times = meas(f"Time to move a {N} x {N} float matrix (read once, written once)", "ms", "learning/measure/v2c/transpose20.cu",
                     common + " 20 launches per sample. 'naive' is puzzles/p20_transpose/naive.cu and 'padded' is solution.cu, both unmodified; 'copy' and 'unpadded' are written in the program. Every output was compared with the expected matrix on every element. "
                     "'gbs' is 8 bytes per element (one read, one write) divided by the time.", series, n=N)
        prof = ncu(tmp / "transpose20", ["ncu"], ["l1tex__t_requests_pipe_lsu_mem_global_op_st.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
                                                  "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", "sm__sass_inst_executed_op_shared_ld.sum"], "^(copy_kernel|transpose)")
        rows = []
        for k, kn in (("copy", "copy_kernel"), ("naive", "transpose_naive"), ("unpadded", "transpose_unpadded"), ("padded", "transpose")):
            c = prof[kn]
            row = {"key": k, "store_requests": int(c["l1tex__t_requests_pipe_lsu_mem_global_op_st.sum"]), "store_sectors": int(c["l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"]),
                   "load_requests": int(c["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"]), "load_sectors": int(c["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]),
                   "shared_load_instructions": int(c["sm__sass_inst_executed_op_shared_ld.sum"]), "shared_load_wavefronts": int(c["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"])}
            row["store_sectors_per_request"] = round(row["store_sectors"] / row["store_requests"], 1)
            row["load_sectors_per_request"] = round(row["load_sectors"] / row["load_requests"], 1)
            if row["shared_load_instructions"]:
                row["wavefronts_per_shared_load"] = round(row["shared_load_wavefronts"] / row["shared_load_instructions"], 1)
            rows.append(row)
        profile = {"what": "Nsight Compute counters for one launch of each kernel on the matrix of the timing", "machine": m, "source": "ncu on learning/measure/v2c/transpose20.cu",
                   "method": "ncu --metrics l1tex__t_requests_pipe_lsu_mem_global_op_st/ld, l1tex__t_sectors_pipe_lsu_mem_global_op_st/ld (32-byte sectors requested per warp-wide instruction), "
                             "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld and sm__sass_inst_executed_op_shared_ld (a shared-memory load that cannot be served in one pass needs several wavefronts), first launch of each kernel. "
                             "The wavefront count includes a few percent of other shared-memory traffic, so a conflict-free load shows slightly above 1.", "rows": rows}
        chains = {"what": "Clock cycles for one warp-wide shared-memory load when the 32 lanes read a column of tile[32][32] or of tile[32][33]", "machine": m, "source": "learning/measure/v2c/transpose20.cu",
                  "unit": "cycles", "method": "'latency': one warp runs 16384 loads in a row, each address depending on the previous load, and reads clock64() before and after (median of 30 launches, divided by the loads). "
                  "'throughput': 8 warps (256 threads, one block) issue independent column loads; cycles = clock64 time of the block divided by the loads per warp times 8 warps. The program was run 5 times; the value is the median of those 5.",
                  "series": [{"key": "latency_32", "label": "Latency, tile[32][32]", **agg([x["chain32_cycles"] for x in rs], 1, 1)}, {"key": "latency_33", "label": "Latency, tile[32][33]", **agg([x["chain33_cycles"] for x in rs], 1, 1)},
                             {"key": "throughput_32", "label": "Cycles per load, 8 warps, tile[32][32]", **agg([x["tput32_cycles"] for x in rs], 1, 1)}, {"key": "throughput_33", "label": "Cycles per load, 8 warps, tile[32][33]", **agg([x["tput33_cycles"] for x in rs], 1, 1)}]}
        finish(pid, {"device": device("learning/measure/v2c/transpose20.cu", peak), "times": times, "profile": profile, "chains": chains})

    # ================================================================ p21
    if want(21):
        pid = "p21_histogram"
        exe = build(tmp, "hist21", "hist21.cu", pid)
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["inputs"][j][k + "_ms"] for x in r]) for j in range(2) for k in ("naive", "private", "u32")) and
                                 all(stable([x["distinct"][j][k + "_ms"] for x in r]) for j in range(6) for k in ("naive", "private")))
        assert all(i["wrong_naive"] == 0 and i["wrong_private"] == 0 and i["wrong_u32"] == 0 for r in rs for i in r["inputs"]) and all(d["wrong"] == 0 for r in rs for d in r["distinct"])
        n, peak = rs[0]["n"], rs[0]["peak_gbs"]
        series = []
        for j, name in enumerate(("uniform", "skewed")):
            for k, lb in (("naive", "global atomic per element"), ("private", "private histogram (the reference)"), ("u32", "private histogram, 4 bytes loaded per thread")):
                v = agg([x["inputs"][j][k + "_ms"] for x in rs], 1, 4)
                series.append({"key": f"{k}_{name}", "label": f"{lb}, {'uniform bytes' if name == 'uniform' else '90% one value'}", **v, "gbs": round(n / (v["value"] * 1e-3) / 1e9, 0)})
        times = meas(f"Time of the histogram of {n} bytes (64 MiB, larger than the L2 cache) with 512 blocks of 256 threads", "ms", "learning/measure/v2c/hist21.cu",
                     common + " 3 launches per sample for the naive kernel and 10 for the others, each with the memset of bins that the puzzle's benchmark includes. 'naive' is puzzles/p21_histogram/naive.cu and 'private' is solution.cu, both unmodified. "
                     "'u32' is the reference with each thread loading 4 bytes at once (written for this measurement). Skewed means 90 percent of the bytes are 77, as in the puzzle's test. The bins of every variant were compared with the exact counts on the CPU and agree. "
                     "'gbs' is 1 byte per element divided by the time.", series, n=n)
        dser = []
        for j, k in enumerate((1, 2, 4, 16, 64, 256)):
            nv, pv = agg([x["distinct"][j]["naive_ms"] for x in rs], 1, 3), agg([x["distinct"][j]["private_ms"] for x in rs], 1, 3)
            dser.append({"key": f"naive_{k}", "label": f"{k} different value{'s' if k > 1 else ''}, global atomic per element", **nv, "k": k})
        dser_p = [{"key": f"private_{k}", "label": f"{k} different values, private histogram", **agg([x["distinct"][j]["private_ms"] for x in rs], 1, 3), "k": k} for j, k in enumerate((1, 2, 4, 16, 64, 256))]
        contention = meas(f"Time of the naive histogram of {n} bytes when the bytes take only k different values (the same bytes % k), and of the reference", "ms", "learning/measure/v2c/hist21.cu",
                          common + " Uniform random bytes reduced modulo k. 3 launches per sample for the naive kernel and 10 for the private one.", dser + dser_p, n=n)
        lost = {"what": "Increments lost when the count is not atomic: the sum of all bins after the run, against the number of bytes", "machine": m, "source": "learning/measure/v2c/hist21.cu", "n": n,
                "method": "'global': bins[x] = bins[x] + 1 in global memory. 'shared': the same on a private shared-memory copy, merged with atomicAdd. 512 blocks of 256 threads. Run 5 times; value is the median of the 5 sums, min and max show the spread. "
                          "Atomic versions always counted all n.", "series": []}
        for kind in ("global", "shared"):
            for j, name in enumerate(("uniform", "skewed")):
                vals = [x["inputs"][j][f"plain_{kind}_counted"] for x in rs]
                lostpct = [100.0 * (n - v) / n for v in vals]
                lost["series"].append({"key": f"{kind}_{name}", "label": f"{kind}, {name}", "counted": med(vals), "lost_pct": round(med(lostpct), 1), "lost_pct_min": round(min(lostpct), 1), "lost_pct_max": round(max(lostpct), 1)})
        hm = ["l1tex__t_requests_pipe_lsu_mem_global_op_red.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum", "sm__sass_inst_executed_op_shared_atom.sum"]
        prof = {**ncu(tmp / "hist21", [], hm, "^histogram_naive$", 1), **ncu(tmp / "hist21", [], hm, "^histogram$", 1)}
        profile = {"what": "Nsight Compute counters for one launch of the naive and the private histogram on uniform bytes (64 MiB)", "machine": m, "source": "ncu on learning/measure/v2c/hist21.cu",
                   "method": "ncu --metrics l1tex__t_requests_pipe_lsu_mem_global_op_red (warp-wide global atomic instructions; the compiler turns an atomicAdd whose result is unused into RED), "
                             "l1tex__t_sectors_pipe_lsu_mem_global_op_red, sm__sass_inst_executed_op_shared_atom (warp-wide shared-memory atomic instructions), first launch of each kernel.",
                   "rows": [{"key": "naive", "global_requests": int(prof["histogram_naive"]["l1tex__t_requests_pipe_lsu_mem_global_op_red.sum"]), "global_sectors": int(prof["histogram_naive"]["l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum"]),
                             "shared_atomics": int(prof["histogram_naive"]["sm__sass_inst_executed_op_shared_atom.sum"])},
                            {"key": "private", "global_requests": int(prof["histogram"]["l1tex__t_requests_pipe_lsu_mem_global_op_red.sum"]), "global_sectors": int(prof["histogram"]["l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum"]),
                             "shared_atomics": int(prof["histogram"]["sm__sass_inst_executed_op_shared_atom.sum"])}]}
        snippet = tmp / "bigbins.cu"
        snippet.write_text("__global__ void k(unsigned* bins) { __shared__ unsigned local[65536]; local[threadIdx.x] = 0; __syncthreads(); atomicAdd(&bins[0], local[threadIdx.x]); }\n")
        import subprocess
        r = subprocess.run(["nvcc", "-c", "-arch=native", "-o", str(tmp / "bigbins.o"), str(snippet)], capture_output=True, text=True)
        err = next((ln.strip() for ln in (r.stdout + r.stderr).splitlines() if "error" in ln or "too much" in ln), "")
        bigbins = {"what": "What nvcc says to a __shared__ array of 65536 unsigned ints (256 KiB), the private histogram for 65536 bins", "machine": m, "source": "nvcc on a one-line kernel", "returncode": r.returncode, "message": err}
        finish(pid, {"device": device("learning/measure/v2c/hist21.cu", peak), "times": times, "contention": contention, "lost": lost, "profile": profile, "bigbins": bigbins})

    # ================================================================ p22
    if want(22):
        pid = "p22_softmax"
        exe = build(tmp, "softmax22", "softmax22.cu", pid)
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["variants"][j]["t_ms"] for x in r]) for j in range(4)))
        assert all(r["numerics"] == rs[0]["numerics"] for r in rs), "the values read back from the GPU changed between runs"
        peak = rs[0]["peak_gbs"]
        N = 4096
        series = []
        for j, (k, lb) in enumerate([("naive", "Naive: one thread per row (naive.cu)"), ("reference", "Block per row: three passes (the reference)"), ("fast_exp", "Reference with __expf"), ("no_max_pass", "Reference without the maximum pass (wrong for large scores)")]):
            v = agg([x["variants"][j]["t_ms"] for x in rs], 1, 4)
            series.append({"key": k, "label": lb, **v, "gbs": round(2.0 * 4 * N * N / (v["value"] * 1e-3) / 1e9, 0), "max_diff_vs_reference": rs[0]["variants"][j]["max_diff_vs_reference"]})
        times = meas(f"Time of softmax over a {N} x {N} float matrix (scores in [-5, 5]; 64 MiB read, 64 MiB written)", "ms", "learning/measure/v2c/softmax22.cu",
                     common + " 3 launches per sample for the naive kernel and 20 for the others. 'naive' is puzzles/p22_softmax/naive.cu and 'reference' is solution.cu, both unmodified. 'fast_exp' and 'no_max_pass' are copies of the reference "
                     "with expf replaced by __expf, or with the maximum pass removed. 'max_diff_vs_reference' is the largest absolute difference of any output from the reference's output. 'gbs' is 8 bytes per element divided by the time.", series, n=N)
        numerics = {"what": "Softmax of the row [1, 2, 3] + s computed on the GPU in float, without subtracting the maximum ('plain') and with it ('stable'), for many values of s", "machine": m, "source": "learning/measure/v2c/softmax22.cu",
                    "method": "One thread per row computes e[j] = expf(x[j]), their sum, e[j] / sum; and the same with expf(x[j] - max). All in 32-bit float. The values are printed with 9 significant digits. The 5 program runs gave identical values. "
                              "'inf' and 'nan' are strings. 'key' is p<shift> for a shift >= 0 and n<-shift> for a negative one.", "rows": [{"key": (f"p{r['shift']}" if r["shift"] >= 0 else f"n{-r['shift']}"), **r} for r in rs[0]["numerics"]]}
        finish(pid, {"device": device("learning/measure/v2c/softmax22.cu", peak), "times": times, "numerics": numerics})

    # ================================================================ p23
    if want(23):
        pid = "p23_wmma_gemm"
        exe = build(tmp, "wmma23", "wmma23.cu", pid, extra=["-lcublas"])
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["times"][k + "_ms"] for x in r]) for k in ("wmma", "naive", "cublas")))
        assert all(r["layout"] == rs[0]["layout"] for r in rs), "the layout changed between runs"
        assert all(r["precision"] == rs[0]["precision"] for r in rs), "the errors changed between runs"
        peak = rs[0]["peak_gbs"]
        N = 2048
        tf = lambda ms: round(2.0 * N ** 3 / (ms * 1e-3) / 1e12, 1)
        series = []
        for k, lb in (("naive", "Naive: scalar half-to-float multiply-adds (naive.cu)"), ("wmma", "wmma_gemm, tiles loaded from global memory (the reference)"), ("cublas", "cublasGemmEx, half inputs, float accumulation")):
            v = agg([x["times"][k + "_ms"] for x in rs], 1, 4)
            series.append({"key": k, "label": lb, **v, "tflops": tf(v["value"])})
        times = meas(f"Time of C = A x B for {N} x {N} x {N} (17.2 GFLOP), half inputs and float output", "ms", "learning/measure/v2c/wmma23.cu",
                     common + " 10 launches per sample (3 for the naive kernel). 'naive' is puzzles/p23_wmma_gemm/naive.cu and 'wmma' is solution.cu, both unmodified, with the puzzle's launch (128 threads per block). 'cublas' is cublasGemmEx from "
                     "the CUDA toolkit with CUBLAS_COMPUTE_32F and default algorithm. 'tflops' is 2 x N^3 divided by the time. The cuBLAS output and the reference's output were compared on every element: the largest difference was "
                     + str(rs[0]["times"]["cublas_vs_wmma_max_diff"]) + ".", series, n=N)
        pr = rs[0]["precision"]
        errs = [("wmma_float_acc", "Tensor cores, float accumulator (the reference)"), ("scalar_float", "Scalar float multiply-adds (naive.cu)"), ("wmma_half_acc", "Tensor cores, half accumulator"), ("wmma_vs_unrounded_inputs", "Reference against the sum of the unrounded float inputs")]
        precision = {"what": f"Error of C = A x B for {N} x {N} x {N}, inputs uniform in [-1, 1], against a double-precision sum", "machine": m, "source": "learning/measure/v2c/wmma23.cu", "unit": "absolute error",
                     "method": f"The inputs were rounded to half (as the puzzle's test does). The reference result is the exact-order double sum of the rounded inputs, computed on the CPU for the first {pr['rows_checked']} rows of C ({pr['rows_checked'] * N} values). "
                               "'max' and 'mean' are over those values. The last row compares the reference kernel with the double sum of the UNROUNDED float inputs. The 5 program runs gave identical errors.",
                     "result_rms": pr["result_rms"], "result_max_abs": pr["result_max_abs"], "series": [{"key": k, "label": lb, "max": pr[k]["max"], "mean": pr[k]["mean"]} for k, lb in errs]}
        layout = {"what": "Which element of the 16 x 16 tile each lane holds in a wmma fragment, read back from the GPU", "machine": m, "source": "learning/measure/v2c/wmma23.cu", "computed": False,
                  "method": "One warp. A 16 x 16 matrix whose element at row r, column c holds the number 16 r + c is loaded with load_matrix_sync (row-major, ldm 16) into a matrix_a fragment, a matrix_b fragment (both half) and an accumulator fragment (float). "
                            "Each lane then writes fragment.x[i] for every i. 'a', 'b' and 'acc' list, for each lane, the numbers it holds (row = number / 16, column = number % 16). The layout is not part of the CUDA specification; this is what the sm_89 build above did, "
                            "identical in 5 runs. For matrix_a and matrix_b num_elements is 16 and x[8..15] repeat x[0..7].", **rs[0]["layout"]}
        finish(pid, {"device": device("learning/measure/v2c/wmma23.cu", peak), "times": times, "precision": precision, "layout": layout})


if __name__ == "__main__":
    main()
