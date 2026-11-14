#!/usr/bin/env python3
"""Measures the numbers used in the V2 batch 2 lessons (p10 to p15 and p17) and writes puzzles/<id>/data.json.
  python3 learning/measure/measure_v2b.py [--scratch DIR] [--skip-checks]

Timings: the programs in learning/measure/v2b/ wake the GPU first; each value is the median of 15 samples of back-to-back launches (CUDA events),
the program is run 5 times, the stored value is the median of the 5 and min/max show the spread. A value is marked not reliable if its 5 results
differ by more than 15 percent of the median; the whole set is retried up to 3 times. Run it with nothing else using the GPU.
Checks: every file in learning/measure/v2b/mistakes/ is a wrong solution that was run through `python3 pz.py check --file` (with a scratch
PZ_WORKSPACE, never workspace/); the verdicts and the sanitizer lines are stored, and the lessons quote them."""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
P = ROOT / "puzzles"
V = HERE / "v2b"


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"command failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def machine():
    gpu = sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"]).strip().split(", ")
    nvcc = re.search(r"release ([\d.]+)", sh(["nvcc", "--version"])).group(1)
    return {"gpu": gpu[0], "driver": gpu[1], "max_sm_clock": gpu[2], "nvcc": nvcc, "date": datetime.date.today().isoformat()}


def write(pid, measurements):
    f = P / pid / "data.json"
    f.write_text(json.dumps({"schema": 1, "measurements": measurements}, indent=1) + "\n")
    print("wrote", f)


def med(v):
    v = sorted(v)
    return v[len(v) // 2]


def stable(vals):
    return (max(vals) - min(vals)) <= 0.15 * med(vals)


def build(tmp, name, src, extra=(), sol=None, flags=("-O3",)):
    cmd = ["nvcc", *flags, "-std=c++17", "-arch=native", *extra]
    if sol:
        cmd.append(f'-DSOLUTION_FILE="{P / sol}"')
    cmd += ["-o", str(tmp / name), str(V / src)]
    sh(cmd)
    return str(tmp / name)


def runs_json(cmd, n=5):
    return [json.loads(sh(cmd if isinstance(cmd, list) else [cmd])) for _ in range(n)]


def agg(vals, scale=1.0, digits=4):
    """value / min / max / reliable from the results of the 5 program runs."""
    return {"value": round(med(vals) * scale, digits), "min": round(min(vals) * scale, digits), "max": round(max(vals) * scale, digits), "reliable": stable(vals)}


def repeat_until_stable(fn, check, tries=3):
    for k in range(tries):
        out = fn()
        if check(out):
            return out
        print(f"attempt {k + 1}: unstable", file=sys.stderr)
    return out


# ---------------------------------------------------------------- pz.py check on the wrong solutions
def run_check(pid, f, ws):
    env = {**os.environ, "PZ_WORKSPACE": str(ws)}
    r = subprocess.run([sys.executable, str(ROOT / "pz.py"), "check", pid, "--file", str(f)], capture_output=True, text=True, env=env, timeout=600, cwd=str(ROOT))
    out = r.stdout
    tests, rules, san, score = [], [], {}, None
    lines = out.splitlines()
    for k, ln in enumerate(lines):
        m = re.match(r"\s+(PASS|FAIL)\s+(.*?)\s+\((\d+) pts\)", ln)
        if m:
            msg = ""
            if m.group(1) == "FAIL":
                j = k + 1
                parts = []
                while j < len(lines) and lines[j].startswith("       "):     # every line of the message, not only the first
                    parts.append(lines[j].strip())
                    j += 1
                msg = " | ".join(parts)[:900]
            tests.append({"name": m.group(2), "pass": m.group(1) == "PASS", "message": msg})
        m = re.match(r"\s+([✔✘]) rule: (.*)", ln)
        if m:
            rules.append({"ok": m.group(1) == "✔", "rule": m.group(2)})
        m = re.match(r"\s+compute-sanitizer (\w+): (.*)", ln)
        if m:
            san[m.group(1)] = m.group(2).strip()
        m = re.match(r"Score (\d+)/100", ln)
        if m:
            score = int(m.group(1))
    # the first sanitizer report line of the wrong solution, for the lessons that quote it
    first_report = ""
    for ln in lines:
        s = ln.strip()
        if re.match(r"(Error|Warning|Invalid|Potential|Program hit)", s) or "hazard detected" in s or s.startswith("Invalid"):
            first_report = s[:200]
            break
    perf = []
    for ln in lines:
        m = re.match(r"\s+perf (.+?): ([\d.]+) ms.*?\(reference ([\d.]+) ms \S+ ([a-z ]+)\)", ln)
        if m:
            perf.append({"name": m.group(1), "ms": float(m.group(2)), "reference_ms": float(m.group(3)), "tier": m.group(4).strip()})
    return {"tests_passed": sum(t["pass"] for t in tests), "tests_total": len(tests), "tests": tests, "rules": rules, "sanitizer": san, "score": score, "first_report": first_report, **({"perf": perf} if perf else {})}


CHECKS = {
    "p10_dot_product": [("divergent_barrier", "The barrier is inside the if"), ("stride_starts_at_tpb", "The first stride is 256, not 128"), ("no_zero_padding", "Threads without data store nothing"),
                        ("no_barrier_in_loop", "No barrier inside the loop"), ("no_first_barrier", "No barrier after the products are stored"), ("early_return", "Threads leave with return before the barrier")],
    "p11_conv1d": [("no_halo", "No right halo"), ("no_guard", "Loads past the end of a are not guarded"), ("no_barrier", "No __syncthreads()"), ("loop_to_max", "The loop runs to 8, not to b_size")],
    "p12_prefix_sum": [("single_barrier", "No barrier between the read and the write"), ("in_place", "In place: x[t] += x[t - offset]"), ("no_trailing_barrier", "No barrier after the write"),
                       ("barrier_in_if", "The barriers are inside the if"), ("no_padding", "Threads without data store nothing")],
    "p13_prefix_sum_blocks": [("adds_own_total", "add_offsets adds scanned_sums[b], not [b - 1]"), ("block_zero_adds", "Block 0 also adds"), ("no_chunk_total", "scan_blocks never writes the chunk total"), ("unguarded_add", "add_offsets has no i < size guard")],
    "p14_row_sum": [("one_column_per_thread", "Each thread reads only column t"), ("loop_step_one", "The loop step is 1, not 256"), ("reads_past_row", "The loop runs 256 columns too far"), ("wrong_order", "Reads down a column instead of along the row")],
    "p15_matmul_naive": [("swap_roles", "x is the row, y is the column"), ("no_guard", "No guard"), ("wrong_stride_b", "B is indexed with k * M + col"), ("wrong_stride_a", "A is indexed with row * N + k")],
    "p17_warp_sum": [("early_return", "Out-of-range threads return early"), ("offsets_up", "Offsets 1, 2, 4, 8, 16"), ("no_store_guard", "Lane 0 stores without the guard"), ("ballot_mask", "Mask from __ballot_sync"), ("xor", "__shfl_xor_sync instead of __shfl_down_sync"), ("wrong_slot", "Lane 0 stores to out[blockIdx.x]")],
}


def checks_measurement(pid, m, ws):
    rows = []
    for key, label in CHECKS[pid]:
        f = V / "mistakes" / f"{pid[:3]}_{key}.cu"
        r = run_check(pid, f, ws)
        rows.append({"key": key, "label": label, "file": f"learning/measure/v2b/mistakes/{f.name}", **r})
        print(f"  {pid} {key}: {r['tests_passed']}/{r['tests_total']} tests, {r['sanitizer']}")
    return {"what": "Wrong solutions run through `python3 pz.py check --file`: how many of the puzzle's tests each passes and what the sanitizers say", "machine": m, "source": "learning/measure/v2b/mistakes/ and pz.py check",
            "method": "Each file in learning/measure/v2b/mistakes/ is a copy of a likely mistake. It was checked with the puzzle's own tests and sanitizers (nvcc -O2 -lineinfo). The check ran once per file; the verdicts of a race can change between runs.", "rows": rows}


def ncu(exe, kernel_regex, args=()):
    metrics = "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct,smsp__inst_executed_op_global_ld.sum"
    try:
        out = sh(["ncu", "--metrics", metrics, "-k", f"regex:{kernel_regex}", "--launch-count", "1", str(exe), *args])
    except (FileNotFoundError, SystemExit) as e:
        print("ncu unavailable:", e)
        return None
    got = {}
    for line in out.splitlines():
        mm = re.match(r"\s+(\S+)\s+(\S+)\s+([\d.,]+)$", line)
        if mm:
            got[mm.group(1)] = float(mm.group(3).replace(",", ""))
    return {"l1_hit_pct": got.get("l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct"), "global_ld_instructions": got.get("smsp__inst_executed_op_global_ld.sum")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--refresh-checks", action="store_true", help="only re-run the pz.py check part and update the checks entry of each data.json")
    ap.add_argument("--only", default=None, help="comma-separated puzzle numbers to redo, e.g. 17 or 12,13")
    a = ap.parse_args()
    tmp = Path(a.scratch or tempfile.mkdtemp(prefix="pz_measure_v2b_"))
    tmp.mkdir(parents=True, exist_ok=True)
    ws = tmp / "ws"
    ws.mkdir(exist_ok=True)
    m = machine()
    if a.refresh_checks:
        for pid in CHECKS:
            if a.only and pid[1:3] not in a.only.split(","):
                continue
            f = P / pid / "data.json"
            d = json.loads(f.read_text())
            d["measurements"]["checks"] = checks_measurement(pid, m, ws)
            f.write_text(json.dumps(d, indent=1) + "\n")
            print("updated checks in", f)
        return
    only = set(a.only.split(",")) if a.only else None
    want = lambda n: only is None or str(n) in only
    common = ("The GPU is first woken with a busy kernel of about one second. Each value is the median of 15 samples, each sample the time of several back-to-back launches measured "
              "with CUDA events. The program is run 5 times; the value is the median of those 5, min and max show the spread. A value is marked not reliable if its 5 results differ by more than 15 percent. Compiled with nvcc -O3.")

    def meas(what, unit, source, method, series, **extra):
        return {"what": what, "unit": unit, "machine": m, "source": source, "method": method, "series": series, **extra}

    # ================================================================ p10
    if want(10):
        exe = build(tmp, "reduce", "reduce.cu", sol="p10_dot_product/solution.cu")
        runs = repeat_until_stable(lambda: runs_json(exe), lambda rs: stable([r["tree_cycles"] for r in rs]) and stable([r["serial_cycles"] for r in rs]))
        assert all(r["tree_result"] == r["expected"] == r["serial_result"] == r["solution_result"] for r in runs), "reduce results disagree"
        tree, ser = agg([r["tree_cycles"] for r in runs], 1, 0), agg([r["serial_cycles"] for r in runs], 1, 0)
        cyc = meas("Clock cycles one block needs from the start of the kernel body to the end, to add 256 products", "cycles", "learning/measure/v2b/reduce.cu",
                   "Thread 0 reads clock64() at the start and at the end of the kernel body, and the program takes the median of 200 launches. 'Tree' is the reference solution's body (256 threads, 9 barriers). 'One thread' is one thread that loads a[i] and b[i] "
                   "and adds the 256 products one after the other. Both use the same 256 numbers and give the same result. The run is repeated 5 times; the value is the median of those 5 medians. Compiled with nvcc -O3.",
                   [{"key": "tree", "label": "Tree: 256 threads and 9 barriers", **tree}, {"key": "serial", "label": "One thread adding 256 products in a row", **ser}], size=runs[0]["size"], barriers=9)
        launch = meas("Time of one whole launch (the kernel and its launch), 256 numbers", "µs", "learning/measure/v2b/reduce.cu", common + " 1000 launches per sample.",
                      [{"key": "tree", "label": "Tree: 256 threads", **agg([r["tree_launch_ms"] for r in runs], 1000, 2)}, {"key": "serial", "label": "One thread", **agg([r["serial_launch_ms"] for r in runs], 1000, 2)}])
        out = {"reduce": cyc, "launch": launch}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p10_dot_product", m, ws)
        write("p10_dot_product", out)

    # ================================================================ p11
    if want(11):
        res = {}
        for tpb in (8, 256):
            exe = build(tmp, f"conv{tpb}", "conv.cu", extra=[f"-DTPB={tpb}"], sol="p11_conv1d/solution.cu")
            keys = ["tile", "global"] + (["global256"] if tpb == 8 else [])
            rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x[k + "_ms"] for x in r]) for k in keys))
            assert all(r["mismatches"] == 0 for r in rs)
            res[tpb] = {k: agg([x[k + "_ms"] for x in rs]) for k in keys}
            n = rs[0]["n"]
        bytes_moved = n * 4 * 2
        def with_gbs(d):
            return {**d, "gbs": round(bytes_moved / (d["value"] * 1e-3) / 1e9, 0)}
        conv_series = [{"key": "tile_8", "label": "Shared tile, 8 threads per block", **with_gbs(res[8]["tile"])}, {"key": "global_8", "label": "Global memory only, 8 threads per block", **with_gbs(res[8]["global"])},
                       {"key": "tile_256", "label": "Shared tile, 256 threads per block", **with_gbs(res[256]["tile"])}, {"key": "global_256", "label": "Global memory only, 256 threads per block", **with_gbs(res[8]["global256"])}]
        conv = meas(f"Time of conv1d over {n} floats with an 8-tap filter: the puzzle's shared-memory version against a version that reads the signal and the filter from global memory", "ms", "learning/measure/v2b/conv.cu",
                    common + " 5 launches per sample. The tile version is puzzles/p11_conv1d/solution.cu, unmodified, compiled with TPB = 8 (the puzzle's value) and TPB = 256. The global version has no __shared__ and no barrier. "
                    "The outputs of the two versions were compared on every element and agree. 'gbs' counts 8 bytes per element (one read, one write) and ignores the repeated reads of neighbouring windows.",
                    conv_series, n=n, b_size=8)
        device = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": "learning/measure/v2b/conv.cu", "peak_gbs": rs[0]["peak_gbs"],
                  "peak_gbs_how": "2 x memory clock x bus width / 8, from the values the driver reports (the theoretical peak, not a measurement)"}
        out = {"device": device, "conv": conv}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p11_conv1d", m, ws)
        write("p11_conv1d", out)

    # ================================================================ p12
    if want(12):
        exe = build(tmp, "scan_race", "scan_race.cu", flags=("-O2", "-lineinfo"))
        rs = runs_json(exe, 3)
        labels = [("correct", "Read, barrier, write, barrier (the reference)"), ("single_barrier", "One barrier at the end of the round"), ("in_place", "In place, one barrier at the end of the round"),
                  ("no_trailing_barrier", "Read, barrier, write, no barrier after"), ("barrier_in_if", "Both barriers inside the if")]
        series = []
        for v, (key, label) in enumerate(labels):
            pct = [100.0 * w / rs[0]["values"] for r in rs for w in r["runs"][v]["wrong_values"]]
            sb = [r["runs"][v] for r in rs]
            series.append({"key": key, "label": label, "value": round(med(pct), 2), "min": round(min(pct), 2), "max": round(max(pct), 2), "reliable": True,
                           "single_block_runs_wrong": sum(s["single_block_runs_wrong"] for s in sb), "single_block_runs": sum(s["single_block_runs"] for s in sb)})
        race = meas("Share of the output values that are wrong, when the in-block scan of 256 numbers runs in 16384 blocks of 256 threads (4194304 numbers), compared with a scan on the CPU", "% of values wrong", "learning/measure/v2b/scan_race.cu",
                    "Random whole numbers 0 to 9. For each version the kernel ran 10 times in each of 3 program runs (30 values); the value is the median share, min and max are the extremes. The same kernel with ONE block of 256 threads, as the puzzle's own tests use, "
                    "was run 200 times per program run; 'single_block_runs_wrong' is how many of those 600 runs had any wrong value. The racy versions are compiled as separate kernels (nvcc -O2 -lineinfo, the flags the checker uses). The spread of a racy version between runs is large and is not a sign of a bad measurement.",
                    series, blocks=rs[0]["blocks"])
        n256 = 256
        adds = sum(n256 - o for o in (1, 2, 4, 8, 16, 32, 64, 128))
        counts = {"what": "Additions and barriers of the scan of 256 numbers, counted from the algorithm", "computed": True, "source": "computed from the loop in the reference solution (not measured)",
                  "hillis_steele_additions": adds, "hillis_steele_rounds": 8, "hillis_steele_barriers": 1 + 16, "sequential_additions": n256 - 1}
        out = {"race": race, "counts": counts}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p12_prefix_sum", m, ws)
        write("p12_prefix_sum", out)

    # ================================================================ p13
    if want(13):
        exe = build(tmp, "scan_blocks", "scan_blocks.cu", sol="p13_prefix_sum_blocks/solution.cu")
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x[k + "_ms"] for x in r]) for k in ("k1", "k2", "k3", "all")))
        assert all(r["wrong"] == 0 for r in rs)
        ks = meas(f"Time of the three launches of the two-level scan of {rs[0]['n']} numbers (the largest size the two-level scheme handles), one by one and together", "µs", "learning/measure/v2b/scan_blocks.cu",
                  common + " 200 launches per sample for the single kernels and 100 sequences of three launches per sample for the total. The kernels are puzzles/p13_prefix_sum_blocks/solution.cu, unmodified. The result was compared with a running sum on the CPU and agrees.",
                  [{"key": "k1", "label": "scan_blocks, 256 blocks", **agg([r["k1_ms"] for r in rs], 1000, 2)}, {"key": "k2", "label": "scan_blocks, 1 block (the totals)", **agg([r["k2_ms"] for r in rs], 1000, 2)},
                   {"key": "k3", "label": "add_offsets, 256 blocks", **agg([r["k3_ms"] for r in rs], 1000, 2)}, {"key": "all", "label": "All three, one after the other", **agg([r["all_ms"] for r in rs], 1000, 2)}],
                  n=rs[0]["n"], blocks=rs[0]["blocks"])
        out = {"kernels": ks}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p13_prefix_sum_blocks", m, ws)
        write("p13_prefix_sum_blocks", out)

    # ================================================================ p14
    if want(14):
        exe = build(tmp, "rowsum", "rowsum.cu", sol="p14_row_sum/solution.cu")
        keys = lambda r: [(i["shape"], k) for i in r["items"] for k in ("block_stride", "chunks")]
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["items"][j][k + "_ms"] for x in r]) for j in range(3) for k in ("block_stride", "chunks")))
        assert all(i["wrong"] == 0 for r in rs for i in r["items"])
        peak = rs[0]["peak_gbs"]
        device = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": "learning/measure/v2b/rowsum.cu", "sms": rs[0]["sms"], "peak_gbs": peak,
                  "peak_gbs_how": "2 x memory clock x bus width / 8, from the values the driver reports (the theoretical peak, not a measurement)"}
        series = []
        names = {"s512x4096": "512 rows of 4096 (the puzzle's largest test)", "s4096x4096": "4096 rows of 4096", "s4x16M": "4 rows of 16777216"}
        for j, it in enumerate(rs[0]["items"]):
            for k, kl in (("block_stride", "block-stride loop"), ("chunks", "each thread one piece of the row")):
                v = agg([x["items"][j][k + "_ms"] for x in rs], 1, 4)
                series.append({"key": f"{it['shape']}_{k}", "label": f"{names[it['shape']]}, {kl}", **v, "gbs": round(it["bytes"] / (v["value"] * 1e-3) / 1e9, 0), "rows": it["rows"], "cols": it["cols"], "bytes": it["bytes"]})
        rowsum = meas("Time of the puzzle's row_sum (one block of 256 threads per row) on three shapes, and of a version in which each thread sums one contiguous piece of the row", "ms", "learning/measure/v2b/rowsum.cu",
                      common + " 100 launches per sample for the 8 MB shape and 10 for the others. The block-stride kernel is puzzles/p14_row_sum/solution.cu, unmodified. In the other kernel thread t sums columns t * (cols / 256) up to the next piece, so neighbouring threads read addresses far apart. "
                      "Both kernels were compared with a sum on the CPU and agree. 'gbs' is the bytes of the matrix divided by the time; the 8 MB shape fits in the L2 cache, so its figure can exceed the memory bandwidth.", series)
        out = {"device": device, "rowsum": rowsum}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p14_row_sum", m, ws)
        write("p14_row_sum", out)

    # ================================================================ p15
    if want(15):
        exe = build(tmp, "naive_mm", "naive_mm.cu", sol="p15_matmul_naive/solution.cu")
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x["items"][j]["naive_ms"] for x in r]) for j in range(4)) and stable([x["items"][2]["xrow_ms"] for x in r]))
        assert all(r["items"][2]["mismatches"] == 0 for r in rs)
        device = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": "learning/measure/v2b/naive_mm.cu", "peak_gbs": rs[0]["peak_gbs"],
                  "peak_gbs_how": "2 x memory clock x bus width / 8, from the values the driver reports (the theoretical peak, not a measurement)"}
        series = []
        for j, N in enumerate((256, 512, 1024, 2048)):
            v = agg([x["items"][j]["naive_ms"] for x in rs], 1, 4)
            series.append({"key": str(N), "label": f"{N} x {N} x {N}", **v, "n": N, "gflops": round(2 * N ** 3 / (v["value"] * 1e-3) / 1e9, 0), "dram_bytes_if_every_load_missed": 2 * N ** 3 * 4})
        times = meas("Time of the puzzle's matmul_naive (reference solution, 16 x 16 threads per block) on square matrices", "ms", "learning/measure/v2b/naive_mm.cu",
                     common + " 50 launches per sample at 256 and 512, 10 at 1024 and 3 at 2048. The kernel is puzzles/p15_matmul_naive/solution.cu, unmodified. 'gflops' is 2 x N^3 divided by the time.", series)
        xrow = meas("Time of the naive kernel at 1024 x 1024 x 1024 with x as the column (the puzzle's convention) and with x as the row (the launch is swapped so the result is the same)", "ms", "learning/measure/v2b/naive_mm.cu",
                    common + " 10 launches per sample. The two results were compared on every element and are identical.",
                    [{"key": "x_col", "label": "x is the column (the convention)", **agg([x["items"][2]["naive_ms"] for x in rs], 1, 4)}, {"key": "x_row", "label": "x is the row", **agg([x["items"][2]["xrow_ms"] for x in rs], 1, 4)}])
        traffic = {"what": "Time to read every load of the 1024 x 1024 x 1024 naive kernel from global memory at the peak memory bandwidth, against the time the kernel took", "machine": m, "source": "computed from device.peak_gbs and times.series.1024",
                   "computed": True, "bytes": 2 * 1024 ** 3 * 4, "ms_at_peak": round(2 * 1024 ** 3 * 4 / (device["peak_gbs"] * 1e9) * 1e3, 2)}
        prof = ncu(exe, "^matmul_naive$", ["profile"])
        out = {"device": device, "times": times, "xrow": xrow, "traffic": traffic}
        if prof:
            out["profile"] = {"what": "Nsight Compute counters for one launch of matmul_naive (1024 x 1024 x 1024)", "machine": m, "source": "ncu on learning/measure/v2b/naive_mm.cu",
                              "method": "ncu --metrics l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct,smsp__inst_executed_op_global_ld.sum for the first launch of matmul_naive, run by the program in profiling mode. global_ld_instructions counts warp-level load instructions that read global memory. l1_hit_pct is the share of 32-byte sectors requested by global loads that the L1 cache already held.",
                              "rows": [{"key": "naive_1024", **prof, "n": 1024}]}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p15_matmul_naive", m, ws)
        write("p15_matmul_naive", out)

    # ================================================================ p17
    if want(17):
        exe = build(tmp, "warp", "warp.cu", sol="p17_warp_sum/solution.cu")
        rs = repeat_until_stable(lambda: runs_json(exe), lambda r: all(stable([x[k] for x in r]) for k in ("shfl_cycles", "add_cycles", "shared_load_cycles")) and
                                 all(stable([x["items"][j][k + "_ms"] for x in r]) for j in range(2) for k in ("shuffle", "shared")))
        assert all(r["lane_dump"] == rs[0]["lane_dump"] for r in rs), "lane dump is not deterministic"
        assert all(it["mismatches"] == 0 for r in rs for it in r["items"])
        lane = {"what": "The values of the 32 lanes of one warp after each of the five shuffles, read back from the GPU", "machine": m, "source": "learning/measure/v2b/warp.cu", "computed": False,
                "method": "One warp of 32 threads, each holding one whole number. The kernel runs v += __shfl_down_sync(0xffffffff, v, offset) or v += __shfl_xor_sync(0xffffffff, v, offset) and stores v after every shuffle. The five runs gave identical values.",
                **rs[0]["lane_dump"], "sum_of_input": sum(rs[0]["lane_dump"]["input"])}
        lat = meas("Clock cycles per dependent operation, for one warp", "cycles", "learning/measure/v2b/warp.cu",
                   "One warp runs 16384 operations in a row, each using the result of the one before, and reads clock64() before and after; the program takes the median of 30 launches and divides by the number of operations. Shuffle: __shfl_xor_sync. Add: __fadd_rn. "
                   "Shared load: a chain of loads from a __shared__ array. The loop overhead is included in each figure. The program was run 5 times; the value is the median of those 5. Compiled with nvcc -O3.",
                   [{"key": "shfl", "label": "Shuffle (__shfl_xor_sync)", **agg([r["shfl_cycles"] for r in rs], 1, 1)}, {"key": "add", "label": "Floating-point add", **agg([r["add_cycles"] for r in rs], 1, 1)},
                    {"key": "shared", "label": "Load from shared memory", **agg([r["shared_load_cycles"] for r in rs], 1, 1)}])
        def ws_meas(lg, unit, scale, digits):
            ser = []
            for k, kl in (("shuffle", "Shuffles"), ("shared", "Shared memory and barriers")):
                jj = (20, 26).index(lg)
                ser.append({"key": k, "label": f"{kl}, 2^{lg} floats", **agg([x["items"][jj][k + "_ms"] for x in rs], scale, digits), "lg": lg})
            size = "4 MB, fits in the L2 cache" if lg == 20 else "256 MB, much larger than the L2 cache"
            return meas(f"Time to sum every warp's 32 floats over 2^{lg} floats ({size}): the puzzle's warp_sum (shuffles) against a version that does the same in shared memory with barriers", unit, "learning/measure/v2b/warp.cu",
                        common + f" {'200' if lg == 20 else '10'} launches per sample. The shuffle kernel is puzzles/p17_warp_sum/solution.cu, unmodified. The shared-memory kernel uses 256 threads per block, "
                        "and per warp a tree of five rounds with __syncthreads() after each. Both write the same ceil(n/32) sums, and the outputs were compared on every element and agree.", ser, n=1 << lg)
        wsum_small, wsum_large = ws_meas(20, "µs", 1000, 2), ws_meas(26, "ms", 1, 3)
        early_out = sh([str(tmp / "warp"), "early"])
        san = {}
        for tool in ("synccheck", "memcheck"):
            r = subprocess.run(["compute-sanitizer", "--tool", tool, str(tmp / "warp"), "early"], capture_output=True, text=True)
            mm = re.search(r"ERROR SUMMARY: (\d+) errors?", r.stdout + r.stderr)
            san[tool] = int(mm.group(1)) if mm else None
        early = {"what": "The early-return version of warp_sum (out-of-range threads return before the shuffles): results at four sizes and compute-sanitizer reports", "machine": m, "source": "learning/measure/v2b/warp.cu early",
                 "method": "The program runs the early-return kernel on sizes 32, 100, 1000 and 1048576 with the puzzle's launch (256 threads per block) and compares every warp sum with a sum on the CPU. The same program ran under compute-sanitizer --tool synccheck and --tool memcheck.",
                 "output": early_out.strip().splitlines(), "wrong_total": sum(int(re.search(r"(\d+) wrong", ln).group(1)) for ln in early_out.strip().splitlines()), "sanitizer_errors": san}
        out = {"lanes": lane, "latency": lat, "sum_small": wsum_small, "sum_large": wsum_large, "early": early}
        if not a.skip_checks:
            out["checks"] = checks_measurement("p17_warp_sum", m, ws)
        write("p17_warp_sum", out)


if __name__ == "__main__":
    main()
