#!/usr/bin/env python3
"""Measures the numbers used in the V1 pilot lessons (p01, p08, p16) on THIS machine and writes
puzzles/<id>/data.json. Re-run it to refresh them:  python3 learning/measure/measure.py [--scratch DIR]

Each measurement carries what was measured, how, on which machine, and when. Lessons cite them by key
(`chart-measured`, `memory-path` and `tile-walk` blocks read this file through the lesson API)."""
import argparse
import datetime
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import cache_model  # noqa: E402


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"command failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def machine():
    gpu = sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"]).strip().split(", ")
    nvcc = re.search(r"release ([\d.]+)", sh(["nvcc", "--version"])).group(1)
    return {"gpu": gpu[0], "driver": gpu[1], "max_sm_clock": gpu[2], "nvcc": nvcc,
            "date": datetime.date.today().isoformat()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    tmp = Path(a.scratch or tempfile.mkdtemp(prefix="pz_measure_"))
    tmp.mkdir(parents=True, exist_ok=True)
    m = machine()
    p16 = ROOT / "puzzles" / "p16_matmul_tiled"

    # ---- latency + barrier (p08, p01 device facts)
    sh(["nvcc", "-O3", "-arch=native", "-o", str(tmp / "latency"), str(HERE / "latency.cu")])
    # 5 runs of the program; a level whose 5 values differ by more than 15% of the median is not trusted. Up to 3 attempts.
    for attempt in range(3):
        lats = [json.loads(sh([str(tmp / "latency")])) for _ in range(5)]
        lat = lats[2]
        L = {}
        for k in lat["latency"]:
            ns = sorted(r["latency"][k]["ns"] for r in lats); cy = sorted(r["latency"][k]["cycles"] for r in lats)
            L[k] = {**lat["latency"][k], "ns": ns[2], "cycles": cy[2], "ns_min": ns[0], "ns_max": ns[-1], "reliable": (ns[-1] - ns[0]) <= 0.15 * ns[2]}
        if all(v["reliable"] for v in L.values()):
            break
        print(f"attempt {attempt + 1}: unstable levels {[k for k, v in L.items() if not v['reliable']]}", file=sys.stderr)
    bar = []
    for bi, b in enumerate(lat["barrier"]):
        v = sorted(r["barrier"][bi]["cycles_per_barrier"] for r in lats)
        bar.append({**b, "cycles_per_barrier": v[2]})
    lat["barrier"] = bar
    names = {"shared": "Shared memory", "l1": "L1 cache", "l2": "L2 cache", "dram": "Global memory (DRAM)"}
    latency = {
        "what": "Time for one thread to complete one load, per memory level (dependent-load chain, so nothing overlaps)",
        "unit": "ns", "machine": m, "source": "learning/measure/latency.cu",
        "method": "The GPU is first woken with a 1-second busy kernel. One thread then follows a chain of 200000 dependent loads through a random cycle; median of 9 runs inside the program; the program is run 5 times, the value is the median of those 5 and min/max show the spread. "
                  "A level is marked not reliable if its 5 values differ by more than 15 percent. Shared: 8 KB. L1: 8 KB, normal loads. L2: 4 MB, one slot per 128-byte line, loads that skip L1. DRAM: 256 MB, one slot per line, loads that skip L1 (includes address-translation misses). "
                  "A separate probe (learning/measure/l2probe.cu) found the same L2 time, 102 ns, for random and sequential chains, for ld.cg and ld.cv, and for 64 KB to 4 MB (this program gets 107 to 111 ns; the 8 percent gap between the two programs is not explained); 16 MB gave 141 ns and 32 MB 236 ns.",
        "series": [{"key": k, "label": names[k], "value": L[k]["ns"], "min": L[k]["ns_min"], "max": L[k]["ns_max"], "reliable": L[k]["reliable"], "cycles": L[k]["cycles"],
                    "working_set_bytes": L[k]["working_set_bytes"]} for k in ("shared", "l1", "l2", "dram")],
    }
    barrier = {
        "what": "Cost of one __syncthreads() in a block of the given size",
        "unit": "cycles", "machine": m, "source": "learning/measure/latency.cu",
        "method": "One block runs 20000 loop iterations of a shared-memory write and read, with and without two barriers per "
                  "iteration; the difference divided by two; median of 9 runs; read from thread 0's clock64().",
        "series": [{"key": str(b["threads"]), "label": f"{b['threads']} threads", "value": b["cycles_per_barrier"]}
                   for b in lat["barrier"]],
    }
    device = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": "learning/measure/latency.cu",
              "max_threads_per_block": lat["max_threads_per_block"], "sms": lat["sms"], "warp_size": lat["warp_size"],
              "shared_per_block_bytes": lat["shared_per_block_bytes"], "l2_bytes": lat["l2_bytes"]}

    # ---- missing barrier (p08)
    sh(["nvcc", "-O3", "-arch=native", "-o", str(tmp / "nobarrier"), str(HERE / "nobarrier.cu")])
    nb = json.loads(sh([str(tmp / "nobarrier")]))["runs"]
    nobarrier = {
        "what": "Share of output values that are wrong when each block reverses its chunk through shared memory, with and without __syncthreads()",
        "unit": "% wrong", "machine": m, "source": "learning/measure/nobarrier.cu",
        "method": "50 launches of 4096 blocks; every output value is compared with the right answer. 'x threads, barrier removed' deletes only the __syncthreads() line of the reference solution.",
        "series": [{"key": f"{r['threads_per_block']}{'' if r['barrier'] else '_nobar'}", "label": f"{r['threads_per_block']} threads, " + ("barrier" if r["barrier"] else "barrier removed"),
                    "value": round(100.0 * r["wrong"] / r["values_checked"], 2), "wrong": r["wrong"], "values_checked": r["values_checked"]} for r in nb],
    }

    # ---- p16 matmul timings
    flags = ["nvcc", "-O3", "-arch=native", f'-DNAIVE_FILE="{p16 / "naive.cu"}"', f'-DSOLUTION_FILE="{p16 / "solution.cu"}"']
    runs = {}
    for variant, extra in (("default", []), ("cg", ["-Xptxas", "-dlcm=cg"])):
        exe = tmp / f"mm_{variant}"
        sh(flags[:3] + extra + flags[3:] + ["-o", str(exe), str(HERE / "matmul.cu")])
        reps = [json.loads(sh([str(exe), variant]))["results"] for _ in range(3)]
        agg = []
        for rows in zip(*reps):
            row = dict(rows[1])
            for f in ("naive_ms", "tiled_ms"):
                vals = sorted(r[f] for r in rows)
                row[f] = vals[1]; row[f + "_min"] = min(r[f + "_min"] for r in rows); row[f + "_max"] = max(r[f + "_max"] for r in rows)
            row["ratio_naive_over_tiled"] = round(row["naive_ms"] / row["tiled_ms"], 3)
            agg.append(row)
        runs[variant] = agg
        runs[variant + "_exe"] = exe
    by_n = lambda v, n: next(r for r in runs[v] if r["n"] == n)  # noqa: E731
    n = 1024
    times = {
        "what": f"Time of one {n} x {n} x {n} float matrix multiply (C = A * B) for the puzzle 15 naive kernel and the puzzle 16 tiled kernel",
        "unit": "ms", "machine": m, "source": "learning/measure/matmul.cu",
        "method": "Kernels are puzzles/p16_matmul_tiled/naive.cu and solution.cu, 16x16 blocks. CUDA events around 10 back-to-back "
                  "launches; median of 15 samples per program run; the program was run 3 times and the value is the median of those 3; min and max over all samples are the spread. Compiled with nvcc -O3. 'L1 off' rebuilds the same "
                  "kernel with -Xptxas -dlcm=cg, which stops global loads from being cached in L1.",
        "series": [
            {"key": "naive", "label": "Naive", "value": by_n("default", n)["naive_ms"], "min": by_n("default", n)["naive_ms_min"], "max": by_n("default", n)["naive_ms_max"]},
            {"key": "tiled", "label": "Tiled", "value": by_n("default", n)["tiled_ms"], "min": by_n("default", n)["tiled_ms_min"], "max": by_n("default", n)["tiled_ms_max"]},
            {"key": "naive_nol1", "label": "Naive, L1 off", "value": by_n("cg", n)["naive_ms"], "min": by_n("cg", n)["naive_ms_min"], "max": by_n("cg", n)["naive_ms_max"]},
            {"key": "tiled_nol1", "label": "Tiled, L1 off", "value": by_n("cg", n)["tiled_ms"], "min": by_n("cg", n)["tiled_ms_min"], "max": by_n("cg", n)["tiled_ms_max"]},
        ],
    }
    sizes = {
        "what": "Naive and tiled time at several sizes (n x n x n)", "unit": "ms", "machine": m, "source": "learning/measure/matmul.cu",
        "method": times["method"],
        "rows": [{"n": r["n"], "naive_ms": r["naive_ms"], "tiled_ms": r["tiled_ms"], "ratio_naive_over_tiled": r["ratio_naive_over_tiled"],
                  "naive_nol1_ms": by_n("cg", r["n"])["naive_ms"], "ratio_nol1": by_n("cg", r["n"])["ratio_naive_over_tiled"]} for r in runs["default"]],
    }

    # ---- p16 profile (Nsight Compute), if available
    profile = None
    try:
        prof = {}
        for variant in ("default", "cg"):
            for k in ("naive", "tiled"):
                out = sh(["ncu", "--metrics", "smsp__inst_executed_op_global_ld.sum,l1tex__t_sector_hit_rate.pct,dram__bytes_read.sum,"
                          "lts__t_sectors_srcunit_tex_op_read.sum,smsp__inst_executed_op_shared_ld.sum", "-k", f"regex:matmul_{k}",
                          "--launch-count", "1", str(runs[variant + "_exe"]), "x", str(n)])
                got = {}
                for line in out.splitlines():
                    mm = re.match(r"\s+(\S+)\s+(\S+)\s+([\d.,]+)$", line)
                    if mm and mm.group(1).startswith(("smsp", "l1tex", "dram", "lts")):
                        v = float(mm.group(3).replace(",", ""))
                        if mm.group(2) == "Mbyte":
                            v *= 1e6
                        got[mm.group(1)] = v
                prof[f"{k}{'_nol1' if variant == 'cg' else ''}"] = got
        profile = {
            "what": f"Nsight Compute counters for one {n}^3 launch", "machine": m, "source": "ncu on learning/measure/matmul.cu",
            "method": "ncu --metrics ... for one launch of each kernel. global_ld = warp-level global load instructions; "
                      "l1_hit_pct = L1 sector hit rate; l2_read_sectors = 32-byte sectors the L1 requested from L2; dram_read_bytes = bytes read from DRAM.",
            "rows": [{"key": k, "global_ld_instructions": v.get("smsp__inst_executed_op_global_ld.sum"),
                      "shared_ld_instructions": v.get("smsp__inst_executed_op_shared_ld.sum"),
                      "l1_hit_pct": v.get("l1tex__t_sector_hit_rate.pct"), "l2_read_sectors": v.get("lts__t_sectors_srcunit_tex_op_read.sum"),
                      "dram_read_bytes": v.get("dram__bytes_read.sum")} for k, v in prof.items()],
        }
    except (FileNotFoundError, SystemExit) as e:
        print("ncu unavailable, profile skipped:", e)

    # ---- cache model (simulated)
    sim_params = {"n": 8, "tile": 4, "line_floats": 4, "policy": "LRU, fully associative"}
    sim = {"what": "Hit and miss counts from the simple cache model in learning/measure/cache_model.py (SIMULATED, not measured on the GPU)",
           "simulated": True, "params": sim_params, "source": "learning/measure/cache_model.py",
           "by_cache_lines": {str(c): {"naive": cache_model.run(8, 4, 4, c, "naive"), "tiled": cache_model.run(8, 4, 4, c, "tiled")}
                              for c in (2, 4, 8, 16, 32)}}

    write(ROOT / "puzzles" / "p01_map" / "data.json", {"device": device})
    write(ROOT / "puzzles" / "p08_shared_reverse" / "data.json", {"device": device, "latency": latency, "barrier": barrier, "nobarrier": nobarrier})
    d16 = {"times": times, "sizes": sizes, "cache_sim": sim}
    if profile:
        d16["profile"] = profile
    write(p16 / "data.json", d16)


def write(path, measurements):
    path.write_text(json.dumps({"schema": 1, "measurements": measurements}, indent=1) + "\n")
    print("wrote", path)


main()
