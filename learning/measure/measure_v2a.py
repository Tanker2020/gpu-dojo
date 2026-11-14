#!/usr/bin/env python3
"""Measures the numbers used in the V2 batch 1 lessons (p02 to p07, p09) and writes puzzles/<id>/data.json.
  python3 learning/measure/measure_v2a.py [--scratch DIR]
Method as in measure.py: the program wakes the GPU first, each value is the median of 15 samples of back-to-back launches, the program
is run 5 times, the stored value is the median of the 5 and min/max show the spread. A value is marked not reliable if its 5 results
differ by more than 15 percent of the median; the whole set is retried up to 3 times. Run it with nothing else using the GPU."""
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
P = ROOT / "puzzles"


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
    m = med(vals)
    return (max(vals) - min(vals)) <= 0.15 * m


def aggregate_indexing(cmd):
    for attempt in range(3):
        runs = [json.loads(sh(cmd)) for _ in range(5)]
        out, bad = {}, []
        for k in range(len(runs[0]["items"])):
            its = [r["items"][k] for r in runs]
            vals = [i["ms"] for i in its]
            row = dict(its[2])
            row["ms"] = med(vals)
            row["ms_min"], row["ms_max"] = min(vals), max(vals)
            row["reliable"] = stable(vals)
            if "gbs" in row:
                row["gbs"] = round(med([i["gbs"] for i in its]), 1)
            if not row["reliable"]:
                bad.append(row["key"])
            out[row["key"]] = row
        if not bad:
            break
        print(f"attempt {attempt + 1}: unstable {bad}", file=sys.stderr)
    return runs[0], out


def series(items, keys_labels, scale=1.0, digits=4):
    s = []
    for key, label in keys_labels:
        r = items[key]
        e = {"key": key, "label": label, "value": round(r["ms"] * scale, digits), "min": round(r["ms_min"] * scale, digits), "max": round(r["ms_max"] * scale, digits), "reliable": r["reliable"]}
        for extra in ("gbs", "n", "threads_per_block", "blocks", "resident_blocks_per_sm", "resident_threads_per_sm", "bx", "by"):
            if extra in r:
                e[extra] = r[extra]
        s.append(e)
    return s


NCU_METRICS = "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct,smsp__inst_executed_op_global_ld.sum"


def ncu(exe, kernel_regex):
    """Nsight Compute counters for the first launch of a kernel: -> {l1_hit_pct, global_ld_instructions}. None if ncu is not available."""
    try:
        out = sh(["ncu", "--metrics", NCU_METRICS, "-k", f"regex:{kernel_regex}", "--launch-count", "1", str(exe)])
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
    a = ap.parse_args()
    tmp = Path(a.scratch or tempfile.mkdtemp(prefix="pz_measure_v2a_"))
    tmp.mkdir(parents=True, exist_ok=True)
    m = machine()
    method_common = ("The GPU is first woken with a busy kernel of about one second. Each value is the median of 15 samples, each sample the time of several back-to-back launches "
                     "measured with CUDA events. The program is run 5 times; the value is the median of those 5, min and max show the spread. A value is marked not reliable "
                     "if its 5 results differ by more than 15 percent. Compiled with nvcc -O3.")
    sh(["nvcc", "-O3", "-arch=native", f'-DP06_FILE="{P / "p06_blocks" / "solution.cu"}"', f'-DP07_FILE="{P / "p07_blocks_2d" / "solution.cu"}"', "-o", str(tmp / "indexing"), str(HERE / "indexing.cu")])
    first, it = aggregate_indexing([str(tmp / "indexing")])
    device = {"what": "Device properties reported by the CUDA runtime", "machine": m, "source": "learning/measure/indexing.cu",
              "sms": first["sms"], "l2_bytes": first["l2_bytes"], "max_threads_per_block": first["max_threads_per_block"], "memory_bus_bits": first["bus_bits"],
              "peak_gbs": first["peak_gbs"], "peak_gbs_how": "2 x memory clock x bus width / 8, from the values the driver reports (the theoretical peak, not a measurement)"}
    src = "learning/measure/indexing.cu"

    # ---- p02
    zip_n = it["add"]["n"]
    zip_m = {"what": f"Time of out[i] = a[i] + b[i] over {zip_n} floats, and the same kernel with extra multiply-adds on each sum before it is stored",
             "unit": "ms", "machine": m, "source": src, "n": zip_n,
             "method": method_common + " 256 threads per block, 5 launches per sample, arrays of 256 MB. The kernel is the puzzle's body with the global index from puzzle 6. 'GB/s' counts 12 bytes per element (two reads, one write). "
                       "The extra work is N dependent multiply-adds (v = v * 1.0001f + 0.5f) per element.",
             "series": series(it, [("add", "a + b"), ("add_16", "a + b, then 16 multiply-adds"), ("add_64", "a + b, then 64 multiply-adds"),
                                   ("add_256", "a + b, then 256 multiply-adds"), ("add_1024", "a + b, then 1024 multiply-adds")])}
    write("p02_zip", {"device": device, "zip": zip_m})

    # ---- p03
    guard_m = {"what": f"Time of out[i] = a[i] + 10 over {zip_n} floats, with and without the guard if (i < size)", "unit": "ms", "machine": m, "source": src, "n": zip_n,
               "method": method_common + f" 256 threads per block; {zip_n} is a multiple of 256, so no thread is out of range and the unguarded kernel is safe to run. 5 launches per sample.",
               "series": series(it, [("ten_guard", "With the guard"), ("ten_noguard", "Without the guard")])}
    write("p03_guards", {"device": device, "guard": guard_m})

    # ---- p04
    xy_m = {"what": "Time of out[idx] = a[idx] + 10 over an 8192 x 8192 float matrix (256 MB each way), with x as the column or x as the row", "unit": "ms", "machine": m, "source": src,
            "method": method_common + " 16 x 16 threads per block. 'x is the column' is puzzle 7's reference kernel. 'x is the row' is the same kernel with the roles of threadIdx.x and threadIdx.y swapped. 'GB/s' counts 8 bytes per element.",
            "series": series(it, [("x_col", "x is the column (the convention)"), ("x_row", "x is the row")])}
    write("p04_map_2d", {"device": device, "xy": xy_m})

    # ---- p05
    bc_m = {"what": "Time to fill an 8192 x 8192 float matrix (256 MB) with out[row][col] = a[col] + b[row], against a kernel that writes the same matrix from the indices alone and reads nothing", "unit": "ms", "machine": m, "source": src,
            "method": method_common + " 16 x 16 threads per block. The broadcast kernel is the puzzle's body with global indices. The 'write only' kernel stores (float)(col + row) and reads nothing. Each element of a and b is read 8192 times.",
            "series": series(it, [("broadcast_add", "broadcast_add (reads a and b)"), ("write_only", "Write only, no reads")])}
    prof5 = ncu(tmp / "indexing", "^bcast$")
    out5 = {"device": device, "bcast": bc_m}
    if prof5:
        out5["profile"] = {"what": "Nsight Compute counters for one launch of the broadcast kernel (8192 x 8192 output)", "machine": m, "source": "ncu on learning/measure/indexing.cu",
                           "method": "ncu --metrics l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct,smsp__inst_executed_op_global_ld.sum for the first launch of bcast. l1_hit_pct is the share of 32-byte sectors requested by global loads that the L1 cache already held.",
                           "rows": [{"key": "broadcast_add", **prof5}]}
    write("p05_broadcast", out5)

    # ---- p06
    def bs(lg, name):
        n = 1 << lg
        return {"what": f"Time of puzzle 6's add_ten_blocks over {n} floats for six block sizes", "unit": "µs" if lg == 20 else "ms", "machine": m, "source": src, "n": n,
                "method": method_common + f" The kernel is puzzles/p06_blocks/solution.cu, unmodified, launched with ceil({n} / block size) blocks. "
                          + ("The two arrays are 4 MiB each, so the data fits in the L2 cache and the loads do not wait for global memory; each sample is 200 launches. " if lg == 20 else "The two arrays are 64 MiB each, larger than the L2 cache (device.l2_bytes); each sample is 10 launches. ")
                          + "resident_threads_per_sm comes from cudaOccupancyMaxActiveBlocksPerMultiprocessor.",
                "series": series(it, [(f"n{lg}_t{t}", f"{t} threads per block") for t in (32, 64, 128, 256, 512, 1024)], 1000.0 if lg == 20 else 1.0, 2 if lg == 20 else 4)}
    write("p06_blocks", {"device": device, "blocksize_1m": bs(20, "1m"), "blocksize_16m": bs(24, "16m")})

    # ---- p07
    shape_m = {"what": "Time of puzzle 7's add_ten_2d_blocks over an 8192 x 8192 float matrix for six block shapes (x threads wide, y threads high, all 256 threads)", "unit": "ms", "machine": m, "source": src,
               "method": method_common + " The kernel is puzzles/p07_blocks_2d/solution.cu, unmodified. 5 launches per sample; 'GB/s' counts 8 bytes per element.",
               "series": series(it, [(f"shape_{x}x{y}", f"{x} x {y}") for x, y in ((32, 8), (16, 16), (8, 32), (4, 64), (2, 128), (1, 256))])}
    write("p07_blocks_2d", {"device": device, "shape": shape_m})

    # ---- p09
    sol = str(P / "p09_pooling" / "solution.cu")
    res = {}
    for tpb in (8, 256):
        sh(["nvcc", "-O3", "-arch=native", f"-DTPB={tpb}", f'-DSOLUTION_FILE="{sol}"', "-o", str(tmp / f"pool{tpb}"), str(HERE / "pool.cu")])
        for attempt in range(3):
            runs = [json.loads(sh([str(tmp / f"pool{tpb}")])) for _ in range(5)]
            keys = ["tile", "global"] + (["global256"] if tpb == 8 else [])
            ok = all(stable([r[k + "_ms"] for r in runs]) for k in keys)
            if ok:
                break
            print(f"attempt {attempt + 1}: pool{tpb} unstable", file=sys.stderr)
        assert all(r["mismatches"] == 0 for r in runs), "pool kernels disagree"
        res[tpb] = {k: {"ms": med([r[k + "_ms"] for r in runs]), "min": min(r[k + "_min"] for r in runs), "max": max(r[k + "_max"] for r in runs),
                        "reliable": stable([r[k + "_ms"] for r in runs])} for k in keys}
    pn = 1 << 26
    pool_m = {"what": f"Time of the sliding-window sum out[i] = a[i-2] + a[i-1] + a[i] over {pn} floats: the puzzle's shared-memory tile version against a version that reads its three inputs from global memory", "unit": "ms", "machine": m,
              "source": "learning/measure/pool.cu", "n": pn,
              "method": method_common + " The tile version is puzzles/p09_pooling/solution.cu, unmodified, compiled with TPB = 8 (the puzzle's value) and TPB = 256. The global version has no __shared__ and no barrier. "
                        "Both kinds are timed with the same threads per block, and the global version once more with 256. The outputs of the two versions were compared on every element and agree.",
              "series": [{"key": "tile_8", "label": "Shared tile, 8 threads per block", **{k: round(v, 4) if isinstance(v, float) else v for k, v in {"value": res[8]["tile"]["ms"], "min": res[8]["tile"]["min"], "max": res[8]["tile"]["max"]}.items()}, "reliable": res[8]["tile"]["reliable"]},
                         {"key": "global_8", "label": "Global memory only, 8 threads per block", "value": round(res[8]["global"]["ms"], 4), "min": round(res[8]["global"]["min"], 4), "max": round(res[8]["global"]["max"], 4), "reliable": res[8]["global"]["reliable"]},
                         {"key": "tile_256", "label": "Shared tile, 256 threads per block", "value": round(res[256]["tile"]["ms"], 4), "min": round(res[256]["tile"]["min"], 4), "max": round(res[256]["tile"]["max"], 4), "reliable": res[256]["tile"]["reliable"]},
                         {"key": "global_256", "label": "Global memory only, 256 threads per block", "value": round(res[8]["global256"]["ms"], 4), "min": round(res[8]["global256"]["min"], 4), "max": round(res[8]["global256"]["max"], 4), "reliable": res[8]["global256"]["reliable"]}]}
    out9 = {"device": device, "pool": pool_m}
    pg, pt = ncu(tmp / "pool256", "^pool3_global$"), ncu(tmp / "pool256", "^pool3$")
    if pg and pt:
        out9["profile"] = {"what": "Nsight Compute counters for one launch of each version (256 threads per block, 2^26 floats)", "machine": m, "source": "ncu on learning/measure/pool.cu",
                           "method": "ncu --metrics l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct,smsp__inst_executed_op_global_ld.sum for the first launch of each kernel. global_ld_instructions counts warp-level load instructions that read global memory. l1_hit_pct is the share of 32-byte sectors requested by global loads that the L1 cache already held.",
                           "rows": [{"key": "global", **pg}, {"key": "tile", **pt}]}
    write("p09_pooling", out9)


main()
