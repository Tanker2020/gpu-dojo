#!/usr/bin/env python3
"""Measures the numbers used in the Triton lessons T01-T16 and writes puzzles_triton/<id>/data.json.

  python3 learning/measure/measure_triton.py [--rounds 5] [--scratch DIR] [--skip-checks] [--puzzles id,id,...]

Runs learning/measure/triton/bench.py with the Triton environment's python (found through checker/system.py), `rounds` times per
measurement, each time in a fresh process. The stored value is the median of the rounds, min and max show the spread, and a value is marked
not reliable if its rounds differ by more than 15 percent of the median. first_launch uses an empty Triton cache directory every round.
`--puzzles` limits the run to some lessons; the others' data.json files are left untouched (the default is all sixteen).
Checks: every file in learning/measure/triton/mistakes/<puzzle>/ is a wrong solution that is run through `python3 pz.py check --track triton
--file` (scratch PZ_WORKSPACE and Triton cache, never workspace/); verdicts and messages are stored and the lessons quote them.
Run it with nothing else using the GPU."""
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
sys.path.insert(0, str(ROOT / "checker"))
import system  # noqa: E402

P = ROOT / "puzzles_triton"
ALL = ["t01_map", "t02_zip", "t03_masks", "t04_map2d", "t05_broadcast", "t06_block_size",
       "t07_reduce", "t08_pooling", "t09_prefix_sum", "t10_tile_dot", "t11_matmul", "t12_knobs",
       "t13_histogram", "t14_softmax", "t15_layernorm", "t16_attention"]
OLD = {"t01_map", "t02_zip", "t03_masks"}
CHECKS_WHAT = "Wrong solutions run through python3 pz.py check --track triton --file; the lessons quote these messages"
# Keep in step with KNOB_LABELS in learning/measure/triton/bench.py.
KNOB_LABELS = ["32 x 32 x 16, 4 warps, 3 stages", "64 x 64 x 16, 4 warps, 3 stages", "64 x 64 x 32, 4 warps, 3 stages",
               "64 x 64 x 64, 4 warps, 4 stages", "128 x 64 x 32, 8 warps, 3 stages", "128 x 128 x 32, 8 warps, 3 stages"]


def med(v):
    v = sorted(v)
    return v[len(v) // 2]


def run_bench(py, env, what, cache):
    e = {**env, "TRITON_CACHE_DIR": cache}
    r = subprocess.run([py, str(HERE / "triton" / "bench.py"), what], capture_output=True, text=True, env=e, timeout=900)
    for line in r.stdout.splitlines():
        if line.startswith("PZBENCH "):
            return json.loads(line[8:])
    sys.exit(f"bench {what} failed:\n{r.stdout}\n{r.stderr}")


def series(rounds, keys, labels, extra=None, digits=4):
    out = []
    for k in keys:
        vals = [r[k] for r in rounds]
        row = {"key": k, "label": labels[k], "value": round(med(vals), digits), "min": round(min(vals), digits), "max": round(max(vals), digits),
               "reliable": (med(vals) - min(vals)) <= 0.15 * med(vals)}
        if extra:
            row.update(extra(row))
        out.append(row)
    return out


def keys_of(run):
    return [k for k in run if k not in ("what", "device", "torch", "triton", "rows", "cols", "n", "warps")]


def parse_check(out):
    """The verdict, score, perf line and one readable message from `pz.py check` output."""
    verdict = (re.search(r"Verdict: (.+)", out) or [None, "Compile Error" if "Compile error" in out else "?"])[1].strip()
    score = re.search(r"Score (\d+)/100", out)
    perf = next((l.strip() for l in out.splitlines() if l.strip().startswith("perf ")), "")
    tier = (re.search(r"→ (\w+)\)", perf) or [None, ""])[1]
    msg = ""
    # A failed test names the symptom the lesson should quote. A rule message comes second: a mistake can
    # break a rule and the answer at the same time, and the answer is the more useful thing to show.
    for line in out.splitlines():
        if re.match(r"^\s{7}(?!checked:|NOT checked:)\S.*: .+", line):
            msg = line.strip()
            break
    if not msg:
        for line in out.splitlines():
            s = line.strip()
            if "error:" in s or "Out-of-bounds write!" in s or s.startswith("✘ rule:"):
                msg = s
                break
    if not msg:
        msg = perf or (f"Score {score.group(1)}/100" if score else "")
    return {"message": msg, "verdict": verdict, "score": int(score.group(1)) if score else None, "tier": tier, "perf": perf, "output": out.strip()[-8000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--puzzles", default=None, help="comma-separated ids to measure (default: all sixteen)")
    ap.add_argument("--checks-only", action="store_true", help="re-run the mistake checks and keep the existing measurements")
    a = ap.parse_args()
    selected = list(dict.fromkeys((a.puzzles or ",".join(ALL)).split(",")))
    bad = [p for p in selected if p not in ALL]
    if bad:
        sys.exit(f"unknown puzzle id(s): {', '.join(bad)}; known: {', '.join(ALL)}")
    scratch = Path(a.scratch or tempfile.mkdtemp(prefix="pz_mtriton_"))
    scratch.mkdir(parents=True, exist_ok=True)
    env_obj = system.Env()
    py = system.triton_python(env_obj)
    env = system.triton_child_env(env_obj)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().split(", ")

    if a.checks_only:                     # keep the measured times; only re-record the mistake verdicts
        data = {pid: json.loads((P / pid / "data.json").read_text())["measurements"] for pid in selected}
        machine = data[selected[0]]["device"]["machine"]
        ws, cache = scratch / "ws", scratch / "cache_checks"
        env2 = {**os.environ, "PZ_WORKSPACE": str(ws), "PZ_TRITON_CACHE": str(cache)}
        for pid in selected:
            checks = {}
            for f in sorted((HERE / "triton" / "mistakes" / pid).glob("*.py")):
                r = subprocess.run([sys.executable, str(ROOT / "pz.py"), "check", "--track", "triton", pid, "--file", str(f)], capture_output=True, text=True, env=env2, timeout=300)
                checks[f.stem] = parse_check(r.stdout)
            data[pid]["checks"] = {"what": CHECKS_WHAT, "machine": machine, "source": "learning/measure/triton/mistakes/" + pid, "runs": checks}
        for pid, meas in data.items():
            f = P / pid / "data.json"
            f.write_text(json.dumps({"schema": 1, "measurements": meas}, indent=1) + "\n")
            print("wrote", f)
        return

    method = ("The GPU is first kept busy for 0.3 s, because it idles at a low clock. Each sample times enough back-to-back launches to last at least 5 ms "
              "(CUDA events, torch.cuda.synchronize), and a value is the median of 15 samples. The benchmark is run {r} times, each in a fresh Python process; "
              "the stored value is the median of those {r}, min and max show the spread. A value is marked not reliable if its median is more than 15 percent above its fastest round (interference only ever makes a round slower). "
              "Compile time is outside every timed region (the kernel is launched once before the warm-up), except in first_launch.").format(r=a.rounds)

    runs = {}

    def rounds_of(what, fresh_cache=False):
        if what not in runs:
            runs[what] = [run_bench(py, env, what, str(scratch / f"cache_{what}_{i}") if fresh_cache else str(scratch / "cache_shared"))
                          for i in range(a.rounds)]
        return runs[what]

    old = [p for p in selected if p in OLD]
    if old:
        fl = rounds_of("first_launch", True)
        bl = rounds_of("blocks")
        ar = rounds_of("arith")
        mk = rounds_of("mask")
        first = rounds_of("overrun")[0]
    else:
        fl = bl = ar = mk = first = None
    if "t04_map2d" in selected:
        mp = rounds_of("map2d")
    if "t05_broadcast" in selected:
        bc = rounds_of("broadcast")
    if "t06_block_size" in selected:
        ss = rounds_of("scale_shift")
    if "t07_reduce" in selected:
        rounds_of("rowsum")
    if "t08_pooling" in selected:
        rounds_of("pooling")
    if "t09_prefix_sum" in selected:
        rounds_of("prefix")
        rounds_of("prefix_passes")
    if "t10_tile_dot" in selected:
        rounds_of("tile_dot")
    if "t11_matmul" in selected:
        rounds_of("matmul")
    if "t12_knobs" in selected:
        rounds_of("knobs")
        rounds_of("autotune_first", fresh_cache=True)
    if "t13_histogram" in selected:
        rounds_of("histogram")
    if "t14_softmax" in selected:
        rounds_of("softmax")
    if "t15_layernorm" in selected:
        rounds_of("layernorm")
    if "t16_attention" in selected:
        rounds_of("attention")
    if first is None:      # versions for machine: any new bench run has them
        known = ("map2d", "broadcast", "scale_shift", "rowsum", "pooling", "prefix", "tile_dot", "matmul", "knobs",
                 "histogram", "softmax", "layernorm", "attention")
        if not any(k in runs for k in known):
            rounds_of("histogram")
        first = runs[[k for k in known if k in runs][0]][0]
    machine = {"gpu": smi[0], "driver": smi[1], "max_sm_clock": smi[2], "torch": first["torch"], "triton": first["triton"],
               "date": datetime.date.today().isoformat()}

    # compute-sanitizer on the python process, default allocator and with the caching allocator off (T03 only)
    san = {}
    if "t03_masks" in selected:
        san_bin = system.find_sanitizer(env_obj)
        if san_bin:
            for name, extra in (("default", {}), ("no_caching", {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"})):
                r = subprocess.run([san_bin, "--tool", "memcheck", py, str(HERE / "triton" / "bench.py"), "overrun"], capture_output=True, text=True,
                                   env={**env, "TRITON_CACHE_DIR": str(scratch / "cache_san"), **extra}, timeout=900)
                m = re.search(r"ERROR SUMMARY: (\d+) error", r.stdout + r.stderr)
                san[name] = int(m.group(1)) if m else None

    def device(extra=None):
        return {"what": "Software and GPU the Triton lessons were measured with", "machine": machine, "source": "learning/measure/measure_triton.py",
                "method": "Versions read from the Triton environment; the GPU and driver from nvidia-smi.", **(extra or {})}

    data = {}

    if "t01_map" in selected:
        data["t01_map"] = {
            "device": device(),
            "first_launch": {"what": "Time of the first launch of a kernel (Triton compiles it then) and of later launches of the same kernel, n = 4096, BLOCK_SIZE 256",
                             "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py first_launch",
                             "method": f"Each round is a fresh Python process with an empty Triton cache directory. First launch: wall-clock time of the call plus torch.cuda.synchronize. Later: the mean of 100 launches. {a.rounds} rounds; the value is the median, min and max show the spread.",
                             "default_num_warps": fl[0]["default_num_warps"], "default_threads": fl[0]["default_threads"],
                             "series": series(fl, ["first_ms", "later_ms"], {"first_ms": "First launch (compiles)", "later_ms": "Later launch"})},
        }

    if "t02_zip" in selected:
        blabels = {f"b{b}": f"BLOCK_SIZE {b}" for b in (1, 4, 16, 64, 256, 1024)}
        n_b = bl[0]["n"]
        zlabels = {"f0": "a + b", "f16": "a + b, then 16 multiply-adds", "f64": "a + b, then 64 multiply-adds", "f256": "a + b, then 256 multiply-adds",
                   "f1024": "a + b, then 1024 multiply-adds"}
        n_a = ar[0]["n"]
        data["t02_zip"] = {
            "device": device(),
            "blocks": {"what": f"Time of out[i] = a[i] + b[i] over {n_b} floats for different values of BLOCK_SIZE", "unit": "ms", "machine": machine,
                       "source": "learning/measure/triton/bench.py blocks", "method": method, "n": n_b,
                       "series": series(bl, list(blabels), blabels)},
            "zip": {"what": f"Time of out[i] = a[i] + b[i] over {n_a} floats (BLOCK_SIZE 1024), and the same kernel with extra dependent multiply-adds on each sum before it is stored",
                    "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py arith", "method": method + " GB/s counts 12 bytes per element (two reads, one write). The extra work is N dependent multiply-adds (v = v * 1.0001 + 0.5) per element.",
                    "n": n_a, "series": series(ar, list(zlabels), zlabels, lambda row: {"gbs": round(12 * n_a / (row["value"] * 1e-3) / 1e9, 1)})},
        }

    if "t03_masks" in selected:
        n_m = mk[0]["n"]
        over = first["rows"]
        for r_ in over:
            r_["key"] = f"n{r_['n']}"
        data["t03_masks"] = {
            "device": device(),
            "mask_cost": {"what": f"Time of out[i] = a[i] + 10 over {n_m} floats (a multiple of BLOCK_SIZE 1024) with and without a mask", "unit": "ms", "machine": machine,
                          "source": "learning/measure/triton/bench.py mask", "method": method, "n": n_m,
                          "series": series(mk, ["masked", "unmasked"], {"masked": "With the mask", "unmasked": "Without the mask"})},
            "overrun": {"what": "An add-ten kernel without any mask, BLOCK_SIZE 1024, on n elements, in an output buffer with 0xA5 guard bytes on both sides (as the checker does it)",
                        "machine": machine, "source": "learning/measure/triton/bench.py overrun",
                        "method": "One run. canary_bytes_changed_after_end counts guard bytes that no longer hold 0xA5; a changed byte can equal 0xA5 by chance, so the count can be a little below 4 times the lanes past the end.",
                        "rows": over},
            "sanitizer": {"what": "Errors reported by compute-sanitizer --tool memcheck on the same Python program that runs the unmasked overrun kernels above",
                          "machine": machine, "source": "learning/measure/measure_triton.py",
                          "method": "compute-sanitizer 2026 memcheck on the Triton environment's python, once with PyTorch's default caching allocator and once with PYTORCH_NO_CUDA_MEMORY_CACHING=1. The value is the ERROR SUMMARY count.",
                          "default": san.get("default"), "no_caching": san.get("no_caching")},
        }

    if "t04_map2d" in selected:
        mp = runs["map2d"]
        keys = keys_of(mp[0])
        labels = {k: k[1:].replace("y", " x ") + " block" for k in keys}     # "x16y4" -> "16 x 4 block"
        data["t04_map2d"] = {
            "device": device(),
            "tiles": {"what": "Time of out[i, j] = a[i, j] + 10 over a {r} x {c} matrix for several 2D block shapes, each program covering BLOCK_X x BLOCK_Y elements".format(r=mp[0]["rows"], c=mp[0]["cols"]),
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py map2d", "method": method,
                      "rows": mp[0]["rows"], "cols": mp[0]["cols"], "elements": mp[0]["rows"] * mp[0]["cols"],
                      "series": series(mp, keys, labels)},
        }

    if "t05_broadcast" in selected:
        bc = runs["broadcast"]
        keys = keys_of(bc[0])
        labels = {k: ("16 x 4 block" if k == "x16y4" else k[1:].replace("y", " x ") + " block") for k in keys}
        labels["flat"] = "2D map, reads a whole matrix"
        data["t05_broadcast"] = {
            "device": device(),
            "shapes": {"what": "Time of out[i, j] = a[i] + b[j] over a {r} x {c} matrix for several tile shapes, and of a 2D map that reads a full matrix of the same output size (flat)".format(r=bc[0]["rows"], c=bc[0]["cols"]),
                       "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py broadcast", "method": method,
                       "rows": bc[0]["rows"], "cols": bc[0]["cols"], "elements": bc[0]["rows"] * bc[0]["cols"],
                       "series": series(bc, keys, labels)},
        }

    if "t06_block_size" in selected:
        ss = runs["scale_shift"]
        keys = keys_of(ss[0])
        labels = {k: f"BLOCK_SIZE {k[1:]}" for k in keys}
        rows = series(ss, keys, labels, lambda row: ss[0]["warps"][row["key"]])
        data["t06_block_size"] = {
            "device": device(),
            "blocks": {"what": "Time of out[i] = a[i] * 2.5 - 1.0 over {n} floats for different values of BLOCK_SIZE, with the warps, registers and spills Triton chose".format(n=ss[0]["n"]),
                       "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py scale_shift", "method": method,
                       "n": ss[0]["n"], "series": rows},
        }

    if "t07_reduce" in selected:
        rs = runs["rowsum"]
        keys = keys_of(rs[0])
        labels = {k: (f"{k[4:]}-lane block-stride loop" if k.startswith("loop") else f"One load of {k[4:]} lanes") for k in keys}
        data["t07_reduce"] = {
            "device": device(),
            "rowsum": {"what": "Time of out[r] = sum(a[r, :]) over a {r} x {c} matrix, with one program per row: a block-stride loop of several widths, and one full-row block".format(r=rs[0]["rows"], c=rs[0]["cols"]),
                       "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py rowsum",
                       "method": method + " The full rows load BLOCK_SIZE columns in one call; the loop rows take BLOCK_SIZE columns per pass.",
                       "rows": rs[0]["rows"], "cols": rs[0]["cols"], "elements": rs[0]["rows"] * rs[0]["cols"],
                       "series": series(rs, keys, labels)},
        }

    if "t08_pooling" in selected:
        pl = runs["pooling"]
        keys = keys_of(pl[0])
        labels = {k: f"BLOCK_SIZE {k[1:]}" for k in keys}
        data["t08_pooling"] = {
            "device": device(),
            "pool": {"what": "Time of out[i] = a[i-2] + a[i-1] + a[i] over {n} floats for different values of BLOCK_SIZE".format(n=pl[0]["n"]),
                     "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py pooling", "method": method,
                     "n": pl[0]["n"], "series": series(pl, keys, labels)},
        }

    if "t09_prefix_sum" in selected:
        pf = runs["prefix"]
        keys = keys_of(pf[0])
        labels = {"ref1024": "Three passes, BLOCK_SIZE 1024", "ref2048": "Three passes, BLOCK_SIZE 2048",
                  "ref4096": "Three passes, BLOCK_SIZE 4096", "naive": "Four launches, BLOCK_SIZE 1024"}
        pp = runs["prefix_passes"]
        pkeys = keys_of(pp[0])
        plabels = {"k1": "Pass 1: scan each block", "k2": "Pass 2: scan the block totals",
                   "k3": "Pass 3: add each block's offset", "all": "All three launches together"}
        data["t09_prefix_sum"] = {
            "device": device(),
            "blocks": {"what": "Time of the complete prefix sum over {n} floats at several values of BLOCK_SIZE, and of the version that copies the block totals out with an extra launch".format(n=pf[0]["n"]),
                       "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py prefix", "method": method,
                       "n": pf[0]["n"], "series": series(pf, keys, labels)},
            "kernels": {"what": "Time of each launch of the three-pass prefix sum at BLOCK_SIZE 1024 over {n} floats, and of all three launches together".format(n=pp[0]["n"]),
                        "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py prefix_passes", "method": method,
                        "n": pp[0]["n"], "series": series(pp, pkeys, plabels)},
        }

    if "t10_tile_dot" in selected:
        td = runs["tile_dot"]
        cases = [(16, 16, 16), (32, 16, 64), (64, 32, 16), (64, 64, 64)]
        keys, labels = [], {}
        for (M, N, K) in cases:
            for mode in ("tf32", "ieee"):
                k = f"{mode}_{M}_{N}_{K}"
                keys.append(k)
                labels[k] = ("tl.dot default (TF32)" if mode == "tf32" else 'tl.dot, input_precision="ieee"') + f", {M} x {N} x {K}"
        data["t10_tile_dot"] = {
            "device": device(),
            "accuracy": {"what": "Largest absolute error of one tl.dot against the same product summed in float64, on the seven test shapes with the test's own inputs",
                         "unit": "absolute error", "machine": machine, "source": "learning/measure/triton/bench.py tile_dot",
                         "method": "Each product is computed twice by the same kernel, once with tl.dot's default float32 mode and once with input_precision=\"ieee\". "
                                   "The expected value is the float64 product rounded to float32. The largest absolute difference over the whole matrix is stored; "
                                   f"the same fixed inputs as test.py, {a.rounds} rounds (the values are deterministic, so min and max agree).",
                         "series": series(td, keys, labels, digits=10)},
            "times": {"what": "Time of one launch of the 64 x 64 x 64 tile with tl.dot (default TF32), tl.dot with input_precision=\"ieee\", and the explicit broadcast-and-sum",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py tile_dot", "method": method, "n": 64,
                      "series": series(td, ["ms_tf32", "ms_ieee", "ms_sum"],
                                       {"ms_tf32": "tl.dot, default (TF32)", "ms_ieee": 'tl.dot, input_precision="ieee"',
                                        "ms_sum": "tl.sum(a[:, :, None] * b[None, :, :], axis=1)"})},
        }

    if "t11_matmul" in selected:
        mm = runs["matmul"]
        data["t11_matmul"] = {
            "device": device(),
            "accuracy": {"what": "Largest absolute error over the ten test shapes of the reference, a TF32 answer, the correct answer scaled by 1.0001, and an answer missing the last K step",
                         "unit": "absolute error", "machine": machine, "source": "learning/measure/triton/bench.py matmul",
                         "method": "The same 128 x 128 x 32 kernel with one change per row, run on the test's own inputs, against the float64 product rounded to float32. "
                                   f"The value is the largest error over all ten shapes; {a.rounds} rounds.",
                         "series": series(mm, ["ieee_max", "tf32_max", "scaled_max", "missing_max"],
                                          {"ieee_max": "Reference, input_precision=\"ieee\"", "tf32_max": "tl.dot without input_precision (TF32)",
                                           "scaled_max": "Correct answer x 1.0001", "missing_max": "Last K step missing"}, digits=10)},
            "times": {"what": "Time of one 1024 x 1024 x 1024 multiply: torch.matmul with TF32 off, the Triton reference with a 128 x 128 x 32 tile, and the smaller fixed 16 x 64 x 16 tile",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py matmul", "method": method, "n": 1024 * 1024 * 1024,
                      "series": series(mm, ["torch_ms", "triton_ms", "naive_ms"],
                                       {"torch_ms": "torch.matmul, TF32 off", "triton_ms": "Triton, 128 x 128 x 32 tile",
                                        "naive_ms": "Triton, 16 x 64 x 16 tile"})},
        }

    if "t12_knobs" in selected:
        kn = runs["knobs"]
        data["t12_knobs"] = {"device": device()}
        for S in (256, 1024, 2048):
            keys = [f"s{S}_c{i}" for i in range(len(KNOB_LABELS))]
            labels = {k: KNOB_LABELS[i] for i, k in enumerate(keys)}
            rows = series(kn, keys, labels, digits=6)
            best = min(rows, key=lambda r: r["value"])
            data["t12_knobs"][f"shape{S}"] = {
                "what": f"Time of every configuration of the autotune list on a {S} x {S} x {S} multiply, one configuration per program shape and launch setting",
                "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py knobs", "method": method,
                "rows": S, "winner": best["label"], "winner_key": best["key"], "winner_value": best["value"],
                "winner_min": best["min"], "winner_max": best["max"], "rounds": a.rounds, "series": rows,
            }
        af = runs["autotune_first"]
        data["t12_knobs"]["first_call"] = {
            "what": "Time of the first call of the autotuned kernel, which runs every configuration, and of the next call: the first at 8 x 8 x 8 (also compiles every configuration), the first at 1024 x 1024 x 1024, then a repeat at 1024",
            "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py autotune_first",
            "method": f"Each round is a fresh Python process with an empty Triton cache directory, so the first call compiles all {len(KNOB_LABELS)} configurations as well as timing them. "
                      f"Wall-clock time of the call plus torch.cuda.synchronize. {a.rounds} rounds; the value is the median, min and max show the spread.",
            "series": series(af, ["first_8_ms", "first_1024_ms", "later_1024_ms"],
                             {"first_8_ms": "First call, 8 x 8 x 8 (compiles all configs)", "first_1024_ms": "First call, 1024 x 1024 x 1024",
                              "later_1024_ms": "Next call, 1024 x 1024 x 1024"})}

    if "t13_histogram" in selected:
        hi = runs["histogram"]
        n_hi = hi[0]["n"]
        hlabels = {"naive_uniform": "One atomic per byte, block of 1024, uniform bytes",
                   "naive_skewed": "One atomic per byte, block of 1024, nine of ten bytes are 77",
                   "private256_uniform": "Private count per program, block of 256, uniform bytes",
                   "private256_skewed": "Private count per program, block of 256, nine of ten bytes are 77"}
        blabels = {f"private{b}_{mode}": f"Private count, block of {b}, {mode} bytes"
                   for b in (64, 128, 256) for mode in ("uniform", "skewed")}
        data["t13_histogram"] = {
            "device": device(),
            "times": {"what": f"Time of the histogram over {n_hi} bytes: one tl.atomic_add per byte (a block of 1024) against a private count per program (a block of 256), on uniform random bytes and on a skewed input where nine of ten bytes are 77",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py histogram", "method": method,
                      "n": n_hi, "skew_value": hi[0]["skew_value"], "skew_numerator": hi[0]["skew_numerator"], "skew_denominator": hi[0]["skew_denominator"],
                      "series": series(hi, ["naive_uniform", "naive_skewed", "private256_uniform", "private256_skewed"], hlabels,
                                       lambda row: {"gbps": round(n_hi / (row["value"] * 1e-3) / 1e9, 1)})},
            "blocks": {"what": f"Time of the privatized histogram over {n_hi} bytes, with a block of 64, 128 and 256 bytes per program, on uniform and skewed bytes",
                       "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py histogram", "method": method,
                       "n": n_hi, "series": series(hi, list(blabels), blabels)},
        }

    if "t14_softmax" in selected:
        sm = runs["softmax"]
        n_sm = sm[0]["n"]
        smlabels = {"ref_max": "Reference, one block per row", "scaled_max": "Correct answer x 1.0001"}
        smtimes = {"ref_ms": "One block of 4096 lanes per row", "b16_ms": "BLOCK 16 loop",
                   "b32_ms": "BLOCK 32 loop", "b64_ms": "BLOCK 64 loop", "b128_ms": "BLOCK 128 loop", "b256_ms": "BLOCK 256 loop"}
        numerics = sm[0]["numerics"]
        for r in sm[1:]:
            if r["numerics"] != numerics:
                sys.exit("the softmax numerics rows differ between rounds")
        data["t14_softmax"] = {
            "device": device(),
            "accuracy": {"what": "Largest absolute error over the seven test shapes of the reference, the no-maximum version and the correct answer scaled by 1.0001, against a float64 softmax",
                         "unit": "absolute error", "machine": machine, "source": "learning/measure/triton/bench.py softmax",
                         "method": "Each version is run on the test's own inputs and compared with the float64 softmax rounded to float32. The value is the largest error over all seven shapes. "
                                   "The no-maximum version also produces values that are not finite; their count over all shapes is recorded separately. " + method,
                         "nomax_nonfinite": sm[0]["nomax_nonfinite"],
                         "series": series(sm, ["ref_max", "scaled_max"], smlabels, digits=10)},
            "times": {"what": f"Time of softmax over {n_sm // 4096} x 4096 float values: one block of 4096 lanes per row, and block-stride loops of 16 to 256 lanes",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py softmax", "method": method,
                      "n": n_sm, "rows": 2048, "cols": 4096,
                      "series": series(sm, ["ref_ms", "b16_ms", "b32_ms", "b64_ms", "b128_ms", "b256_ms"], smtimes)},
            "numerics": {"what": "Softmax of the row [1, 2, 3] + s in float32, without and with subtracting the maximum, for 25 values of s, read back from the GPU",
                         "machine": machine, "source": "learning/measure/triton/bench.py softmax",
                         "method": "One program computes exp(x), their sum and exp(x)/sum, and the same after subtracting the row maximum. All in 32-bit float. The values are read back and stored with 9 significant digits; nan and inf are strings. Each of the measurement rounds gave the same values.",
                         "rows": numerics},
        }

    if "t15_layernorm" in selected:
        ln = runs["layernorm"]
        n_ln = ln[0]["n"]
        llabels = {"ref_max": "Reference", "block_max": "Divided by BLOCK_SIZE", "unmasked_max": "Empty lanes counted in the variance",
                   "unbiased_max": "Unbiased variance", "scaled_max": "Correct answer x 1.0001"}
        ltimes = {"ref_ms": "Block of 4096 lanes", "b16_ms": "BLOCK 16 loop", "b32_ms": "BLOCK 32 loop",
                  "b64_ms": "BLOCK 64 loop", "b128_ms": "BLOCK 128 loop", "b256_ms": "BLOCK 256 loop", "b1024_ms": "BLOCK 1024 loop"}
        data["t15_layernorm"] = {
            "device": device(),
            "accuracy": {"what": "Largest absolute error over the nine test shapes of the reference and four wrong versions, against a float64 layer norm",
                         "unit": "absolute error", "machine": machine, "source": "learning/measure/triton/bench.py layernorm",
                         "method": "Each version is run on the test's own inputs and compared with the float64 mean, biased variance, sqrt(var + 1e-5), per-column weight and bias, rounded to float32. "
                                   "The value is the largest error over all nine shapes. " + method,
                         "series": series(ln, ["ref_max", "block_max", "unmasked_max", "unbiased_max", "scaled_max"], llabels, digits=10)},
            "times": {"what": f"Time of layer norm over {n_ln // 4096} rows of 4096 float values: one block of 4096 lanes per row, and block-stride loops of 16 to 1024 lanes",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py layernorm", "method": method,
                      "n": n_ln, "rows": 2048, "cols": 4096,
                      "series": series(ln, ["ref_ms", "b16_ms", "b32_ms", "b64_ms", "b128_ms", "b256_ms", "b1024_ms"], ltimes)},
        }

    if "t16_attention" in selected:
        at = runs["attention"]
        alabels = {"ref_max": "Reference, online softmax", "tf32_max": "tl.dot without input_precision (TF32)",
                   "skip_key_max": "Last key block skipped", "scaled_max": "Correct answer x 1.0001"}
        data["t16_attention"] = {
            "device": device(),
            "accuracy": {"what": "Largest absolute error over the seven test shapes of the reference and four wrong versions, against a float64 attention",
                         "unit": "absolute error", "machine": machine, "source": "learning/measure/triton/bench.py attention",
                         "method": "Each version is run on the test's own inputs and compared with softmax(Q K^T / sqrt(d)) V computed in float64 and rounded to float32. "
                                   "The value is the largest error over all seven shapes. The no-maximum version also produces values that are not finite; their count over all shapes is recorded separately. "
                                   "The last rows of the skip-row test are counted apart: with a grid of n // BLOCK_M programs, " + str(at[0]["skip_row_rows"]) + " query rows are never written. " + method,
                         "nomax_nonfinite": at[0]["nomax_nonfinite"], "skip_row_rows": at[0]["skip_row_rows"],
                         "skip_row_max": at[0]["skip_row_max"],
                         "series": series(at, ["ref_max", "tf32_max", "skip_key_max", "scaled_max"], alabels, digits=10)},
            "times": {"what": f"Time of attention for n = {at[0]['n']} and d = {at[0]['d']}: the online reference with 16 x 64 blocks, the legal online kernel with 16 x 16 blocks, and the refused full n x n score matrix in global memory",
                      "unit": "ms", "machine": machine, "source": "learning/measure/triton/bench.py attention", "method": method,
                      "n": at[0]["n"], "d": at[0]["d"],
                      "series": series(at, ["ref_ms", "naive_ms", "full_ms"], {"ref_ms": "Online softmax, 16 x 64 blocks (the reference)",
                                                                              "naive_ms": "Online softmax, 16 x 16 blocks",
                                                                              "full_ms": "Full score matrix in global memory (refused)"})},
            "online": {"what": "The online-softmax update on a tiny example: q, four keys and their four V rows, blocks of two keys",
                       "computed": True, "source": "learning/measure/triton/bench.py online_example",
                       "method": "Computed by this script in float32 with numpy from the same recurrence as the kernel; not measured on the GPU. The values are rounded to four decimals and are the ones the step-kernel visual shows.",
                       **at[0]["online"]},
        }

    if not a.skip_checks:
        ws, cache = scratch / "ws", scratch / "cache_checks"
        env2 = {**os.environ, "PZ_WORKSPACE": str(ws), "PZ_TRITON_CACHE": str(cache)}
        for pid in selected:
            checks = {}
            for f in sorted((HERE / "triton" / "mistakes" / pid).glob("*.py")):
                r = subprocess.run([sys.executable, str(ROOT / "pz.py"), "check", "--track", "triton", pid, "--file", str(f)], capture_output=True, text=True, env=env2, timeout=300)
                checks[f.stem] = parse_check(r.stdout)
            data[pid]["checks"] = {"what": CHECKS_WHAT, "machine": machine,
                                   "source": "learning/measure/triton/mistakes/" + pid, "runs": checks}

    for pid, meas in data.items():
        f = P / pid / "data.json"
        f.write_text(json.dumps({"schema": 1, "measurements": meas}, indent=1) + "\n")
        print("wrote", f)


if __name__ == "__main__":
    main()
