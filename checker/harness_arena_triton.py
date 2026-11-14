"""Arena Triton driver: loads the exported test cache and runs the user's solve(...).

This is the Python counterpart of the generated CUDA arena driver.  It is run by
the Triton venv's Python as a fresh child process:

    python harness_arena_triton.py --cache <dir> --user <your_code.py> \
        --export-bin <export binary> [--lock-file <cache key lock>] \
        [--examples] [--no-perf] [--stop-on-fail] [--only NAME]

It reuses checker/harness_triton.py for guards, the event protocol, compile-error
mapping and bench.  Expected values are never re-implemented in Python: the
driver writes each output to `<name>_got.bin` and asks the generated CUDA export
binary `--check <test dir>` to run the same C++ arena_compare/check_<out> code
and print one `@@CHECK {"checks":[...]}` line.

THREAT MODEL (binding): this is a local learning app, not a sandbox.  User code
runs in this process with the owner's uid.  It can import pz, read PZ_NONCE or
the cache, monkeypatch pz.emit/bench/record_check, read a reference solution if
it can derive the path, or print fake events.  Those are documented limits, not
bugs: a cheater only cheats themselves, and a CUDA submission has the same
power.  We keep the nonce (it stops another process or a stray print from being
mistaken for an event) and we do not hand the child the problem directory or the
expected values any more than the comparison needs.  Real isolation would be a
separate uid/container, which this project deliberately does not use.

Two more in-process tricks are documented limits, not bugs, because the CUDA
track has the same ones: a correct `solve` can cache the output tensor's identity
and make the repeated benchmark calls no-ops (the harness reuses the same tensor
objects), and a kernel can write into an input buffer (input contents are not
compared).  A local learning app does not sandbox; the benchmark is a learning
measurement, not an anti-cheat proof.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_triton as pz  # noqa: E402

DTYPE = {"float32": torch.float32, "float64": torch.float64, "int32": torch.int32,
         "uint32": torch.uint32, "int8": torch.int8, "uint8": torch.uint8,
         "int64": torch.int64, "float16": torch.float16}
ELEMENT = {"float32": 4, "float64": 8, "int32": 4, "uint32": 4, "int8": 1, "uint8": 1,
           "int64": 8, "float16": 2}
CHECK_TIMEOUT = 180
EXPORT_TIMEOUT = 180


def _load_manifest(cache: str) -> dict:
    with open(os.path.join(cache, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def _load_header(cache: str, index: int) -> dict:
    with open(os.path.join(cache, "tests", f"{index:03d}", "test.json"), encoding="utf-8") as f:
        return json.load(f)


def _test_dir(cache: str, index: int) -> str:
    return os.path.join(cache, "tests", f"{index:03d}")


@contextmanager
def _locked(path: str):
    if not path:
        yield
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()


def _clean_bins(td: str, only_got: bool = False) -> None:
    if not os.path.isdir(td):
        return
    for name in os.listdir(td):
        if name.endswith("_got.bin") or (not only_got and name.endswith(".bin")):
            try:
                os.unlink(os.path.join(td, name))
            except OSError:
                pass


def _materialize(cache: str, export_bin: str, h: dict, lock_file: str) -> None:
    """Generate a >256 MiB test at run time (section 2.8), just before it runs."""
    torch.cuda.empty_cache()
    with _locked(lock_file):
        p = subprocess.run([export_bin, "--out", cache, "--only", h["name"], "--force"],
                           capture_output=True, text=True, timeout=EXPORT_TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError("could not generate test data for %r: %s" % (h["name"], (p.stdout or p.stderr)[-1000:]))


def _buflist(manifest: dict, h: dict, cache: str):
    bufs, args = {}, []
    td = _test_dir(cache, h["index"])
    for p in manifest["params"]:
        name, role, dtype = p["name"], p["role"], p.get("dtype", "float32")
        if role == "scalar":
            v = h["scalars"][name]
            if dtype == "float32":
                v = float(np.float32(v))
            elif dtype == "float64":
                v = float(v)
            else:
                v = int(v)
            args.append(v)
            continue
        a = h["arrays"][name]
        n = int(a["nbytes"]) // ELEMENT[dtype]
        if role == "in":
            arr = np.fromfile(os.path.join(td, a["input"]), dtype=np.dtype(dtype))
            b = pz.Buf(host=arr)
        elif role == "inout":
            arr = np.fromfile(os.path.join(td, a["input"]), dtype=np.dtype(dtype))
            b = pz.Buf(host=arr, out=True)
        else:
            b = pz.Buf(n=n, dtype=DTYPE[dtype])
        bufs[name] = b
        args.append(b.t)
    return bufs, args


def _write_got(bufs: dict, manifest: dict, h: dict, cache: str) -> None:
    td = _test_dir(cache, h["index"])
    for p in manifest["params"]:
        if p["role"] in ("out", "inout"):
            f = os.path.join(td, p["name"] + "_got.bin")
            try:
                os.unlink(f)          # never follow a pre-existing symlink
            except FileNotFoundError:
                pass
            bufs[p["name"]].array().tofile(f)


def _check_guards(buf, label: str) -> bool:
    """Same wording as harness.cuh:402-417.  The `kind` is only on a failure so a
    successful run's check objects are byte-for-byte the CUDA ones; the judge
    uses it to build the partial memory card."""
    nb, where, off = buf.guard_damage()
    if nb:
        msg = ("Out-of-bounds write! Something wrote " + where + " of `" + label + "` (about " +
               str(off) + " element(s) " + ("past the end" if where[:1] == "a" else "before it") +
               "). On a real program this silently corrupts other data. Guard your index with a bounds check.")
        pz.record_check(label + " bounds", False, msg, {"kind": "memory"})
        return False
    pz.record_check(label + " bounds", True, "no out-of-bounds writes detected")
    return True


@triton.jit
def _canary_kernel(x_ptr):
    tl.store(x_ptr, tl.load(x_ptr) + 1.0)


def _run_canary():
    """Compile/launch a tiny trusted kernel before user code.

    Only this trusted kernel can say the Triton/torch cache is damaged.  A user
    exception with the same magic text is just a Runtime Error and never deletes
    the shared cache or causes a rerun.
    """
    try:
        t = torch.ones(1, device="cuda")
        _canary_kernel[(1,)](t)
        torch.cuda.synchronize()
        return None
    except BaseException as e:
        name = type(e).__name__
        if name in ("AcceleratorError", "CUDAError", "RuntimeError") and \
                "device kernel image is invalid" in str(e):
            return "cache_error", pz.runtime_message(e)
        return "fatal", pz.runtime_message(e)


def _check(cache: str, export_bin: str, h: dict):
    td = _test_dir(cache, h["index"])
    p = subprocess.run([export_bin, "--check", td], capture_output=True, text=True, timeout=CHECK_TIMEOUT)
    lines = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("@@CHECK ")]
    if not lines:
        raise RuntimeError("C++ check produced no result: " + ((p.stdout or p.stderr)[-1000:]))
    res = json.loads(lines[-1][8:])
    if "error" in res:
        raise RuntimeError("C++ check failed: " + str(res["error"]))
    checks = res.get("checks")
    if not isinstance(checks, list) or not all(
            isinstance(c, dict) and isinstance(c.get("label"), str) and isinstance(c.get("passed"), bool)
            for c in checks):
        raise RuntimeError("C++ check returned malformed checks")
    return checks


def _before_factory(bufs: dict, manifest: dict, pristine: dict):
    if manifest.get("bench_inout_ok") or not pristine:
        return None
    def before():
        for n, v in pristine.items():
            bufs[n].t.copy_(v)
    return before


def run_one(manifest: dict, t: dict, cache: str, export_bin: str, lock_file: str = "", bench: bool = True):
    # Materialization is decided by the trusted manifest source, not a header
    # field the user could have edited.  Runtime headers survive cleanup.
    h = _load_header(cache, t["index"])
    generated = False
    if t.get("source") == "runtime":
        _materialize(cache, export_bin, h, lock_file)
        h = _load_header(cache, h["index"])
        generated = True
    bufs = {}
    pristine = {}
    try:
        bufs, args = _buflist(manifest, h, cache)
        pristine = {p["name"]: bufs[p["name"]].t.clone()
                    for p in manifest["params"] if p["role"] == "inout"}
        pz._cur.params.extend(h.get("params", []))
        pz._cur.shows.extend(h.get("shows", []))
        pz.user().solve(*args)
        torch.cuda.synchronize()
        _write_got(bufs, manifest, h, cache)
        checks = _check(cache, export_bin, h)
        pz._cur.checks.extend(checks)
        if any(not c.get("passed") for c in checks):
            pz._cur.passed = False
        for p in manifest["params"]:
            if p["role"] in ("out", "inout"):
                _check_guards(bufs[p["name"]], p["name"])
        if not pz._cur.checks:
            pz.record_check("result", False, "internal: test recorded no checks")
        if bench and h.get("bench") and pz.opts.perf and pz._cur.passed:
            before = _before_factory(bufs, manifest, pristine)
            pz.bench(h["name"], float(h["bench"].get("bytes") or 0), float(h["bench"].get("flops") or 0),
                     lambda: pz.user().solve(*args), before=before)
    finally:
        bufs.clear()
        _clean_bins(_test_dir(cache, h["index"]), only_got=not generated)
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--export-bin", required=True)
    ap.add_argument("--lock-file", default="")
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    pz.opts.perf = not a.no_perf
    sys.stdout = pz._Cap(sys.stdout)

    if not torch.cuda.is_available():
        pz.emit({"type": "fatal", "message": "No CUDA device available"})
        return 3
    d = torch.cuda.get_device_properties(0)
    pz.emit({"type": "device", "name": d.name, "cc": f"{d.major}.{d.minor}",
             "sms": d.multi_processor_count,
             "smem_per_block": getattr(d, "shared_memory_per_block", 0),
             "torch": torch.__version__, "triton": pz.triton.__version__})
    canary = _run_canary()
    if canary:
        kind, msg = canary
        if kind == "cache_error":
            pz.emit({"type": "cache_error", "message": msg})
        else:
            pz.emit({"type": "fatal", "message": "The trusted Triton canary kernel failed before your code ran: " + msg})
        return 1
    pz._install_launch_hook()

    try:
        pz._load_user(os.path.abspath(a.user))
    except SyntaxError as e:
        pz.emit(pz.syntax_event(e))
        return 2
    except BaseException as e:
        if pz._is_compile_error(e):
            pz.emit(pz.compile_event(e))
            return 2
        pz.emit({"type": "fatal", "message": "Your file raised an exception while it was being loaded, before any test ran: "
                 + pz.runtime_message(e)})
        return 1

    manifest = _load_manifest(a.cache)
    tests = [t for t in manifest["tests"]
             if (not a.only or t["name"] == a.only) and (not a.examples or t.get("example"))]
    pz.emit({"type": "plan", "tests": [{"name": t["name"], "points": 1, "heavy": bool(t.get("heavy")),
                                        "example": bool(t.get("example"))} for t in tests]})

    # Force Triton's first launch on the smallest test so a compile error is not
    # mistaken for a runtime error.
    if tests:
        warm = min(tests, key=lambda t: int(t.get("nbytes") or 0))
        pz.opts.perf = False
        pz._cur = pz.Current()
        try:
            run_one(manifest, warm, a.cache, a.export_bin, a.lock_file, bench=False)
            torch.cuda.synchronize()
        except BaseException as e:
            if pz._is_compile_error(e):
                pz.emit(pz.compile_event(e))
                return 2
        finally:
            pz._cur = None
            pz.opts.perf = not a.no_perf

    for t in tests:
        c = pz.Current()
        pz._cur = c
        fatal = False
        fatal_msg = ""
        try:
            run_one(manifest, t, a.cache, a.export_bin, a.lock_file, bench=True)
            torch.cuda.synchronize()
        except BaseException as e:
            if pz._is_compile_error(e):
                pz.emit(pz.compile_event(e))
                return 2
            msg = pz.runtime_message(e)
            pz.record_check("runtime", False, msg)
            if pz.context_dead():
                fatal, fatal_msg = True, msg
        if not c.checks:
            pz.record_check("result", False, "internal: test recorded no checks")
        if c.launches == 0 and not any(ch["label"] == "runtime" and not ch["passed"] for ch in c.checks):
            pz.record_check("kernel launch", False,
                            "No Triton kernel was launched. The answer must be computed by a @triton.jit kernel that you launch, not by torch operations.")
        pz.emit({"type": "test", "name": t["name"], "points": 1, "passed": c.passed,
                 "checks": c.checks, "shows": c.shows, "info": c.info, "params": c.params,
                 "heavy": bool(t.get("heavy")), "example": bool(t.get("example"))})
        pz._cur = None
        if fatal:
            pz.emit({"type": "fatal", "message": "The CUDA context was corrupted by this error, so the remaining tests could not run. " + fatal_msg})
            return 1
        if a.stop_on_fail and not c.passed:
            pz.emit({"type": "stopped"})
            return 1
    pz.emit({"type": "done"})
    return 0


if __name__ == "__main__":
    code = main()
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(code)
