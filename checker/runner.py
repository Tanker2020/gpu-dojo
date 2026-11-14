"""Compile, run, sanitize, benchmark and score a puzzle submission.

The flow for one submission:

  1. static rules   - required / forbidden constructs in your source (e.g. "must use __shared__")
  2. compile        - nvcc  test.cu (+ your code, included as user_kernel.cu)
  3. run tests      - the harness prints @@PZ {json} lines that we parse
  4. sanitizers     - compute-sanitizer memcheck (+ racecheck / synccheck for shared-memory puzzles)
  5. performance    - for perf puzzles, your timings vs the reference solution on *this* GPU
  6. score          - tests + sanitizer + perf points, out of 100
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import tracks

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "checker"
PUZZLES = tracks.TRACKS["cuda"]["dir"]   # the CUDA track; other tracks: tracks.py
BUILD = ROOT / "build"
WORKSPACE = Path(os.environ.get("PZ_WORKSPACE") or ROOT / "workspace")  # saved code and progress; test runs set PZ_WORKSPACE so they never touch the real one
PROGRESS = WORKSPACE / "progress.json"

CUDA_HOME = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
NVCC = shutil.which("nvcc") or str(CUDA_HOME / "bin" / "nvcc")
SANITIZER = shutil.which("compute-sanitizer") or str(CUDA_HOME / "bin" / "compute-sanitizer")
ARCH = os.environ.get("PZ_ARCH", "native")

COMPILE_TIMEOUT = 120
RUN_TIMEOUT = 30
SANITIZE_TIMEOUT = 180
RACECHECK_TIMEOUT = 60   # racecheck on a correct kernel takes seconds; minutes means a flood of hazards
MAX_OUTPUT = 64 * 1024

GPU_LOCK = threading.Lock()  # one GPU job at a time

DEFAULT_SCORING = {"tests": 70, "sanitizer": 30, "perf": 0}


# ----------------------------------------------------------------------------
# Puzzle catalogue
# ----------------------------------------------------------------------------
def list_puzzles(track: str = "cuda") -> list[dict]:
    d0 = tracks.get_track(track)["dir"]
    out = []
    if not d0.is_dir():          # an empty or missing track directory means "coming soon", not an error
        return out
    for d in sorted(d0.iterdir()):
        meta_path = d / "meta.json"
        if d.is_dir() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            meta["id"] = d.name
            out.append(meta)
    return out


def get_puzzle(pid: str, track: str = "cuda") -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", pid or ""):
        raise KeyError(pid)
    d = tracks.get_track(track)["dir"] / pid
    if not (d / "meta.json").exists():
        raise KeyError(pid)
    meta = json.loads((d / "meta.json").read_text())
    meta["id"] = pid
    meta["dir"] = d
    return meta


def workspace_file(pid: str, track: str = "cuda") -> Path:
    """CUDA keeps its original location (workspace/<id>.cu); other tracks use workspace/<track>/<id>.<ext>."""
    t = tracks.get_track(track)
    if track == "cuda":
        return WORKSPACE / f"{pid}.{t['ext']}"
    return WORKSPACE / track / f"{pid}.{t['ext']}"


def starter_file(pid: str, track: str = "cuda") -> Path:
    t = tracks.get_track(track)
    return t["dir"] / pid / f"starter.{t['ext']}"


def solution_file(pid: str, track: str = "cuda") -> Path:
    t = tracks.get_track(track)
    return t["dir"] / pid / f"solution.{t['ext']}"


def load_code(pid: str, track: str = "cuda") -> str:
    f = workspace_file(pid, track)
    if f.exists():
        return f.read_text()
    return starter_file(pid, track).read_text()


def save_code(pid: str, code: str, track: str = "cuda") -> None:
    f = workspace_file(pid, track)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(code)


def reset_code(pid: str, track: str = "cuda") -> str:
    code = starter_file(pid, track).read_text()
    save_code(pid, code, track)
    return code


# ----------------------------------------------------------------------------
# Progress
# ----------------------------------------------------------------------------
_progress_lock = threading.Lock()


def _progress_key(pid: str, track: str) -> str:
    return pid if track == "cuda" else f"{track}/{pid}"


def load_progress(track: str = "cuda") -> dict:
    """CUDA: the original top-level keys. Another track: the keys prefixed '<track>/', returned without the prefix."""
    try:
        prog = json.loads(PROGRESS.read_text())
    except Exception:
        return {}
    if not isinstance(prog, dict):
        return {}
    if track == "cuda":
        return {k: v for k, v in prog.items() if "/" not in k}
    pre = track + "/"
    return {k[len(pre):]: v for k, v in prog.items() if k.startswith(pre)}


def record_progress(pid: str, result: dict, track: str = "cuda") -> dict:
    with _progress_lock:
        try:
            prog = json.loads(PROGRESS.read_text())
        except Exception:
            prog = {}
        p = prog.setdefault(_progress_key(pid, track), {"best": 0, "solved": False, "attempts": 0})
        p["attempts"] += 1
        score = result.get("score", {}).get("total", 0)
        p["best"] = max(p["best"], score)
        p["solved"] = p["solved"] or bool(result.get("solved"))
        p["last"] = score
        p["last_time"] = time.time()
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        PROGRESS.write_text(json.dumps(prog, indent=2))
        return p


# ----------------------------------------------------------------------------
# Static source rules
# ----------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    src = re.sub(r'"(\\.|[^"\\])*"', '""', src)
    return src


def check_rules(meta: dict, code: str) -> list[dict]:
    clean = strip_comments(code)
    results = []
    for rule in meta.get("rules", []):
        found = re.search(rule["pattern"], clean) is not None
        ok = found if rule.get("require", True) else not found
        results.append({"desc": rule["desc"], "ok": ok})
    return results


# ----------------------------------------------------------------------------
# Compile
# ----------------------------------------------------------------------------
def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _clean_paths(text: str, build_dir: Path, meta: dict) -> str:
    text = text.replace(str(build_dir / "user_kernel.cu"), "your_code.cu")
    text = text.replace(str(meta["dir"] / "test.cu"), "test.cu")
    text = text.replace(str(CHECKER / "harness.cuh"), "harness.cuh")
    # compute-sanitizer prints only the basename (user_kernel.cu:NN); show one consistent name everywhere.
    text = re.sub(r"\buser_kernel\.cu\b", "your_code.cu", text)
    return text


def compile_submission(meta: dict, code: str, tag: str) -> dict:
    """Compile test.cu + code. Returns {ok, log, binary, build_dir, cached}."""
    test_src = (meta["dir"] / "test.cu").read_text()
    harness_src = (CHECKER / "harness.cuh").read_text()
    flags = ["-std=c++17", "-O2", f"-arch={ARCH}", "-lineinfo"] + meta.get("nvcc_flags", [])
    key = _hash(code, test_src, harness_src, " ".join(flags), ARCH)
    build_dir = BUILD / meta["id"] / tag
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / f"test_{key}"
    if binary.exists():
        return {"ok": True, "log": "", "binary": binary, "build_dir": build_dir, "cached": True}
    for old in build_dir.glob("test_*"):
        old.unlink(missing_ok=True)
    (build_dir / "user_kernel.cu").write_text(code)
    cmd = [NVCC, *flags, f"-I{CHECKER}", f"-I{build_dir}", str(meta["dir"] / "test.cu"), "-o", str(binary)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "log": "nvcc timed out", "binary": None, "build_dir": build_dir, "cached": False}
    log = _clean_paths((p.stdout + p.stderr).strip(), build_dir, meta)
    ok = p.returncode == 0 and binary.exists()
    return {"ok": ok, "log": log, "binary": binary if ok else None, "build_dir": build_dir, "cached": False}


def parse_diagnostics(log: str) -> list[dict]:
    """Extract (line, severity, message) for errors in the user's file."""
    diags = []
    for m in re.finditer(r"your_code\.cu\((\d+)\): (error|warning)[^:]*: ([^\n]*)", log):
        diags.append({"line": int(m.group(1)), "severity": m.group(2), "message": m.group(3).strip()})
    return diags


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
MAX_RAW_OUTPUT = 16 * 1024 * 1024   # bounded, but large enough for a full --selftest/--cross-oracle report


def _run(cmd: list[str], timeout: int, env: dict | None = None) -> tuple[str, int, bool]:
    """Run a child with a hard cap on captured output.

    stdout and stderr share one pipe (the caller only wants text, in order).
    A child that prints/emits without bound is killed after MAX_RAW_OUTPUT
    bytes, instead of letting `communicate()` use all available memory.
    """
    # Own process group: compute-sanitizer runs the program as a child, and killing only the wrapper would leave a hung kernel spinning on the GPU.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                         env=env, bufsize=0)
    chunks: list[bytes] = []
    total = 0
    truncated = False
    timed_out = False
    deadline = time.monotonic() + timeout
    fd = p.stdout.fileno()
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                _kill_group(p)
                break
            try:
                ready, _, _ = select.select([fd], [], [], min(0.1, remaining))
            except (OSError, ValueError):
                break
            if not ready:
                if p.poll() is not None:
                    # Drain whatever is still buffered, then stop.
                    try:
                        data = os.read(fd, 65536)
                    except OSError:
                        data = b""
                    if not data:
                        break
                    room = MAX_RAW_OUTPUT - total
                    if room > 0:
                        chunks.append(data[:room])
                        total += min(len(data), room)
                    if len(data) > room:
                        truncated = True
                        _kill_group(p)
                        break
                continue
            try:
                data = os.read(fd, 65536)
            except OSError:
                break
            if not data:
                break
            room = MAX_RAW_OUTPUT - total
            if room > 0:
                chunks.append(data[:room])
                total += min(len(data), room)
            if len(data) > room:
                truncated = True
                _kill_group(p)
                break
        if p.poll() is None:
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(p)
                p.wait()
    except BaseException:
        _kill_group(p)
        p.wait()
        raise
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
    text = b"".join(chunks).decode(errors="replace")
    if truncated:
        text += "\n... (output truncated)"
    if timed_out:
        text += "\n... (timed out)"
    return text, -1 if timed_out else p.returncode, timed_out


def _kill_group(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


MAX_EVENTS = 20_000
MAX_EVENT_CHARS = 2_000_000
MAX_CHECKS = 20_000


def parse_harness_output(raw: str) -> dict:
    user_lines: list[str] = []
    res = {"device": None, "plan": [], "tests": [], "perf": [], "fatal": None, "done": False, "stopped": False,
           "resources": None, "resources_all": [], "stdout": "", "malformed": [], "cache_error": None,
           "compile_error": None}
    seen_plan = False
    seen_perf: set[str] = set()
    seen_tests: set[str] = set()
    n_events = 0

    def bad(msg: str):
        if len(res["malformed"]) < 20:
            res["malformed"].append(msg)

    for line in raw.splitlines():
        if not line.startswith("@@PZ "):
            if line.strip() or user_lines:
                user_lines.append(line)
            continue
        payload = line[5:]
        if len(payload) > MAX_EVENT_CHARS:
            bad("event is too large")
            continue
        n_events += 1
        if n_events > MAX_EVENTS:
            bad("too many events")
            break
        try:
            ev = json.loads(payload)
        except json.JSONDecodeError:
            bad("invalid JSON event")
            continue
        if not isinstance(ev, dict):
            bad("event is not a JSON object")
            continue
        t = ev.get("type")
        if not isinstance(t, str):
            bad("event has no string type")
            continue
        if t == "device":
            if not isinstance(ev.get("name"), str):
                bad("device event has no name")
                continue
            res["device"] = ev
        elif t == "plan":
            if seen_plan:
                bad("duplicate plan event")
                continue
            seen_plan = True
            tests = ev.get("tests")
            if not isinstance(tests, list) or not all(isinstance(p, dict) and isinstance(p.get("name"), str) for p in tests):
                bad("plan event has no test list")
                continue
            names = [p["name"] for p in tests]
            if len(names) != len(set(names)):
                bad("plan has duplicate test names")
                continue
            res["plan"] = tests
        elif t == "test":
            name = ev.get("name")
            if not isinstance(name, str):
                bad("test event has no name")
                continue
            checks = ev.get("checks")
            if not isinstance(checks, list) or not all(
                    isinstance(c, dict) and isinstance(c.get("label"), str) and isinstance(c.get("passed"), bool)
                    for c in checks):
                bad(f"test {name!r} has malformed checks")
                continue
            if len(checks) > MAX_CHECKS:
                bad(f"test {name!r} has too many checks")
                continue
            if name in seen_tests:
                bad(f"duplicate test event {name!r}")
                continue
            seen_tests.add(name)
            res["tests"].append(ev)
        elif t == "perf":
            name = ev.get("name")
            ms = ev.get("ms")
            if not isinstance(name, str) or not isinstance(ms, (int, float)) or not math.isfinite(float(ms)) or ms <= 0:
                bad("perf event needs a name and a finite positive ms")
                continue
            if name in seen_perf:
                bad(f"duplicate perf event {name!r}")
                continue
            seen_perf.add(name)
            for k in ("min_ms", "max_ms", "gbps", "gflops"):
                if k in ev and (not isinstance(ev[k], (int, float)) or not math.isfinite(float(ev[k]))):
                    bad(f"perf {name!r} has a non-finite {k}")
                    break
            res["perf"].append(ev)
        elif t == "fatal":
            if not isinstance(ev.get("message"), str):
                bad("fatal event has no message")
                continue
            res["fatal"] = ev["message"]
        elif t == "compile_error":   # Triton harness: syntax/compile error at the first launch
            res["compile_error"] = ev
        elif t == "cache_error":     # trusted driver: a damaged Triton cache, not user text
            res["cache_error"] = ev
        elif t == "done":
            res["done"] = True
        elif t == "stopped":
            res["stopped"] = True
        elif t == "resources":   # optional, used by arena program/design problems
            res["resources"] = ev
            res["resources_all"].append(ev)
        # Unknown event types are ignored (forward compatibility).
    while user_lines and not user_lines[-1].strip():
        user_lines.pop()
    out = "\n".join(user_lines)
    if len(out) > MAX_OUTPUT:
        out = out[:MAX_OUTPUT] + "\n... (output truncated)"
    res["stdout"] = out
    return res


def run_tests(binary: Path, extra_args: list[str] | None = None) -> dict:
    raw, rc, timed_out = _run([str(binary), *(extra_args or [])], RUN_TIMEOUT)
    res = parse_harness_output(raw)
    res["returncode"] = rc
    res["timed_out"] = timed_out
    if timed_out:
        res["fatal"] = (f"Timed out after {RUN_TIMEOUT}s. A kernel probably never finishes: an infinite loop, "
                        "or a __syncthreads() that not every thread in the block reaches (deadlock).")
    elif not res["done"] and not res["fatal"]:
        res["fatal"] = f"The test program crashed (exit code {rc})."
    return res


# ----------------------------------------------------------------------------
# Sanitizers
# ----------------------------------------------------------------------------
def run_sanitizer(binary: Path, tool: str, build_dir: Path, meta: dict) -> dict:
    cmd = [SANITIZER, "--tool", tool, "--print-limit", "8", "--error-exitcode", "99"]
    if tool == "racecheck":
        cmd += ["--racecheck-report", "all"]
    cmd += [str(binary), "--sanitize"]
    limit = RACECHECK_TIMEOUT if tool == "racecheck" else SANITIZE_TIMEOUT
    raw, rc, timed_out = _run(cmd, limit)
    report_lines = []
    for line in raw.splitlines():
        if line.startswith("========="):
            s = line[9:].rstrip()
            if s.strip().startswith("Saved host backtrace") or "Host Frame:" in s:
                continue
            report_lines.append(s)
    report = _clean_paths("\n".join(report_lines).strip(), build_dir, meta)
    if timed_out:
        why = ("racecheck timed out. This usually means your kernel produces a very large number of shared-memory "
               "hazards (a missing or misplaced __syncthreads() is the usual cause). Fix the hazards reported below "
               "first, then run again." if tool == "racecheck" else
               f"{tool} timed out after {limit}s. Look for an infinite loop or a barrier that not every thread reaches.")
        return {"tool": tool, "clean": False, "summary": f"timed out after {limit}s",
                "report": (why + ("\n\n" + report[-4000:] if report else ""))}
    clean = True
    summary = "no issues"
    m = re.search(r"ERROR SUMMARY: (\d+) error", raw)
    if m:
        n = int(m.group(1))
        clean = n == 0
        summary = "no errors" if clean else f"{n} error(s)"
    m = re.search(r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)", raw)
    if m:
        hz = int(m.group(1))
        clean = clean and hz == 0
        summary = "no shared-memory races" if hz == 0 else f"{hz} shared-memory hazard(s): {m.group(2)} error(s), {m.group(3)} warning(s)"
    if rc == 99:
        clean = False
    # The run under the sanitizer must itself complete.
    if "@@PZ {\"type\":\"done\"}" not in raw and clean:
        if "@@PZ {\"type\":\"fatal\"" in raw:
            clean = False
            summary = "program hit a fatal CUDA error"
    if len(report) > 6000:
        report = report[:6000] + "\n... (report truncated)"
    return {"tool": tool, "clean": clean, "summary": summary, "report": report if not clean else ""}


# ----------------------------------------------------------------------------
# Reference performance (the official solution, timed on this GPU, cached)
# ----------------------------------------------------------------------------
_ref_lock = threading.Lock()


def reference_perf(meta: dict, device_name: str) -> dict:
    sol = (meta["dir"] / "solution.cu").read_text()
    cache_file = BUILD / "ref_perf.json"
    key = f"{meta['id']}|{device_name}|{_hash(sol, (meta['dir'] / 'test.cu').read_text(), (CHECKER / 'harness.cuh').read_text())}"
    with _ref_lock:
        try:
            cache = json.loads(cache_file.read_text())
        except Exception:
            cache = {}
        if key in cache:
            return cache[key]
        comp = compile_submission(meta, sol, "reference")
        if not comp["ok"]:
            return {}
        res = run_tests(comp["binary"])
        perf = {p["name"]: p for p in res["perf"]}
        cache[key] = perf
        BUILD.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1))
        return perf


def perf_tier(ratio: float) -> tuple[float, str]:
    """ratio = your time / reference time."""
    for limit, frac, label in [(1.15, 1.0, "gold"), (1.6, 0.75, "silver"), (2.5, 0.5, "bronze"), (5.0, 0.25, "slow")]:
        if ratio <= limit:
            return frac, label
    return 0.0, "very slow"


# ----------------------------------------------------------------------------
# The whole pipeline
# ----------------------------------------------------------------------------
def check(pid: str, code: str, run_sanitizers: bool = True, record: bool = True, track: str = "cuda") -> dict:
    """Judge one submission with the runner of its track (RUNNERS). CUDA is the only runner so far."""
    runner = RUNNERS.get(tracks.get_track(track)["runner"])
    if runner is None:
        raise NotImplementedError(f"the {track} track has no runner yet")
    return runner(get_puzzle(pid, track), code, run_sanitizers, record)


def check_cuda(meta: dict, code: str, run_sanitizers: bool = True, record: bool = True) -> dict:
    """The CUDA runner (nvcc + harness.cuh + compute-sanitizer). Unchanged behaviour."""
    pid = meta["id"]
    t0 = time.time()
    scoring = {**DEFAULT_SCORING, **meta.get("scoring", {})}
    result: dict = {"puzzle": pid, "track": "cuda", "language": "cuda", "status": "ok", "solved": False}

    result["rules"] = check_rules(meta, code)

    with GPU_LOCK:
        comp = compile_submission(meta, code, "user")
        result["compile"] = {"ok": comp["ok"], "log": comp["log"], "diagnostics": parse_diagnostics(comp["log"]),
                             "cached": comp["cached"]}
        if not comp["ok"]:
            result["status"] = "compile_error"
            result["score"] = {"total": 0, "tests": 0, "tests_max": scoring["tests"], "sanitizer": 0,
                               "sanitizer_max": scoring["sanitizer"], "perf": 0, "perf_max": scoring["perf"]}
            result["elapsed"] = round(time.time() - t0, 2)
            if record:
                result["progress"] = record_progress(pid, result)
            return result

        run = run_tests(comp["binary"])
        result.update({k: run[k] for k in ("device", "stdout", "fatal", "timed_out")})

        # Merge plan with results so tests that never ran still show up.
        by_name = {t["name"]: t for t in run["tests"]}
        tests = []
        for p in run["plan"]:
            t = by_name.get(p["name"])
            if t is None:
                t = {"name": p["name"], "points": p["points"], "passed": False, "not_run": True, "checks": []}
            tests.append(t)
        result["tests"] = tests
        total_pts = sum(p["points"] for p in run["plan"]) or 1
        earned = sum(t["points"] for t in tests if t.get("passed"))
        all_pass = bool(run["plan"]) and earned == total_pts and not run["fatal"]

        # Sanitizers: always run (they're the best debugging tool), but only award points when tests pass.
        san_results = []
        if run_sanitizers and not run["timed_out"]:
            for tool in ["memcheck", *meta.get("sanitizers", [])]:
                san_results.append(run_sanitizer(comp["binary"], tool, comp["build_dir"], meta))
        result["sanitizer"] = san_results
        san_clean = bool(san_results) and all(s["clean"] for s in san_results)

        # Performance
        perf_rows = []
        perf_frac = 0.0
        if scoring["perf"] and all_pass and run["perf"]:
            ref = reference_perf(meta, (run["device"] or {}).get("name", "?"))
            fracs = []
            for p in run["perf"]:
                r = ref.get(p["name"])
                row = {**p}
                if r:
                    ratio = p["ms"] / max(r["ms"], 1e-6)
                    frac, tier = perf_tier(ratio)
                    row.update({"ref_ms": r["ms"], "ratio": ratio, "tier": tier, "ref_gbps": r.get("gbps"),
                                "ref_gflops": r.get("gflops")})
                    fracs.append(frac)
                perf_rows.append(row)
            perf_frac = sum(fracs) / len(fracs) if fracs else 0.0
        elif run["perf"]:
            perf_rows = run["perf"]
        result["perf"] = perf_rows

    rules_ok = all(r["ok"] for r in result["rules"])
    s_tests = scoring["tests"] * earned / total_pts
    s_san = scoring["sanitizer"] if (all_pass and san_clean) else 0
    s_perf = scoring["perf"] * perf_frac
    total = s_tests + s_san + s_perf
    if not rules_ok:
        total *= 0.5
    result["score"] = {"total": round(total), "tests": round(s_tests, 1), "tests_max": scoring["tests"],
                       "sanitizer": s_san, "sanitizer_max": scoring["sanitizer"], "perf": round(s_perf, 1),
                       "perf_max": scoring["perf"], "rules_penalty": not rules_ok}
    result["solved"] = all_pass and san_clean and rules_ok
    if run["timed_out"]:
        result["status"] = "timeout"
    elif run["fatal"]:
        result["status"] = "runtime_error"
    result["elapsed"] = round(time.time() - t0, 2)
    if record:
        result["progress"] = record_progress(pid, result)
    return result


# ----------------------------------------------------------------------------
# Triton runner: one fresh Python child process per submission (harness_triton.py), same event protocol as harness.cuh
# ----------------------------------------------------------------------------
TRITON_HARNESS = CHECKER / "harness_triton.py"
TRITON_BUILD = BUILD / "triton"
TRITON_RUN_TIMEOUT = 45          # a cold process needs about 2 s; a hung kernel is killed after this
TRITON_SCORING = {"tests": 70, "memory": 30, "perf": 0}
TRITON_MEMORY_CHECKED = [
    "writes just before or after each output buffer (a guard zone of 4 MiB on each side, filled with a known pattern)",
    "reads and writes just outside each input buffer (1 MiB zones; a write there is reported, a read shows only if the answer changes)",
    "writes far outside every buffer, when they end in an illegal-address error (reported as a Runtime Error)",
    "inputs that your kernel changed",
]
TRITON_MEMORY_NOT_CHECKED = [
    "out-of-bounds reads (a read past the end returns whatever is there and changes nothing in memory)",
    "small overruns that stay inside a block the allocator reserved, and writes that skip over the guard zones",
    "data races: Triton has no race checker, so a race shows up only as a wrong answer",
]


def _triton_python_and_env() -> tuple[str, dict]:
    import system
    env = system.Env()
    e = system.triton_child_env(env)
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    e.pop("PZ_NONCE", None)
    return system.triton_python(env), e


def _scrub_events(raw: str, nonce: str) -> str:
    """Keep only the events that carry this run's nonce (as plain `@@PZ `); any other line that looks like an event is text."""
    out = []
    mark = f"@@PZ:{nonce} "
    for line in raw.split("\n"):
        if line.startswith(mark):
            out.append("@@PZ " + line[len(mark):])
        elif line.startswith("@@PZ"):
            out.append("(not an event) " + line)
        else:
            out.append(line)
    return "\n".join(out)


def _triton_exec(meta: dict, code: str, tag: str, extra_args: list[str] | None = None) -> dict:
    """Write your_code.py (a real file: @triton.jit reads its own source) and run the harness on it. Returns parse_harness_output's dict
    plus returncode, timed_out and the Triton `cache_retry` flag."""
    import secrets
    build_dir = TRITON_BUILD / meta["id"] / tag
    build_dir.mkdir(parents=True, exist_ok=True)
    user = build_dir / "your_code.py"
    user.write_text(code)
    py, env = _triton_python_and_env()
    limit = int(meta.get("time_limit", TRITON_RUN_TIMEOUT))
    retried = False
    while True:
        nonce = secrets.token_hex(8)
        cmd = [py, str(TRITON_HARNESS), "--test", str(meta["dir"] / "test.py"), "--user", str(user), *(extra_args or [])]
        raw, rc, timed_out = _run(cmd, limit, {**env, "PZ_NONCE": nonce})
        raw = _scrub_events(raw, nonce)
        # A damaged cache entry ("device kernel image is invalid") is rebuilt once. Only a cache inside this project's build dir is deleted.
        cache = Path(env.get("TRITON_CACHE_DIR", ""))
        if not retried and "device kernel image is invalid" in raw and cache.is_dir() and BUILD in cache.resolve().parents:
            shutil.rmtree(cache, ignore_errors=True)
            retried = True
            continue
        break
    res = parse_harness_output(raw)
    res["returncode"], res["timed_out"], res["cache_retry"] = rc, timed_out, retried
    res["build_dir"] = build_dir
    if timed_out:
        res["fatal"] = (f"Timed out after {limit}s. A kernel probably never finishes (an infinite loop), or your Python code loops forever. "
                        "Only the tests before it were judged.")
    elif not res["done"] and not res["fatal"] and not res.get("compile_error"):
        res["fatal"] = f"The test program crashed (exit code {rc}). See the program output."
    return res


_tref_lock = threading.Lock()


def triton_reference_perf(meta: dict, device_name: str) -> dict:
    """The reference solution's timings on this machine: the median of 3 runs of the harness (cached by source, device and versions)."""
    sol = (meta["dir"] / "solution.py").read_text()
    test_src = (meta["dir"] / "test.py").read_text()
    cache_file = BUILD / "ref_perf_triton.json"
    key = f"{meta['id']}|{device_name}|{_hash(sol, test_src, TRITON_HARNESS.read_text(), 'v1')}"
    with _tref_lock:
        try:
            cache = json.loads(cache_file.read_text())
        except Exception:
            cache = {}
        if key in cache:
            return cache[key]
        runs = []
        for _ in range(3):
            res = _triton_exec(meta, sol, "reference")
            if not res["done"]:
                return {}
            runs.append({p["name"]: p for p in res["perf"]})
        perf = {}
        for name in runs[0]:
            rows = sorted((r[name] for r in runs if name in r), key=lambda p: p["ms"])
            perf[name] = rows[len(rows) // 2]
        cache[key] = perf
        BUILD.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1))
        return perf


def _syntax_error_log(e: SyntaxError) -> tuple[str, list[dict]]:
    line = e.lineno or 1
    log = f"your_code.py:{line}:{e.offset or 0}: error: SyntaxError: {e.msg}"
    if (e.text or "").strip():
        log += "\n    " + e.text.strip()
    return log, [{"line": line, "col": e.offset or 0, "severity": "error", "message": f"SyntaxError: {e.msg}"}]


def _zero_score(scoring: dict) -> dict:
    return {"total": 0, "tests": 0, "tests_max": scoring["tests"], "sanitizer": 0, "sanitizer_max": 0,
            "memory": 0, "memory_max": scoring["memory"], "perf": 0, "perf_max": scoring["perf"]}


def check_triton(meta: dict, code: str, run_sanitizers: bool = True, record: bool = True) -> dict:
    """The Triton runner. Verdicts: Compile Error (syntax error or a Triton compile error at the first launch), Time Limit Exceeded,
    Runtime Error, Wrong Answer, Memory Error (a damaged guard zone: a PARTIAL check, see TRITON_MEMORY_*), Rule Violated, Accepted.
    There is no Race Detected: Triton has no race checker."""
    import ast
    import triton_rules
    pid = meta["id"]
    t0 = time.time()
    scoring = {**TRITON_SCORING, **meta.get("scoring", {})}
    result: dict = {"puzzle": pid, "track": "triton", "language": "triton", "status": "ok", "solved": False, "verdict": None,
                    "sanitizer": [], "memory": None, "perf": [], "tests": [], "rules": triton_rules.check_rules(meta, code)}

    def finish_compile(log, diags, kind):
        result["status"] = "compile_error"
        result["verdict"] = "Compile Error"
        result["compile"] = {"ok": False, "log": log, "diagnostics": diags, "cached": False, "kind": kind}
        result["score"] = _zero_score(scoring)
        result["elapsed"] = round(time.time() - t0, 2)
        if record:
            result["progress"] = record_progress(pid, result, "triton")
        return result

    try:
        ast.parse(code, filename="your_code.py")
    except SyntaxError as e:
        log, diags = _syntax_error_log(e)
        return finish_compile(log, diags, "syntax")

    with GPU_LOCK:
        run = _triton_exec(meta, code, "user")
        result.update({k: run[k] for k in ("device", "stdout", "fatal", "timed_out")})
        ce = run.get("compile_error")
        if ce:
            result["stdout"] = run["stdout"]
            return finish_compile(ce.get("log") or ce.get("message", ""), ce.get("diagnostics", []), ce.get("kind"))
        result["compile"] = {"ok": True, "log": "", "diagnostics": [], "cached": False}

        by_name = {t["name"]: t for t in run["tests"]}
        tests = []
        for p in run["plan"]:
            t = by_name.get(p["name"])
            if t is None:
                t = {"name": p["name"], "points": p["points"], "passed": False, "not_run": True, "checks": []}
            tests.append(t)
        result["tests"] = tests
        total_pts = sum(p["points"] for p in run["plan"]) or 1
        earned = sum(t["points"] for t in tests if t.get("passed"))
        all_pass = bool(run["plan"]) and earned == total_pts and not run["fatal"]

        # Memory check (partial): guard zones that were damaged, per test.
        damaged, n_memory_checks = [], 0
        for t in tests:
            for c in t.get("checks", []):
                if c.get("kind") == "memory":
                    n_memory_checks += 1
                    if not c["passed"]:
                        damaged.append({"test": t["name"], "message": c["message"]})
        clean = not damaged and n_memory_checks > 0 and not run["fatal"] and not run["timed_out"]
        result["memory"] = {
            "title": "Memory check (partial)", "clean": clean if (damaged or n_memory_checks) else None,
            "summary": ("no damage found in the guard zones" if clean else
                        f"{len(damaged)} guard zone(s) damaged" if damaged else "not completed (the program stopped early)"),
            "checked": TRITON_MEMORY_CHECKED, "not_checked": TRITON_MEMORY_NOT_CHECKED, "damaged": damaged,
        }

        # Performance: the Triton reference timed on this machine, with the same tier thresholds as CUDA.
        perf_rows, perf_frac = [], 0.0
        if scoring["perf"] and all_pass and run["perf"]:
            ref = triton_reference_perf(meta, (run["device"] or {}).get("name", "?"))
            fracs = []
            for p in run["perf"]:
                r = ref.get(p["name"])
                row = {**p}
                if r:
                    ratio = p["ms"] / max(r["ms"], 1e-6)
                    frac, tier = perf_tier(ratio)
                    row.update({"ref_ms": r["ms"], "ratio": ratio, "tier": tier, "ref_gbps": r.get("gbps"), "ref_gflops": r.get("gflops")})
                    fracs.append(frac)
                perf_rows.append(row)
            perf_frac = sum(fracs) / len(fracs) if fracs else 0.0
        elif run["perf"]:
            perf_rows = run["perf"]
        result["perf"] = perf_rows

    rules_ok = all(r["ok"] for r in result["rules"])
    s_tests = scoring["tests"] * earned / total_pts
    s_mem = scoring["memory"] if (all_pass and clean) else 0
    s_perf = scoring["perf"] * perf_frac
    total = s_tests + s_mem + s_perf
    if not rules_ok:
        total *= 0.5
    result["score"] = {"total": round(total), "tests": round(s_tests, 1), "tests_max": scoring["tests"], "sanitizer": 0, "sanitizer_max": 0,
                       "memory": s_mem, "memory_max": scoring["memory"], "perf": round(s_perf, 1), "perf_max": scoring["perf"],
                       "rules_penalty": not rules_ok}
    result["solved"] = all_pass and clean and rules_ok

    # Verdict, in the arena's order: Time Limit > Runtime Error > Wrong Answer > Memory Error > Rule Violated > Accepted.
    failed_checks = [(t, c) for t in tests for c in t.get("checks", []) if not c["passed"]]
    runtime_fail = any(c["label"] == "runtime" for _t, c in failed_checks)
    wrong = any(c.get("kind") != "memory" and c["label"] != "runtime" for _t, c in failed_checks) or any(t.get("not_run") for t in tests) and not run["fatal"] and not run["timed_out"]
    if run["timed_out"]:
        result["status"], result["verdict"] = "timeout", "Time Limit Exceeded"
    elif run["fatal"] or runtime_fail:
        result["status"], result["verdict"] = "runtime_error", "Runtime Error"
    elif wrong:
        result["verdict"] = "Wrong Answer"
    elif damaged:
        result["verdict"] = "Memory Error"
    elif not rules_ok:
        result["verdict"] = "Rule Violated"
    else:
        result["verdict"] = "Accepted"
    if run.get("cache_retry"):
        result["notes"] = ["The Triton cache held a damaged entry, so it was deleted and the run repeated once."]
    result["elapsed"] = round(time.time() - t0, 2)
    if record:
        result["progress"] = record_progress(pid, result, "triton")
    return result



# ----------------------------------------------------------------------------
# Metal runner: clang++ builds the test host once, the host compiles the
# learner's .metal at run time with newLibraryWithSource.
# ----------------------------------------------------------------------------
METAL_HARNESS = CHECKER / "harness_metal.h"
METAL_BUILD = BUILD / "metal"
METAL_RUN_TIMEOUT = 60
METAL_SCORING = {"tests": 50, "memory": 20, "perf": 30}
METAL_MEMORY_CHECKED = [
    "writes just before or after each output buffer (1024-element guard zones filled with 0xA5)",
    "the input arrays are compared with a copy after every test",
]
METAL_MEMORY_NOT_CHECKED = [
    "out-of-bounds reads: a read past the end returns whatever is in the buffer and changes nothing",
    "writes that skip over the guard zones",
    "data races: Metal has no race checker, so a race shows up only as a wrong answer",
]
METAL_VALIDATION_PATTERNS = re.compile(
    r"(?i)(failed\s+assertion|validate[A-Za-z]+\s*:|-\s*\[\s*MTL|metal\s+validation|"
    r"((metal|api|shader)\s+validation[^\n]*(error|fail|invalid|abort|assert))|"
    r"((error|fail|invalid|abort|assert)[^\n]*(metal|api|shader)\s+validation))")


def find_xcrun() -> str | None:
    return shutil.which("xcrun")


def metal_clangxx(xcrun: str | None = None) -> str | None:
    """The clang++ that Xcode's command line tools provide. None when xcrun cannot find it."""
    xcrun = xcrun or find_xcrun()
    if not xcrun:
        return None
    try:
        p = subprocess.run([xcrun, "-sdk", "macosx", "--find", "clang++"], capture_output=True, text=True, timeout=10)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if p.returncode != 0:
        return None
    line = p.stdout.strip().splitlines()
    return line[0] if line else None


def metal_build_command(test_mm: Path, binary: Path, include_dirs: list[Path], xcrun: str | None = None) -> list[str]:
    """The exact clang++ command used to build one puzzle's test host (also unit-tested on Linux)."""
    xcrun = xcrun or find_xcrun() or "xcrun"
    cmd = [xcrun, "clang++", "-std=c++17", "-fobjc-arc", "-O2", "-Wno-deprecated-declarations"]
    for d in include_dirs:
        cmd += ["-I", str(d)]
    cmd += [str(test_mm), "-o", str(binary), "-framework", "Metal", "-framework", "Foundation"]
    return cmd


def parse_metal_diagnostics(log: str) -> list[dict]:
    """Map Metal compiler lines in the learner file to the learner's line numbers."""
    out = []
    for m in re.finditer(r"(?:program_source|your_code\.metal):(\d+):(\d+):[ ]*(error|warning):[ ]*([^\n]*)", log):
        out.append({"line": int(m.group(1)), "col": int(m.group(2)), "severity": m.group(3),
                    "message": m.group(4).strip()})
    return out


def _metal_host_build_hint(log: str) -> str | None:
    """A fix for the common Mac toolchain failures, or None when the error looks like test.mm."""
    low = log.lower()
    if "license" in low:
        return ("The Xcode/command-line-tools license has not been accepted. With full Xcode run "
                "`sudo xcodebuild -license accept`. With only the command line tools, run "
                "`xcode-select --install` again or `sudo xcode-select --reset`; the CLT installer accepts its own license.")
    if ("invalid active developer path" in low or "unable to find utility" in low
            or "xcrun: error" in low or "active developer directory" in low):
        return ("The active developer directory or the command line tools are broken. Run "
                "`xcode-select --install`. If full Xcode was moved or deleted, run `sudo xcode-select --reset` "
                "(or reinstall the command line tools).")
    if ("sdk" in low and ("not found" in low or "cannot" in low)) or "no such file or directory" in low:
        return ("The macOS SDK or a toolchain file is missing. Run `xcode-select --install`; if full Xcode was "
                "moved or deleted, run `sudo xcode-select --reset`.")
    return None


def compile_metal(meta: dict, code: str, tag: str) -> dict:
    """Compile test.mm + harness; write the learner's source for the runtime Metal compile.
    Returns {ok, log, binary, user, build_dir, cached}."""
    test_mm = meta["dir"] / "test.mm"
    if not test_mm.exists():
        return {"ok": False, "log": f"internal: {test_mm} is missing", "binary": None, "user": None,
                "build_dir": None, "cached": False}
    harness_src = METAL_HARNESS.read_text()
    test_src = test_mm.read_text()
    xcrun = find_xcrun()
    build_dir = METAL_BUILD / meta["id"] / tag
    build_dir.mkdir(parents=True, exist_ok=True)
    user = build_dir / "your_code.metal"
    user.write_text(code)
    if not xcrun:
        return {"ok": False, "log": "xcrun was not found. Install the Xcode command line tools with "
                                    "`xcode-select --install`; if full Xcode was moved or deleted, run "
                                    "`sudo xcode-select --reset`.", "binary": None, "user": user,
                "build_dir": build_dir, "cached": False}
    clangxx = metal_clangxx(xcrun)
    if not clangxx:
        return {"ok": False, "log": "xcrun could not find clang++, so the command line tools are incomplete or the "
                                    "active developer directory is wrong. Run `xcode-select --install`; if full Xcode "
                                    "was moved or deleted, run `sudo xcode-select --reset`.", "binary": None,
                "user": user, "build_dir": build_dir, "cached": False}
    key = _hash(test_src, harness_src, str(meta["dir"]), "metal-v1")
    binary = build_dir / f"test_{key}"
    if binary.exists():
        return {"ok": True, "log": "", "binary": binary, "user": user, "build_dir": build_dir, "cached": True}
    for old in build_dir.glob("test_*"):
        old.unlink(missing_ok=True)
    cmd = metal_build_command(test_mm, binary, [CHECKER, meta["dir"]], xcrun)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "log": "clang++ timed out", "binary": None, "user": user,
                "build_dir": build_dir, "cached": False}
    log = (p.stdout + p.stderr).strip()
    log = log.replace(str(test_mm), "test.mm").replace(str(METAL_HARNESS), "harness_metal.h")
    ok = p.returncode == 0 and binary.exists()
    if not ok:
        hint = _metal_host_build_hint(log)
        if hint:
            log = hint + "\n\n" + log
        else:
            log = ("The Objective-C++ test host did not compile. This is usually a bug in the puzzle's test.mm, not "
                   "in your .metal file.\n" + log)
    return {"ok": ok, "log": log, "binary": binary if ok else None, "user": user,
            "build_dir": build_dir, "cached": False}


def run_metal(meta: dict, comp: dict, extra_args: list[str] | None = None) -> dict:
    limit = int(meta.get("time_limit", METAL_RUN_TIMEOUT))
    raw, rc, timed_out = _run([str(comp["binary"]), "--user", str(comp["user"]), *(extra_args or [])], limit)
    res = parse_harness_output(raw)
    res["returncode"], res["timed_out"] = rc, timed_out
    if timed_out:
        res["fatal"] = (f"Timed out after {limit}s. A kernel probably never finishes (an infinite loop), or your "
                        "kernel waits forever. Only the tests before it were judged.")
    elif not res["done"] and not res["fatal"] and not res.get("compile_error"):
        res["fatal"] = f"The test program crashed (exit code {rc}). See the program output."
    return res


def metal_validation(meta: dict, comp: dict) -> dict:
    """Optional API/shader validation pass (MTL_DEBUG_LAYER + MTL_SHADER_VALIDATION)."""
    env = {**os.environ, "MTL_DEBUG_LAYER": "1", "MTL_SHADER_VALIDATION": "1"}
    limit = int(meta.get("time_limit", METAL_RUN_TIMEOUT))
    raw, rc, timed_out = _run([str(comp["binary"]), "--user", str(comp["user"]), "--sanitize", "--no-perf"],
                              limit, env)
    res = parse_harness_output(raw)
    out_lines = [line for line in raw.splitlines() if not line.startswith("@@PZ ")]
    bad = [line.strip() for line in out_lines if METAL_VALIDATION_PATTERNS.search(line)]
    clean = (not timed_out) and rc == 0 and res["done"] and not res["fatal"] and not bad
    if timed_out:
        summary = "the Metal validation run timed out"
    elif rc == -6:
        summary = "Metal API validation stopped the program (SIGABRT)"
    elif rc != 0 or not res["done"]:
        summary = f"Metal API validation stopped the program (exit code {rc})"
    elif bad:
        summary = f"{len(bad)} Metal API/shader validation message(s)"
    else:
        summary = "no Metal API/shader validation errors were reported"
    report_lines = bad[:]
    if not clean:
        # The debug layer often aborts after printing a validation assertion;
        # include the tail so the owner and the UI always have an explanation.
        for line in out_lines[-20:]:
            if line.strip() and line not in report_lines:
                report_lines.append(line.strip())
    if not report_lines and not clean:
        report_lines = ["The Metal validation process produced no output before it stopped."]
    return {"ran": True, "clean": clean, "summary": summary, "report": "\n".join(report_lines[:20])}


_metal_ref_lock = threading.Lock()


def metal_reference_perf(meta: dict, device_name: str) -> dict:
    sol = (meta["dir"] / "solution.metal").read_text()
    test_src = (meta["dir"] / "test.mm").read_text()
    cache_file = BUILD / "ref_perf_metal.json"
    key = f"{meta['id']}|{device_name}|{_hash(sol, test_src, METAL_HARNESS.read_text(), 'metal-v1')}"
    with _metal_ref_lock:
        try:
            cache = json.loads(cache_file.read_text())
        except Exception:
            cache = {}
        if key in cache:
            return cache[key]
        comp = compile_metal(meta, sol, "reference")
        if not comp["ok"]:
            return {}
        runs = []
        for _ in range(3):
            res = run_metal(meta, comp)
            if not res["done"]:
                return {}
            runs.append({p["name"]: p for p in res["perf"]})
        perf = {}
        for name in runs[0]:
            rows = sorted((r[name] for r in runs if name in r), key=lambda p: p["ms"])
            perf[name] = rows[len(rows) // 2]
        cache[key] = perf
        BUILD.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1))
        return perf


def _metal_zero_score(scoring: dict) -> dict:
    return {"total": 0, "tests": 0, "tests_max": scoring["tests"], "sanitizer": 0, "sanitizer_max": 0,
            "memory": 0, "memory_max": scoring["memory"], "perf": 0, "perf_max": scoring["perf"]}


def check_metal(meta: dict, code: str, run_sanitizers: bool = True, record: bool = True) -> dict:
    """The Metal runner. Compile Error, Time Limit Exceeded, Runtime Error, Wrong Answer, Memory Error,
    Rule Violated or Accepted. There is no Race Detected: Metal has no race checker."""
    pid = meta["id"]
    t0 = time.time()
    scoring = {**METAL_SCORING, **meta.get("scoring", {})}
    result: dict = {"puzzle": pid, "track": "metal", "language": "metal", "status": "ok", "solved": False,
                    "verdict": None, "sanitizer": [], "memory": None, "perf": [], "tests": [],
                    "rules": check_rules(meta, code)}

    def finish_compile(log, diags):
        result["status"] = "compile_error"
        result["verdict"] = "Compile Error"
        result["compile"] = {"ok": False, "log": log, "diagnostics": diags, "cached": False}
        result["score"] = _metal_zero_score(scoring)
        result["elapsed"] = round(time.time() - t0, 2)
        if record:
            result["progress"] = record_progress(pid, result, "metal")
        return result

    with GPU_LOCK:
        comp = compile_metal(meta, code, "user")
        if not comp["ok"]:
            return finish_compile(comp["log"], [])
        run = run_metal(meta, comp)
        result.update({k: run[k] for k in ("device", "stdout", "fatal", "timed_out")})
        ce = run.get("compile_error")
        if ce:
            ce_log = ce.get("log") or ce.get("message", "")
            return finish_compile(ce_log, ce.get("diagnostics") or parse_metal_diagnostics(ce_log))
        result["compile"] = {"ok": True, "log": "", "diagnostics": [], "cached": comp["cached"]}

        by_name = {t["name"]: t for t in run["tests"]}
        tests = []
        for p in run["plan"]:
            t = by_name.get(p["name"])
            if t is None:
                t = {"name": p["name"], "points": p["points"], "passed": False, "not_run": True, "checks": []}
            tests.append(t)
        result["tests"] = tests
        total_pts = sum(p["points"] for p in run["plan"]) or 1
        earned = sum(t["points"] for t in tests if t.get("passed"))
        all_pass = bool(run["plan"]) and earned == total_pts and not run["fatal"]

        damaged, n_memory_checks = [], 0
        for t in tests:
            for c in t.get("checks", []):
                if c.get("kind") == "memory":
                    n_memory_checks += 1
                    if not c["passed"]:
                        damaged.append({"test": t["name"], "message": c["message"]})
        validation = None
        if run_sanitizers and all_pass and meta.get("metal_validation") and not run["timed_out"]:
            validation = metal_validation(meta, comp)
            if not validation["clean"]:
                damaged.append({"test": "Metal validation", "message": validation["summary"] +
                                (("\n" + validation["report"]) if validation.get("report") else "")})
        clean = not damaged and n_memory_checks > 0 and not run["fatal"] and not run["timed_out"]
        result["memory"] = {
            "title": "Memory check (partial)",
            "clean": clean if (damaged or n_memory_checks) else None,
            "summary": ("no damage found in the guard zones" if clean else
                        f"{len(damaged)} guard zone or validation problem(s)" if damaged else
                        "not completed (the program stopped early)"),
            "checked": METAL_MEMORY_CHECKED,
            "not_checked": METAL_MEMORY_NOT_CHECKED,
            "damaged": damaged,
            "validation": validation,
        }

        perf_rows, perf_frac = [], 0.0
        if scoring["perf"] and all_pass and run["perf"]:
            ref = metal_reference_perf(meta, (run["device"] or {}).get("name", "?"))
            fracs = []
            device_name = (run["device"] or {}).get("name", "?")
            for p in run["perf"]:
                r = ref.get(p["name"])
                row = {**p}
                if r:
                    ratio = p["ms"] / max(r["ms"], 1e-6)
                    frac, tier = perf_tier(ratio)
                    row.update({"ref_ms": r["ms"], "ratio": ratio, "tier": tier,
                                "ref_gbps": r.get("gbps"), "ref_gflops": r.get("gflops"),
                                "ref_device": device_name})
                    fracs.append(frac)
                perf_rows.append(row)
            perf_frac = sum(fracs) / len(fracs) if fracs else 0.0
        elif run["perf"]:
            perf_rows = run["perf"]
        result["perf"] = perf_rows

    rules_ok = all(r["ok"] for r in result["rules"])
    s_tests = scoring["tests"] * earned / total_pts
    s_mem = scoring["memory"] if (all_pass and clean) else 0
    s_perf = scoring["perf"] * perf_frac
    total = s_tests + s_mem + s_perf
    if not rules_ok:
        total *= 0.5
    result["score"] = {"total": round(total), "tests": round(s_tests, 1), "tests_max": scoring["tests"],
                       "sanitizer": 0, "sanitizer_max": 0, "memory": s_mem, "memory_max": scoring["memory"],
                       "perf": round(s_perf, 1), "perf_max": scoring["perf"], "rules_penalty": not rules_ok}
    result["solved"] = all_pass and clean and rules_ok

    failed_checks = [(t, c) for t in tests for c in t.get("checks", []) if not c.get("passed")]
    runtime_fail = any(c["label"] == "runtime" for _t, c in failed_checks)
    wrong = any(c.get("kind") != "memory" and c["label"] != "runtime" for _t, c in failed_checks) or \
        (any(t.get("not_run") for t in tests) and not run["fatal"] and not run["timed_out"])
    if run["timed_out"]:
        result["status"], result["verdict"] = "timeout", "Time Limit Exceeded"
    elif run["fatal"] or runtime_fail:
        result["status"], result["verdict"] = "runtime_error", "Runtime Error"
    elif wrong:
        result["verdict"] = "Wrong Answer"
    elif damaged:
        result["verdict"] = "Memory Error"
    elif not rules_ok:
        result["verdict"] = "Rule Violated"
    else:
        result["verdict"] = "Accepted"
    result["elapsed"] = round(time.time() - t0, 2)
    if record:
        result["progress"] = record_progress(pid, result, "metal")
    return result


RUNNERS = {"cuda": check_cuda, "triton": check_triton, "metal": check_metal}   # track runner key -> fn(meta, code, run_sanitizers, record) -> result


def gpu_info() -> dict:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        name, cc, mem, drv = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "cc": cc, "memory": mem, "driver": drv}
    except Exception:
        return {"name": "unknown"}
