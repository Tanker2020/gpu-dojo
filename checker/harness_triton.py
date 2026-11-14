"""Triton puzzle test harness (the Python counterpart of harness.cuh).

It runs in the Triton environment's Python, as a fresh child process per submission:

    python harness_triton.py --test <puzzle>/test.py --user <build dir>/your_code.py [--no-perf] [--only NAME]

A puzzle's test.py does `import harness_triton as pz`, registers test cases with `pz.add_test(...)`, may register one
tiny `pz.warmup(...)` launch, and calls nothing else. The harness loads the user's file as a REAL file (a `@triton.jit`
function cannot be defined by `exec`: Triton reads its source text), runs the tests and prints events.

Event protocol: the same JSON events as harness.cuh (device, plan, test, perf, fatal, done, stopped) plus
`compile_error`. Every event is one line `@@PZ:<nonce> {json}` (the nonce comes from the environment variable PZ_NONCE,
which the runner makes up for each run and removes again). The user's own prints and `tl.device_print` output are
ordinary stdout noise: they cannot be mistaken for an event, because nobody else knows the nonce, and the runner turns
any other line that starts with `@@PZ` into plain text. Events are written to a duplicate of the original stdout
(file descriptor), user prints are capped at 100 KB.

What the harness checks, and what it does not (the results panel says the same):
  * guard canaries: each output buffer sits between two 4 MiB zones filled with 0xA5; each input buffer between two 1 MiB
    zones filled with 0xFF (NaN as float32). A write that lands in a zone is reported ("... bounds", kind "memory").
  * a write far outside every zone either lands in other memory (not seen) or ends in an illegal-address error (Runtime Error).
  * out-of-bounds READS are not checked, small overruns inside the allocator's blocks are not checked, and data races
    are not checked (a race shows up only as a wrong answer).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import json
import math
import os
import re
import sys
import time
import traceback

# `import harness_triton` from test.py must give THIS module (state is shared), not a second copy.
sys.modules.setdefault("harness_triton", sys.modules[__name__])

import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402

NONCE = os.environ.pop("PZ_NONCE", "")
_EV_FD = os.dup(1)
GUARD_OUT = 4 << 20          # bytes on each side of an output buffer
GUARD_IN = 1 << 20           # bytes on each side of an input buffer
CANARY, POISON, FILL = 0xA5, 0xFF, 0x7F
USER_FILE = "your_code.py"


# ----------------------------------------------------------------------------
# Events
# ----------------------------------------------------------------------------
def emit(obj) -> None:
    try:
        sys.stdout.flush()
    except Exception:
        pass
    data = ("\n@@PZ%s %s\n" % (":" + NONCE if NONCE else "", json.dumps(obj, separators=(",", ":"), allow_nan=False))).encode()
    while data:
        n = os.write(_EV_FD, data)
        data = data[n:]


def num(v):
    """A JSON-safe number: nan and infinities as the strings the CUDA harness uses."""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float("%.7g" % v)


def fmt_num(v) -> str:
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return "%.6g" % v


class _Cap(io.TextIOBase):
    """The user's prints, capped so a print loop cannot fill memory."""

    def __init__(self, real, limit=100_000):
        self.real, self.limit, self.n, self.said = real, limit, 0, False

    def write(self, s):
        if self.n < self.limit:
            part = s[: self.limit - self.n]
            self.real.write(part)
            self.n += len(part)
        elif not self.said:
            self.said = True
            self.real.write("\n... (output truncated)\n")
        return len(s)

    def flush(self):
        self.real.flush()

    def fileno(self):
        return self.real.fileno()

    def isatty(self):
        return False


# ----------------------------------------------------------------------------
# Options, registry, the current test
# ----------------------------------------------------------------------------
class Options:
    perf = True
    only = ""
    examples_only = False


opts = Options()


class Failure(Exception):
    def __init__(self, msg, fatal=False):
        super().__init__(msg)
        self.fatal = fatal


class CompileFailure(Exception):
    """Raised inside the harness to stop everything with a compile_error event."""

    def __init__(self, event):
        super().__init__(event.get("message", "compile error"))
        self.event = event


_registry: list[dict] = []
_warmup = None
_user = None
_user_path = ""
_test_path = ""


class Current:
    def __init__(self):
        self.passed = True
        self.checks, self.shows, self.info, self.params = [], [], [], []
        self.launch = None
        self.launches = 0


_cur: Current | None = None
_launch_total = 0


def add_test(name, points, fn, heavy=False, example=False):
    _registry.append({"name": name, "points": points, "fn": fn, "heavy": heavy, "example": example})


def warmup(fn):
    """One tiny launch of the user's kernel before the tests. Triton compiles at the first launch, so this is where a
    compile error is found and told apart from a runtime error."""
    global _warmup
    _warmup = fn


def user():
    """The user's module (loaded from the real file your_code.py)."""
    return _user


def record_check(label, ok, msg, extra=None):
    if _cur is None:
        return
    if not ok:
        _cur.passed = False
    c = {"label": label, "passed": bool(ok), "message": msg}
    if extra:
        c.update(extra)
    _cur.checks.append(c)


def info(key, value):
    if _cur is not None:
        _cur.info.append([key, str(value)])


def param(key, value):
    if _cur is not None:
        _cur.params.append([key, str(value)])


# ----------------------------------------------------------------------------
# Launch bookkeeping: count the user's real kernel launches and show the launch configuration
# ----------------------------------------------------------------------------
def _install_launch_hook():
    from triton.runtime.jit import JITFunction
    orig = JITFunction.run

    def run(self, *args, **kwargs):
        global _launch_total
        _launch_total += 1
        if _cur is not None:
            _cur.launches += 1
            if _cur.launch is None:
                grid = kwargs.get("grid")
                kw = {k: v for k, v in kwargs.items() if k not in ("grid", "warmup")}
                _cur.launch = {"kernel": getattr(self, "__name__", "?"),
                               "grid": grid if isinstance(grid, (tuple, list)) else None,
                               "kwargs": kw}
        return orig(self, *args, **kwargs)

    JITFunction.run = run


# ----------------------------------------------------------------------------
# Device buffers with guard canaries
# ----------------------------------------------------------------------------
def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class Buf:
    """A device buffer. `Buf(host_array)` is an input (poison zones, contents checked afterwards);
    `Buf(n=..., dtype=...)` is an output (canary zones, payload filled with 0x7F).  `.t` is the torch tensor to pass to a kernel."""

    def __init__(self, host=None, n=None, dtype=None, out=None):
        self.is_out = (host is None) if out is None else out
        if host is not None:
            host = np.ascontiguousarray(_np(host))
            self.host, self.dtype = host, torch.from_numpy(host).dtype
            n = host.size
        else:
            self.host, self.dtype = None, dtype or torch.float32
        self.n = int(n)
        self.isz = torch.empty((), dtype=self.dtype).element_size()
        nbytes = self.n * self.isz
        self.g = GUARD_OUT if self.is_out else GUARD_IN
        self.raw = torch.empty(nbytes + 2 * self.g, dtype=torch.uint8, device="cuda")
        self.raw.fill_(CANARY if self.is_out else POISON)
        self.pay = self.raw[self.g:self.g + nbytes]
        self.t = self.pay.view(self.dtype) if nbytes else torch.empty(0, dtype=self.dtype, device="cuda")
        if host is not None:
            self.t.copy_(torch.from_numpy(host.reshape(-1)).to("cuda"))
        else:
            self.pay.fill_(FILL)

    def array(self):
        return self.t.detach().cpu().numpy()

    def guard_damage(self):
        """-> (bytes changed, where, how many elements from the edge the first changed byte lies)."""
        want = CANARY if self.is_out else POISON
        nbytes = self.n * self.isz
        lo, hi = self.raw[:self.g], self.raw[self.g + nbytes:]
        bad_lo, bad_hi = (lo != want).nonzero().flatten(), (hi != want).nonzero().flatten()
        nb = int(bad_lo.numel() + bad_hi.numel())
        if not nb:
            return 0, "", 0
        if bad_hi.numel():
            return nb, "after the end", int(bad_hi[0].item()) // self.isz + 1
        return nb, "before the start", (self.g - int(bad_lo[-1].item())) // self.isz


def sentinel(dtype):
    return np.frombuffer(bytes([FILL]) * np.dtype(_np_dtype(dtype)).itemsize, dtype=_np_dtype(dtype))[0]


def _np_dtype(td):
    return torch.empty(0, dtype=td).numpy().dtype


def _damage_text(buf, label, nb, where, off, what="output"):
    elems = max(1, -(-nb // buf.isz))
    place = (f"starting {off - 1} element(s) past the last valid index" if where[0] == "a" else f"ending {off} element(s) before the first valid index")
    return (f"Out-of-bounds write! About {elems} element(s) {where} of {what} `{label}` were overwritten, {place}. "
            "On a real program this silently corrupts other data. A mask on tl.store (and tl.load) keeps a program inside the array.")


def check_guards(buf, label):
    """Every output buffer must still have its canaries. Kind "memory"."""
    nb, where, off = buf.guard_damage()
    if nb:
        record_check(label + " bounds", False, _damage_text(buf, label, nb, where, off), {"kind": "memory"})
        return False
    record_check(label + " bounds", True, "no out-of-bounds writes next to the buffer (reads are not checked)", {"kind": "memory"})
    return True


def check_input_unchanged(buf, label):
    if buf.host is None:
        return True
    ok = np.array_equal(buf.array().reshape(-1), buf.host.reshape(-1), equal_nan=True) if buf.host.dtype.kind == "f" else np.array_equal(buf.array().reshape(-1), buf.host.reshape(-1))
    nb, where, off = buf.guard_damage()
    if nb:
        record_check(label + " bounds", False, _damage_text(buf, label, nb, where, off, "the input"), {"kind": "memory"})
        return False
    record_check(label + " unchanged", ok, "the input is unchanged" if ok else f"The input `{label}` was modified. A kernel must write only to its output.")
    return ok


# ----------------------------------------------------------------------------
# Comparison and display
# ----------------------------------------------------------------------------
def _window(v, rows, cols, r0, c0, wr, wc):
    out = []
    for r in range(r0, min(rows, r0 + wr)):
        row = []
        for c in range(c0, min(cols, c0 + wc)):
            i = r * cols + c
            row.append(num(v[i]) if i < v.size else None)
        out.append(row)
    return out


def _window_origin(rows, cols, bad):
    wr, wc = (1, 64) if rows == 1 else (16, 16)
    r0 = c0 = 0
    if bad >= 0:
        br, bc = bad // cols, bad % cols
        if br >= wr:
            r0 = max(0, br - wr // 2)
        if bc >= wc:
            c0 = max(0, bc - wc // 2)
    return r0, c0, wr, wc


def _idx_str(i, rows, cols):
    return f"[{i}]" if rows == 1 else f"[{i // cols}][{i % cols}]"


def show(label, arr, rows=1, cols=-1):
    if _cur is None:
        return
    v = _np(arr).reshape(-1)
    if cols < 0:
        cols = v.size // max(rows, 1)
    r0, c0, wr, wc = _window_origin(rows, cols, -1)
    _cur.shows.append({"label": label, "shape": [rows, cols], "len": int(v.size), "data": _window(v, rows, cols, 0, 0, wr, wc)})


def expect_close(label, got, exp, rows=1, cols=-1, atol=1e-5, rtol=1e-5):
    """|got - exp| <= atol + rtol * |exp| for every element. The failure shows a window of expected and actual values."""
    g_raw, e_raw = _np(got).reshape(-1), _np(exp).reshape(-1)
    if cols < 0:
        cols = e_raw.size // max(rows, 1)
    if g_raw.size != e_raw.size:
        record_check(label, False, "internal: size mismatch")
        return False
    g, e = g_raw.astype(np.float64), e_raw.astype(np.float64)
    ok = np.where(np.isnan(e), np.isnan(g), np.where(np.isnan(g) | np.isinf(g), g == e, np.abs(g - e) <= atol + rtol * np.abs(e)))
    bad_idx = np.flatnonzero(~ok)
    nbad = int(bad_idx.size)
    first = int(bad_idx[0]) if nbad else -1
    err = np.where(np.isfinite(g[bad_idx]), np.abs(g[bad_idx] - e[bad_idx]), np.inf) if nbad else np.zeros(0)
    bads = [{"idx": _idx_str(int(i), rows, cols), "flat": int(i), "exp": num(e_raw[i]), "got": num(g_raw[i])} for i in bad_idx[:10]]
    r0, c0, wr, wc = _window_origin(rows, cols, first)
    extra = {"shape": [rows, cols], "origin": [r0, c0], "expected": _window(e_raw, rows, cols, r0, c0, wr, wc),
             "actual": _window(g_raw, rows, cols, r0, c0, wr, wc), "bad": bads, "n_bad": nbad, "n": int(e_raw.size)}
    if nbad == 0:
        msg = f"all {e_raw.size} values match"
    else:
        msg = (f"{nbad} of {e_raw.size} values are wrong (max error {fmt_num(err.max())}). First: {label}{_idx_str(first, rows, cols)} "
               f"expected {fmt_num(e_raw[first])} but got {fmt_num(g_raw[first])}")
        sent = np.frombuffer(bytes([FILL]) * g_raw.dtype.itemsize, dtype=g_raw.dtype)[0]
        if g_raw[first].tobytes() == sent.tobytes():
            msg += " (the harness's fill pattern for uninitialized memory: never written?)"
    record_check(label, nbad == 0, msg, extra)
    return nbad == 0


def expect_equal(label, got, exp, rows=1, cols=-1):
    return expect_close(label, got, exp, rows, cols, 0.0, 0.0)


def ceil_div(a, b):
    return (a + b - 1) // b


def arange(n, start=0.0, dtype=np.float32):
    return (start + np.arange(n, dtype=np.float64)).astype(dtype)


def rand_floats(n, lo, hi, seed):
    return np.random.default_rng(seed).uniform(lo, hi, n).astype(np.float32)


def rand_ints(n, lo, hi, seed):
    return np.random.default_rng(seed).integers(lo, hi + 1, n).astype(np.float32)


# ----------------------------------------------------------------------------
# Benchmarking: warm the GPU, then time many launches per measurement
# ----------------------------------------------------------------------------
def _gpu_warmup(launch, seconds=0.3):
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds or n < 5:
        launch()
        n += 1
        if n % 64 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()


def bench(name, bytes_, flops, launch, iters=15, before=None, min_ms=5.0):
    """Median ms per launch of `launch()`.  The GPU idles at a low clock, so it is first kept busy for 0.3 s. A small kernel
    is dominated by the Python cost of a launch, so each measurement times enough back-to-back launches to last about
    `min_ms` (not with `before`, which runs between launches outside the timed region)."""
    if not opts.perf or _cur is None or not _cur.passed:
        return
    _gpu_warmup(lambda: (before() if before else None, launch()))
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(3):
        launch()
    b.record()
    b.synchronize()
    per = max(a.elapsed_time(b) / 3, 1e-4)
    reps = 1 if before else int(min(max(math.ceil(min_ms / per), 1), 400))
    if per * reps * iters > 6000:      # a very slow kernel: fewer measurements, never more than about 6 s
        iters = max(5, int(6000 / (per * reps)))
    ts = []
    for _ in range(iters):
        if before:
            before()
            torch.cuda.synchronize()
        a.record()
        for _ in range(reps):
            launch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / reps)
    ts.sort()
    ms = ts[len(ts) // 2]
    ev = {"type": "perf", "name": name, "ms": num(ms), "min_ms": num(ts[0]), "max_ms": num(ts[-1]), "reps": reps, "samples": len(ts)}
    if bytes_ > 0:
        ev["gbps"] = num(bytes_ / (ms * 1e-3) / 1e9)
    if flops > 0:
        ev["gflops"] = num(flops / (ms * 1e-3) / 1e9)
    emit(ev)


# ----------------------------------------------------------------------------
# Errors: compile vs runtime, with file lines
# ----------------------------------------------------------------------------
def _user_file_lines():
    try:
        with open(_user_path, encoding="utf-8", errors="replace") as f:
            return f.read().split("\n")
    except OSError:
        return []


def _is_compile_error(e) -> bool:
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import PTXASError
    if isinstance(e, (CompilationError, PTXASError)):
        return True
    return isinstance(e, RuntimeError) and "PassManager::run failed" in str(e)


def _jit_functions():
    from triton.runtime.jit import JITFunction
    return [v for v in (vars(_user).values() if _user else []) if isinstance(v, JITFunction)]


def _short_message(c) -> str:
    """The reason of one CompilationError in the chain, without the source excerpt Triton prints."""
    msg = getattr(c, "error_message", None)
    if msg:
        return str(msg).strip()
    if getattr(c, "__cause__", None) is not None and not hasattr(c.__cause__, "node"):
        return f"{type(c.__cause__).__name__}: {c.__cause__}"
    text = str(c)
    if "^" in text:
        text = text.split("^", 1)[1].strip("\n ")
    return text.strip() or type(c).__name__


def compile_event(e) -> dict:
    """compile_error event for a Triton CompilationError (or ptxas / MLIR failure). Triton reports "line:col" relative to
    the kernel's `def` line, so the file line is def_file_line_number + line - 1."""
    lines = _user_file_lines()
    jits = _jit_functions()
    chain, c = [], e
    while c is not None and len(chain) < 8:
        chain.append(c)
        c = c.__cause__
    locs = []
    for c in chain:
        node = getattr(c, "node", None)
        src = getattr(c, "src", None)
        if node is None or src is None:
            continue
        fn = next((j for j in jits if j.src == src), None)
        if fn is None:
            continue
        line = fn.def_file_line_number + node.lineno - 1
        locs.append({"line": line, "col": node.col_offset + 1, "message": _short_message(c), "func": getattr(fn, "__name__", "?")})
    if not locs:
        text = str(e).strip()
        return {"type": "compile_error", "kind": "triton", "message": text[:1500], "diagnostics": [],
                "log": "Triton could not compile your kernel:\n" + text[:1500]}
    # The innermost location is the real error; the outer ones are the places that called it. Show the real error first.
    inner = locs[-1]
    diags = [{"line": inner["line"], "col": inner["col"], "severity": "error", "message": inner["message"]}]
    for o in locs[:-1]:
        diags.append({"line": o["line"], "col": o["col"], "severity": "error", "message": f"while compiling the call in {o['func']}"})
    parts = []
    for k, loc in enumerate(reversed(locs)):
        src_line = lines[loc["line"] - 1] if 0 < loc["line"] <= len(lines) else ""
        head = f"{USER_FILE}:{loc['line']}:{loc['col']}: error: {loc['message']}" if k == 0 else f"{USER_FILE}:{loc['line']}:{loc['col']}: note: called from here (in {loc['func']})"
        parts.append(head + ("\n    " + src_line.strip() if src_line.strip() else ""))
    log = "Triton could not compile your kernel (the error is found when the kernel is first launched):\n" + "\n".join(parts)
    return {"type": "compile_error", "kind": "triton", "message": f"{USER_FILE}:{inner['line']}: {inner['message']}", "diagnostics": diags, "log": log}


def syntax_event(e: SyntaxError) -> dict:
    line = e.lineno or 1
    text = (e.text or "").rstrip("\n")
    col = e.offset or 0
    log = f"{USER_FILE}:{line}:{col}: error: SyntaxError: {e.msg}"
    if text.strip():
        log += "\n    " + text.strip()
    return {"type": "compile_error", "kind": "syntax", "message": f"{USER_FILE}:{line}: {e.msg}",
            "diagnostics": [{"line": line, "col": col, "severity": "error", "message": "SyntaxError: " + str(e.msg)}], "log": log}


def clean_text(s: str) -> str:
    s = s.replace(_user_path, USER_FILE).replace(os.path.dirname(_user_path) + os.sep, "")
    if _test_path:
        s = s.replace(_test_path, "test.py")
    return s


def runtime_message(e: BaseException) -> str:
    """One readable message for an exception raised while a test ran: type, text, and the line of YOUR file it came from."""
    name = type(e).__name__
    text = clean_text(str(e)).strip()
    where = ""
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if os.path.abspath(fr.filename) == os.path.abspath(_user_path):
            where = f" (at {USER_FILE}:{fr.lineno}" + (f", in {fr.name}" if fr.name != "<module>" else "") + (f": `{(fr.line or '').strip()}`" if fr.line else "") + ")"
            break
    hint = ""
    if "illegal memory access" in text:
        hint = (" Hint: a program read or wrote memory far outside an allocation. Check your offsets and your mask. "
                "Triton cannot tell you which line did it.")
    elif isinstance(e, AttributeError) and "your_code" in text:
        hint = " Hint: the test calls a function that your file does not define; keep the name from the starter."
    elif isinstance(e, TypeError) and ("positional argument" in text or "constexpr" in text.lower()):
        hint = " Hint: check the arguments of the kernel call: every kernel parameter needs a value, and `tl.constexpr` ones are passed by name."
    elif "OutOfResources" in name:
        hint = " Hint: the kernel needs more shared memory or registers than the GPU has: use a smaller BLOCK_SIZE."
    if len(text) > 700:
        text = text[:700] + "..."
    return f"{name}: {text}{where}.{hint}"


def context_dead() -> bool:
    try:
        torch.cuda.synchronize()
        return False
    except BaseException:
        return True


# ----------------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------------
def _load_user(path):
    global _user, _user_path
    _user_path = path
    spec = importlib.util.spec_from_file_location("your_code", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["your_code"] = mod
    _user = mod
    spec.loader.exec_module(mod)


def _load_test(path):
    global _test_path
    _test_path = path
    spec = importlib.util.spec_from_file_location("pz_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pz_test"] = mod
    spec.loader.exec_module(mod)


def _fatal(msg):
    emit({"type": "fatal", "message": msg})


def run_all(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    opts.perf = not a.no_perf
    opts.only = a.only
    sys.stdout = _Cap(sys.stdout)

    if not torch.cuda.is_available():
        _fatal("No CUDA device available")
        return 3
    p = torch.cuda.get_device_properties(0)
    emit({"type": "device", "name": p.name, "cc": f"{p.major}.{p.minor}", "sms": p.multi_processor_count,
          "smem_per_block": getattr(p, "shared_memory_per_block", 0), "torch": torch.__version__, "triton": triton.__version__})
    _install_launch_hook()

    # 1. load your file (a SyntaxError is a compile error) and the puzzle's tests
    try:
        _load_user(os.path.abspath(a.user))
    except SyntaxError as e:
        emit(syntax_event(e))
        return 2
    except BaseException as e:
        if _is_compile_error(e):
            emit(compile_event(e))
            return 2
        # Not a compile error: your file ran, and raised an exception while it was being loaded.
        _fatal("Your file raised an exception while it was being loaded, before any test ran: " + runtime_message(e))
        return 1
    _load_test(os.path.abspath(a.test))

    tests = [t for t in _registry if not a.only or t["name"] == a.only]
    emit({"type": "plan", "tests": [{"name": t["name"], "points": t["points"], "heavy": t["heavy"], "example": t["example"]} for t in tests]})

    # 2. force the first launch: Triton compiles the kernel now, so a compile error is not mistaken for a runtime error
    global _cur
    if _warmup is not None:
        _cur = Current()
        try:
            _warmup()
            torch.cuda.synchronize()
        except BaseException as e:
            if _is_compile_error(e):
                emit(compile_event(e))
                return 2
            # any other exception is a runtime error: the tests below hit it again and report it
        _cur = None

    # 3. the tests
    for t in tests:
        gc.collect()
        c = Current()
        _cur = c
        fatal, fatal_msg = False, ""
        try:
            t["fn"]()
            torch.cuda.synchronize()
        except BaseException as e:
            if _is_compile_error(e):
                emit(compile_event(e))
                return 2
            msg = runtime_message(e)
            record_check("runtime", False, msg)
            if context_dead():
                fatal, fatal_msg = True, msg
        if not c.checks:
            record_check("result", False, "internal: test recorded no checks")
        if c.launch:
            kw = ", ".join(f"{k}={v}" for k, v in c.launch["kwargs"].items())
            if c.launch["grid"] is not None:
                info("grid (programs)", "(" + ", ".join(str(x) for x in c.launch["grid"]) + ("," if len(c.launch["grid"]) == 1 else "") + ")")
            if kw:
                info("launch arguments", kw)
        if c.launches == 0 and not any(ch["label"] == "runtime" and not ch["passed"] for ch in c.checks):
            record_check("kernel launch", False, "No Triton kernel was launched. The answer must be computed by a @triton.jit kernel that you launch, not by torch operations.")
        ev = {"type": "test", "name": t["name"], "points": t["points"], "passed": c.passed, "checks": c.checks, "shows": c.shows,
              "info": c.info, "params": c.params, "heavy": t["heavy"], "example": t["example"]}
        emit(ev)
        _cur = None
        if fatal:
            emit({"type": "fatal", "message": "The CUDA context was corrupted by this error, so the remaining tests could not run. " + fatal_msg})
            return 1
    emit({"type": "done"})
    return 0


if __name__ == "__main__":
    code = run_all()
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(code)      # skips the interpreter shutdown: a dead CUDA context can make it slow or noisy
