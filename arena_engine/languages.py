"""Language registry.  Adding a language (e.g. Triton) = adding an entry here + per-problem files.

Each entry provides:
  name, ext, editor_mode
  rules(problem, code)           -> [{desc, ok, message?}]  static source rules (a violation = Compile Error)
  gen_driver(problem, tests, has_oracle) -> source text of a generated test driver   (kernel problems)
  build(problem, code, main_name, main_src, oracle_src, extra_include_dirs, tests) -> {ok, log, diagnostics, artifact, cached}
  run(artifact, args, timeout)   -> (raw harness stdout, returncode, timed_out)
  sanitize(artifact, tool)       -> {tool, clean, summary, report}
  sanitizers                     tools this language supports
The judge consumes only harness-protocol events, whatever produced them.
"""
from __future__ import annotations

import array
import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checker"))
import runner  # noqa: E402
import triton_rules  # noqa: E402

from . import cache, gen_cuda  # noqa: E402

ARENA_BUILD = runner.BUILD / "arena"
ARENA_TRITON_BUILD = cache.ARENA_TRITON_BUILD
KEEP_BUILDS = 24
FORBIDDEN = [r"thrust/", r"cub/", r"cublas", r"cudnn", r"cutlass/", r"cufft", r"curand", r"cusparse", r"cusolver",
             r"cutensor", r"nvToolsExt", r"cuda/std/", r"cuda/(?:atomic|barrier|latch|semaphore|pipeline)\b"]
_FORBID_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]\s*((?:' + "|".join(FORBIDDEN) + r')[^>"]*)[>"]', re.M)

TRITON_HARNESS = runner.CHECKER / "harness_arena_triton.py"


def _strip_comments_keep_strings(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def cuda_rules(problem, code: str) -> list[dict]:
    """Forbidden libraries: a violation is a Compile Error and nvcc is never invoked."""
    res = []
    clean = _strip_comments_keep_strings(code)
    bad = [m.group(1) for m in _FORBID_RE.finditer(clean)]
    for inc in bad:
        res.append({"desc": f"no external libraries (found #include <{inc}>)", "ok": False,
                    "message": f"Forbidden include <{inc}>: thrust, cub, cuBLAS, cuDNN, CUTLASS, cuFFT, cuRAND and "
                               f"libcu++ are not allowed. Write the kernels yourself."})
    if not bad:
        res.append({"desc": "no external libraries (thrust, cub, cuBLAS, ...)", "ok": True})
    return res


# ----------------------------------------------------------------------------
# Triton arena rules
# ----------------------------------------------------------------------------
TRITON_TENSOR_METHODS = ["size", "stride", "numel", "dim", "element_size", "is_contiguous", "data_ptr",
                         "new_empty", "new_zeros"]
TRITON_CUDA_CALLS = ["synchronize", "current_device", "device_count", "is_available",
                     "get_device_properties", "current_stream"]
TRITON_ALLOW_CALLS = [
    "torch.empty", "torch.zeros", "torch.ones", "torch.full",
    "torch.empty_like", "torch.zeros_like", "torch.ones_like", "torch.full_like",
    "torch.arange", "torch.tensor",
    "torch.device", "torch.finfo", "torch.iinfo", "torch.numel",
    ".new_empty()", ".new_zeros()",
    "torch.float16", "torch.float32", "torch.float64",
    "torch.int8", "torch.uint8", "torch.int32", "torch.uint32", "torch.int64",
    "torch.cuda.synchronize", "torch.cuda.current_device", "torch.cuda.device_count",
    "torch.cuda.is_available", "torch.cuda.get_device_properties", "torch.cuda.current_stream",
    "torch.backends.*",
]


def triton_arena_rules(problem, code: str) -> list[dict]:
    """The default arena rule set (DECISIONS 3): jit kernel, no host math, escapes,
    restricted imports.  masked_memory is off unless meta.languages.triton says so."""
    tensors = [p["name"] for p in problem.array_params]
    rules = [
        {"kind": "jit_kernel", "desc": "The answer is computed by a @triton.jit kernel"},
        {"kind": "forbid_calls", "scope": "host",
         "calls": ["torch.*", "numpy.*", "@tensor_methods", "@escapes"],
         "except": TRITON_ALLOW_CALLS,
         "desc": "No torch or numpy operation computes the answer on the host"},
        {"kind": "host_methods", "allow": TRITON_TENSOR_METHODS,
         "desc": "Python host code only calls pure shape queries or scratch allocations on a tensor"},
        {"kind": "host_no_dunder", "desc": "No dunder attribute access in Python host code"},
        {"kind": "torch_cuda_calls", "allow": TRITON_CUDA_CALLS,
         "desc": "Only torch.cuda query/synchronize calls are allowed"},
        {"kind": "host_tensor_taint", "tensors": tensors,
         "desc": "Python may not compute with, compare, index or view a problem tensor (aliases count)"},
        {"kind": "host_tensor_math", "tensors": tensors,
         "desc": "The kernel, not Python, writes the output"},
        {"kind": "forbid_imports", "allow": ["triton", "torch", "math"],
         "desc": "Only triton, torch and math are imported"},
    ]
    cfg = problem.language_status("triton")
    if cfg.get("masked_memory"):
        rules.append({"kind": "masked_memory", "desc": "every tl.load and tl.store is masked"})
    return triton_rules.check_rules({"rules": rules}, code)


def triton_precheck(code: str) -> dict:
    try:
        ast.parse(code, filename="your_code.py")
    except SyntaxError as e:
        line = e.lineno or 1
        col = e.offset or 0
        log = f"your_code.py:{line}:{col}: error: SyntaxError: {e.msg}"
        if (e.text or "").strip():
            log += "\n    " + e.text.strip()
        return {"ok": False, "log": log,
                "diagnostics": [{"line": line, "col": col, "severity": "error", "message": f"SyntaxError: {e.msg}"}]}
    return {"ok": True, "log": "", "diagnostics": []}


def _clean(text: str, build_dir: Path) -> str:
    text = text.replace(str(build_dir / "user_kernel.cu"), "your_code.cu")
    text = text.replace(str(build_dir / "driver.cu"), "driver.cu")
    text = text.replace(str(runner.CHECKER / "harness.cuh"), "harness.cuh")
    return re.sub(r"\buser_kernel\.cu\b", "your_code.cu", text)


def build_cuda(problem, code: str, main_name: str, main_src: str, oracle_src: str | None = None,
               extra_include_dirs: list[Path] | None = None, tests=None, build_root: Path | None = None) -> dict:
    harness_src = (runner.CHECKER / "harness.cuh").read_text()
    flags = ["-std=c++17", "-O2", f"-arch={runner.ARCH}", "-lineinfo"] + problem.meta.get("nvcc_flags", [])
    COMMON = ROOT / "arena" / "common"
    inc_dirs = [runner.CHECKER, problem.dir, COMMON] + list(extra_include_dirs or [])
    design_src = (COMMON / "design.cuh").read_text() if (COMMON / "design.cuh").exists() else ""
    key = runner._hash(main_src, code, harness_src, problem.reference_h(), oracle_src or "", " ".join(flags),
                       runner.ARCH, design_src, "v2")
    root = build_root or ARENA_BUILD
    build_dir = root / problem.slug / "cuda" / key
    binary = build_dir / "prog"
    build_dir.parent.mkdir(parents=True, exist_ok=True)
    # Cross-process: two pz.py processes can build the same export key.
    with cache.file_lock(build_dir.parent / f".{key}.build.lock"):
        if binary.exists():
            build_dir.touch()
            return {"ok": True, "log": "", "diagnostics": [], "cached": True,
                    "artifact": {"binary": binary, "build_dir": build_dir, "key": key}}
        build_dir.mkdir(parents=True, exist_ok=True)
        (build_dir / "user_kernel.cu").write_text(code)
        (build_dir / main_name).write_text(main_src)
        if oracle_src is not None:
            (build_dir / "oracle.cu").write_text(oracle_src)
        cmd = [runner.NVCC, *flags, *[f"-I{d}" for d in inc_dirs], f"-I{build_dir}", str(build_dir / main_name), "-o", str(binary)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=runner.COMPILE_TIMEOUT)
            log = _clean((p.stdout + p.stderr).strip(), build_dir)
            ok = p.returncode == 0 and binary.exists()
        except Exception as e:  # timeout
            log, ok = f"nvcc failed or timed out: {e}", False
        diags = runner.parse_diagnostics(log)
        if not ok and "driver.cu" in log and re.search(r'identifier "solve" is undefined|no instance of overloaded function "solve"|too (many|few) arguments', log):
            log += ("\n\nHint: define `void solve(...)` with exactly the signature shown in the starter code "
                    "(C++ linkage, same parameter types and order).")
        if not ok:
            shutil.rmtree(build_dir, ignore_errors=True)
        else:
            _prune(build_dir.parent)
        return {"ok": ok, "log": log, "diagnostics": diags, "cached": False,
                "artifact": {"binary": binary, "build_dir": build_dir, "key": key} if ok else None}


def _prune(parent: Path):
    now = time.time()
    dirs = []
    try:
        for d in parent.iterdir():
            try:
                if d.is_dir():
                    dirs.append((d, d.stat().st_mtime))
            except OSError:
                continue
    except OSError:
        return
    dirs.sort(key=lambda x: x[1], reverse=True)
    for d, mtime in dirs[KEEP_BUILDS:]:
        if now - mtime < 600:
            continue
        try:
            shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
        try:
            (parent / f".{d.name}.build.lock").unlink(missing_ok=True)
        except OSError:
            pass


def run_cuda(artifact: dict, args: list[str], timeout: float):
    return runner._run([str(artifact["binary"]), *args], timeout)


def sanitize_cuda(problem, artifact: dict, tool: str) -> dict:
    return runner.run_sanitizer(artifact["binary"], tool, artifact["build_dir"], {"dir": problem.dir})


# ----------------------------------------------------------------------------
# Triton: build the exporter, export tests, run the Python driver
# ----------------------------------------------------------------------------
def _triton_env() -> dict:
    import system
    env = system.triton_child_env(system.Env())
    env["TRITON_CACHE_DIR"] = str(ARENA_TRITON_BUILD / "tcache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PZ_NONCE", None)
    return env


def build_triton(problem, code: str, main_name: str, main_src: str, oracle_src: str | None = None,
                 extra_include_dirs: list[Path] | None = None, tests=None) -> dict:
    """Compile the export binary (not the user's Python), ensure the cache, write your_code.py."""
    has_oracle = oracle_src is not None
    key = cache.export_key(problem, tests, has_oracle)
    b = build_cuda(problem, "// no user code: export driver", main_name, main_src, oracle_src,
                   extra_include_dirs, tests=tests, build_root=ARENA_TRITON_BUILD)
    if not b["ok"]:
        return {**b, "log": "internal: test-data exporter failed to compile:\n" + b.get("log", "")}
    export_bin = b["artifact"]["binary"]
    build_dir = b["artifact"]["build_dir"]
    try:
        manifest, cached = cache.ensure_manifest(problem, export_bin, key, tests, has_oracle)
    except cache.ExportError as e:
        return {"ok": False, "log": "internal: " + str(e), "diagnostics": [], "artifact": None, "cached": False}
    users = build_dir / "users"
    users.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=users))
    user = run_dir / "your_code.py"
    user.write_text(code)
    import system
    return {"ok": True, "log": "", "diagnostics": [], "cached": cached,
            "artifact": {"export_bin": export_bin, "cache_dir": cache.cache_dir(problem, key),
                         "manifest": manifest, "user": user, "user_dir": run_dir,
                         "harness": TRITON_HARNESS,
                         "python": system.triton_python(system.Env()), "env": _triton_env(),
                         "build_dir": build_dir, "key": key,
                         "lock_file": cache.lock_path(problem, key),
                         "lease_file": cache.lease_path(problem, key)}}


def run_triton(artifact: dict, args: list[str], timeout: float):
    import secrets
    nonce = secrets.token_hex(8)
    env = {**artifact["env"], "PZ_NONCE": nonce}
    cmd = [artifact["python"], str(artifact["harness"]),
           "--cache", str(artifact["cache_dir"]), "--user", str(artifact["user"]),
           "--export-bin", str(artifact["export_bin"]),
           "--lock-file", str(artifact["lock_file"]), *args]
    raw = ""
    rc = -1
    timed_out = False
    lease = cache.file_lock(Path(artifact["lease_file"]))
    lease.__enter__()
    try:
        try:
            raw, rc, timed_out = runner._run(cmd, timeout, env)
            raw = runner._scrub_events(raw, nonce)
            parsed = runner.parse_harness_output(raw)
            if parsed.get("cache_error"):
                tcache = Path(artifact["env"].get("TRITON_CACHE_DIR", ""))
                if tcache.is_dir() and runner.BUILD in tcache.resolve().parents:
                    shutil.rmtree(tcache, ignore_errors=True)
                    raw, rc, timed_out = runner._run(cmd, timeout, {**env, "PZ_NONCE": nonce})
                    raw = runner._scrub_events(raw, nonce)
        finally:
            try:
                cache.cleanup_runtime(Path(artifact["cache_dir"]), artifact["manifest"],
                                      Path(artifact["lock_file"]))
                for t in artifact["manifest"].get("tests", []):
                    cache.cleanup_got(Path(artifact["cache_dir"]), int(t["index"]))
            except Exception:
                pass
            shutil.rmtree(artifact.get("user_dir", ""), ignore_errors=True)
    finally:
        lease.__exit__(None, None, None)
    return raw, rc, timed_out


# ----------------------------------------------------------------------------
# Triton reference self-test through the C++ check mode
# ----------------------------------------------------------------------------
_PACK = {"float32": "f", "float64": "d", "int32": "i", "uint32": "I",
         "int8": "b", "uint8": "B", "int64": "q", "float16": "e"}


def _write_raw(path: Path, dtype: str, values) -> None:
    if dtype == "float16":                       # array.array has no portable half typecode
        import struct
        path.write_bytes(b"".join(struct.pack("<e", float(v)) for v in values))
        return
    a = array.array(_PACK[dtype], [float(v) if dtype.startswith("float") else int(v) for v in values])
    if sys.byteorder != "little":
        a.byteswap()
    path.write_bytes(a.tobytes())


def selftest_triton(problem, artifact: dict) -> dict:
    """Write each example's meta `expect` as *_got.bin and run the C++ --check.

    This proves the meta examples agree with reference.h through the same
    check_<out>/expect_close code the user's run uses (no Python port).
    """
    import subprocess
    manifest = cache.load_manifest(artifact["cache_dir"])
    checks, logs = [], []
    ok_all = True
    for i, t in enumerate(problem.tests):
        if not t.get("example") or not t.get("expect"):
            continue
        hpath = Path(artifact["cache_dir"]) / "tests" / f"{i:03d}" / "test.json"
        if not hpath.exists():
            ok_all = False
            logs.append(f"missing exported example {i}")
            continue
        h = json.loads(hpath.read_text())
        td = hpath.parent
        written = []
        try:
            for name, vals in t["expect"].items():
                dtype = None
                for p in manifest["params"]:
                    if p["name"] == name:
                        dtype = p["dtype"]
                        break
                if dtype is None:
                    continue
                f = td / f"{name}_got.bin"
                f.unlink(missing_ok=True)
                _write_raw(f, dtype, vals)
                written.append(f)
            p = subprocess.run([str(artifact["export_bin"]), "--check", str(td)],
                               capture_output=True, text=True, timeout=180)
            lines = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("@@CHECK ")]
            if not lines:
                ok_all = False
                logs.append(f"{t['name']}: no check result: {(p.stdout or p.stderr)[-500:]}")
                continue
            res = json.loads(lines[-1][8:])
            if "error" in res:
                ok_all = False
                logs.append(f"{t['name']}: {res['error']}")
                continue
            cs = res.get("checks", [])
            checks.extend(cs)
            bad = [c for c in cs if not c.get("passed")]
            if bad:
                ok_all = False
                logs.append(f"{t['name']}: " + "; ".join(c.get("label", "?") + ": " + c.get("message", "") for c in bad))
        finally:
            for f in written:
                f.unlink(missing_ok=True)
    return {"ok": ok_all, "checks": checks, "log": "\n".join(logs)}


_versions: str | None = None


def _triton_versions() -> str:
    global _versions
    if _versions is None:
        try:
            import system
            py = system.triton_python(system.Env())
            p = subprocess.run([py, "-c", "import torch,triton;print(torch.__version__, triton.__version__)"],
                               capture_output=True, text=True, timeout=90, env=_triton_env())
            _versions = ((p.stdout or p.stderr).strip().splitlines() or ["unknown"])[-1]
        except Exception:
            _versions = "unknown"
    return _versions


def triton_perf_stamp() -> str:
    return runner._hash(
        (runner.CHECKER / "harness_arena_triton.py").read_text() if TRITON_HARNESS.exists() else "",
        (runner.CHECKER / "harness_triton.py").read_text(),
        (runner.CHECKER / "triton_rules.py").read_text(),
        (ROOT / "arena_engine" / "gen_cuda.py").read_text(),
        (ROOT / "arena_engine" / "spec.py").read_text(),
        (ROOT / "arena_engine" / "cache.py").read_text(),
        (ROOT / "arena_engine" / "judge.py").read_text(),
        (ROOT / "arena_engine" / "languages.py").read_text(),
        (runner.CHECKER / "runner.py").read_text(),
        cache.EXPORT_FORMAT,
        _triton_versions(),
    )


def gen_export(problem, tests, has_oracle):
    return gen_cuda.generate(problem, tests, has_oracle, export=True)


LANGUAGES = {
    "cuda": {"name": "CUDA C++", "ext": "cu", "editor_mode": "text/x-c++src",
             "rules": cuda_rules, "gen_driver": gen_cuda.generate, "build": build_cuda, "run": run_cuda,
             "sanitize": sanitize_cuda, "sanitizers": ["memcheck", "racecheck"],
             "uses_shared_memory": lambda code: re.search(r"__shared__", _strip_comments_keep_strings(code)) is not None},
    "triton": {"name": "Triton (Python)", "ext": "py", "editor_mode": "python",
               "rules": triton_arena_rules, "gen_driver": gen_export, "build": build_triton,
               "run": run_triton, "sanitize": None, "sanitizers": [],
               "uses_shared_memory": lambda code: False, "precheck": triton_precheck,
               "selftest": selftest_triton, "perf_stamp": triton_perf_stamp},
}
