"""System detector: which languages can this machine actually run?

Every answer comes from running a real command with a short timeout, never from the OS name alone:

  cuda    nvcc --version, nvidia-smi (a GPU is listed); compute-sanitizer is reported separately
  triton  the Triton environment's Python really does `import torch; torch.cuda.is_available()`,
          and gcc and Python.h exist (Triton compiles a small C helper at run time)
  metal   macOS on arm64, `xcrun` finds the Metal compiler, and a Metal device is listed

Each probe returns {language, name, can_run, reason, fix, device, details, elapsed_ms, state: "ready"}.
Probes take an `Env` so tests can inject command results; the real Env runs subprocesses.

At server start `start_background()` probes every language in its own thread, so a slow `import torch`
never delays the first page. `snapshot()` returns the cached answer at once (a language still being probed
shows state "checking"). `refresh()` re-probes in the background. `detect()` is the blocking version
(`pz.py doctor`). Standard library only; nothing here is Linux-specific.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import tracks

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_TRITON = "arena_engine/requirements-triton.txt"
LANGUAGE_IDS = list(tracks.LANGUAGES)

CMD_TIMEOUT = 10        # nvcc / nvidia-smi / xcrun: these answer in well under a second
TORCH_TIMEOUT = 90      # a cold `import torch` from a slow disk; the probe runs off the request path


# ----------------------------------------------------------------------------
# Environment the probes look at (real by default, injectable in tests)
# ----------------------------------------------------------------------------
@dataclass
class CmdResult:
    rc: int | None          # None: the command could not be started (not found, permission)
    out: str = ""
    timed_out: bool = False


def _real_run(cmd: list[str], timeout: float, env: dict | None = None) -> CmdResult:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)
        return CmdResult(p.returncode, (p.stdout or "") + (p.stderr or ""))
    except subprocess.TimeoutExpired as e:
        return CmdResult(None, "", True)
    except OSError as e:
        return CmdResult(None, str(e))


@dataclass
class Env:
    run: Callable[..., CmdResult] = _real_run
    which: Callable[[str], str | None] = shutil.which
    exists: Callable[[str], bool] = lambda p: os.path.exists(p)
    environ: dict = field(default_factory=lambda: dict(os.environ))
    system: str = field(default_factory=platform.system)        # "Linux", "Darwin", "Windows"
    machine: str = field(default_factory=platform.machine)      # "x86_64", "arm64", "aarch64"


def toolchains_dir(env: Env) -> Path:
    """Default home of the Triton environment and Python headers: <repo>/../../toolchains."""
    if env.environ.get("PZ_TOOLCHAINS"):
        return Path(env.environ["PZ_TOOLCHAINS"])
    return ROOT.parent.parent / "toolchains"


def triton_python(env: Env) -> str:
    return env.environ.get("PZ_TRITON_PYTHON") or str(toolchains_dir(env) / "triton-venv" / "bin" / "python")


def triton_cpath(env: Env) -> str:
    """CPATH that makes Python.h findable when python3-dev is not installed (the T0 setup). PZ_TRITON_CPATH overrides."""
    if env.environ.get("PZ_TRITON_CPATH"):
        return env.environ["PZ_TRITON_CPATH"]
    inc = toolchains_dir(env) / "pyheaders" / "usr" / "include"
    paths = [str(inc)]
    try:
        paths += [str(p) for p in sorted(inc.glob("python3*")) if p.is_dir()]
    except OSError:
        pass
    return os.pathsep.join(paths)


def triton_child_env(env: Env) -> dict:
    """Environment of every process that runs Triton (the probe now, the judge's child later)."""
    e = dict(env.environ)
    cp = triton_cpath(env)
    if e.get("CPATH"):
        cp = cp + os.pathsep + e["CPATH"]
    e["CPATH"] = cp
    e.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    e.setdefault("TRITON_CACHE_DIR", env.environ.get("PZ_TRITON_CACHE") or str(ROOT / "build" / "triton-cache"))
    return e


def _result(lang: str, can_run: bool, reason: str, fix: str | None = None, device: str | None = None,
            details: dict | None = None) -> dict:
    return {"language": lang, "name": tracks.LANGUAGES[lang]["name"], "can_run": can_run, "reason": reason,
            "fix": None if can_run else fix, "device": device, "details": details or {}, "state": "ready"}


def _first_line(text: str, default: str = "") -> str:
    for line in text.strip().splitlines()[::-1]:
        if line.strip():
            return line.strip()[:300]
    return default


# ----------------------------------------------------------------------------
# CUDA
# ----------------------------------------------------------------------------
def find_nvcc(env: Env) -> str | None:
    p = env.which("nvcc")
    if p:
        return p
    cand = os.path.join(env.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")   # same fallback as runner.NVCC
    return cand if env.exists(cand) else None


def find_sanitizer(env: Env) -> str | None:
    p = env.which("compute-sanitizer")
    if p:
        return p
    cand = os.path.join(env.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "compute-sanitizer")
    return cand if env.exists(cand) else None


def probe_cuda(env: Env | None = None) -> dict:
    env = env or Env()
    fix_toolkit = "Install the NVIDIA CUDA Toolkit and put nvcc on PATH (or set CUDA_HOME). Needs an NVIDIA GPU with a driver."
    details: dict = {}
    nvcc = find_nvcc(env)
    san = find_sanitizer(env)
    sanitizer = {"available": False, "path": san}
    if san:
        r = env.run([san, "--version"], CMD_TIMEOUT)
        sanitizer["available"] = r.rc == 0
        sanitizer["version"] = _first_line(r.out) if r.rc == 0 else None
    details["compute_sanitizer"] = sanitizer
    if not nvcc:
        return _result("cuda", False, "nvcc was not found on PATH or in CUDA_HOME/bin.", fix_toolkit, details=details)
    r = env.run([nvcc, "--version"], CMD_TIMEOUT)
    if r.rc != 0:
        why = "nvcc timed out" if r.timed_out else f"nvcc failed to run ({_first_line(r.out, 'no output')})"
        return _result("cuda", False, why + ".", fix_toolkit, details=details)
    ver = ""
    for line in r.out.splitlines():
        if "release" in line:
            ver = line.split("release", 1)[1].split(",")[0].strip()
    details["nvcc"] = {"path": nvcc, "version": ver}
    smi = env.which("nvidia-smi")
    if not smi:
        return _result("cuda", False, "nvidia-smi was not found, so no NVIDIA driver is installed.",
                       "Install the NVIDIA driver. CUDA runs only on a machine with an NVIDIA GPU.", details=details)
    r = env.run([smi, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"], CMD_TIMEOUT)
    gpus = []
    if r.rc == 0:
        for line in r.out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                gpus.append({"name": parts[0], "cc": parts[1], "memory": parts[2], "driver": parts[3]})
    details["gpus"] = gpus
    if not gpus:
        why = "nvidia-smi timed out" if r.timed_out else f"nvidia-smi lists no GPU ({_first_line(r.out, 'no output')})"
        return _result("cuda", False, why + ".", "Check that the NVIDIA driver is loaded and an NVIDIA GPU is present.", details=details)
    g = gpus[0]
    note = "" if sanitizer["available"] else " (compute-sanitizer not found: runs will skip memory checks)"
    return _result("cuda", True, f"nvcc {ver or '?'} and {g['name']} (driver {g['driver']}) found{note}.",
                   device=g["name"], details=details)


# ----------------------------------------------------------------------------
# Triton
# ----------------------------------------------------------------------------
TORCH_SCRIPT = (
    "import json, sysconfig\n"
    "out = {'include': sysconfig.get_paths().get('include'), 'pyver': '%d.%d' % __import__('sys').version_info[:2]}\n"
    "import torch\n"
    "out['torch'] = torch.__version__\n"
    "out['cuda'] = bool(torch.cuda.is_available())\n"
    "out['device'] = torch.cuda.get_device_name(0) if out['cuda'] else None\n"
    "try:\n"
    "    import triton\n"
    "    out['triton'] = triton.__version__\n"
    "except Exception as e:\n"
    "    out['triton'] = None\n"
    "    out['triton_error'] = '%s: %s' % (type(e).__name__, e)\n"
    "print('PZJSON ' + json.dumps(out))\n"
)


def probe_triton(env: Env | None = None) -> dict:
    env = env or Env()
    py = triton_python(env)
    details: dict = {"python": py, "cpath": triton_cpath(env)}
    default_py = str(toolchains_dir(env) / "triton-venv" / "bin" / "python")
    fix_env = (f"Create the Triton environment and install the pinned packages from {REQUIREMENTS_TRITON}, then set "
               f"PZ_TRITON_PYTHON to its python (default {default_py}).")
    if not env.exists(py):
        return _result("triton", False, f"the Triton Python environment was not found: {py} does not exist.", fix_env, details=details)
    r = env.run([py, "-c", TORCH_SCRIPT], TORCH_TIMEOUT, triton_child_env(env))
    info = None
    for line in r.out.splitlines():
        if line.startswith("PZJSON "):
            try:
                info = json.loads(line[7:])
            except ValueError:
                pass
    if r.timed_out:
        return _result("triton", False, f"`import torch` did not finish within {TORCH_TIMEOUT} s.",
                       "Check that the environment is intact: " + fix_env, details=details)
    if info is None or "torch" not in info:
        return _result("triton", False, f"`import torch` failed in {py}: {_first_line(r.out, 'no output')}",
                       "Reinstall the pinned packages from " + REQUIREMENTS_TRITON + ".", details=details)
    details.update({k: info.get(k) for k in ("torch", "triton", "pyver", "device")})
    if not info.get("triton"):
        return _result("triton", False, f"torch {info['torch']} loads, but `import triton` failed: {info.get('triton_error', 'unknown error')}",
                       "Reinstall the pinned packages from " + REQUIREMENTS_TRITON + ".", details=details)
    if not info.get("cuda"):
        return _result("triton", False, f"torch {info['torch']} loads, but torch.cuda.is_available() is False, so there is no usable NVIDIA GPU for it.",
                       "Triton here needs an NVIDIA GPU with a working driver and a CUDA build of torch (see " + REQUIREMENTS_TRITON + ").", details=details)
    gcc = env.which("gcc") or env.which("cc")
    details["gcc"] = gcc
    if not gcc:
        return _result("triton", False, "gcc was not found. Triton compiles a small C helper the first time it runs.",
                       "Install a C compiler (for example `apt install gcc`).", details=details)
    cp = [p for p in (triton_child_env(env)["CPATH"]).split(os.pathsep) if p]
    include = info.get("include")
    search = ([include] if include else []) + cp
    header = next((d for d in search if env.exists(os.path.join(d, "Python.h"))), None)
    details["python_h"] = header
    if not header:
        return _result("triton", False, "Python.h was not found, and Triton needs it to build its C helper.",
                       "Install the Python development headers (`apt install python3-dev`), or unpack them and set "
                       "PZ_TRITON_CPATH to the include directories.", details=details)
    return _result("triton", True, f"torch {info['torch']}, triton {info['triton']}, gcc and Python.h found; CUDA device {info.get('device')}.",
                   device=info.get("device"), details=details)


# ----------------------------------------------------------------------------
# Metal
# ----------------------------------------------------------------------------

METAL_PROFILER_TIMEOUT = 45


def _metal_profiler_names(raw: str) -> list[str]:
    """GPU names from `system_profiler -json SPDisplaysDataType` (localization-independent)."""
    import json
    start = raw.find("{")
    if start < 0:
        return []
    try:
        data = json.loads(raw[start:])
    except ValueError:
        return []
    out = []
    for item in data.get("SPDisplaysDataType") or []:
        if not isinstance(item, dict):
            continue
        name = item.get("sppci_model") or item.get("_name")
        if isinstance(name, str) and name.strip():
            out.append(name.strip())
    return out


def probe_metal(env: Env | None = None) -> dict:
    """Metal is usable when this is macOS on Apple Silicon and xcrun finds clang++.
    The GPU name is read from system_profiler's JSON (labels are localized), and
    a profiler timeout/error never blocks the track: doctor --metal-selftest is the
    real end-to-end proof."""
    env = env or Env()
    here = f"{env.system} {env.machine}"
    details: dict = {"platform": here, "arch": env.machine}
    if env.system != "Darwin":
        return _result("metal", False, f"Metal runs only on macOS with Apple Silicon; this machine is {here}.",
                       "Run this app on an Apple Silicon Mac to use the Metal track.", details=details)
    apple = env.machine in ("arm64", "aarch64")
    if not apple:
        # platform.machine() is the PROCESS arch: a Rosetta or Intel Python is x86_64 on an M-series Mac.
        r = env.run([env.which("sysctl") or "sysctl", "-n", "hw.optional.arm64"], CMD_TIMEOUT)
        details["hw.optional.arm64"] = _first_line(r.out) if r.rc == 0 else None
        apple = r.rc == 0 and r.out.strip() == "1"
    details["apple_silicon"] = apple
    if not apple:
        return _result("metal", False,
                       f"Metal runs only on macOS with Apple Silicon; this machine is {here} and "
                       "`sysctl -n hw.optional.arm64` does not report 1.",
                       "Run this app on an Apple Silicon Mac (not an Intel Mac; an x86_64 Python on Apple Silicon "
                       "is accepted when hw.optional.arm64 is 1).", details=details)
    xcrun = env.which("xcrun")
    if not xcrun:
        return _result("metal", False, "xcrun was not found, so the Xcode command line tools are not installed.",
                       "Run `xcode-select --install`. The command line tools installer accepts its own license; "
                       "`sudo xcodebuild -license accept` is only for a full Xcode installation.", details=details)
    details["xcrun"] = xcrun
    r = env.run([xcrun, "--sdk", "macosx", "--find", "clang++"], CMD_TIMEOUT)
    clangxx = (r.out.strip().splitlines()[0].strip() if r.rc == 0 and r.out.strip() else None)
    if not clangxx:
        return _result("metal", False, f"xcrun cannot find clang++ ({_first_line(r.out, 'no output')}).",
                       "Run `xcode-select --install` (the command line tools include clang++). If full Xcode was "
                       "moved or deleted, run `sudo xcode-select --reset`. Full Xcode is not required: the learner's "
                       ".metal is compiled by Metal at run time.", details=details)
    details["clangxx"] = clangxx
    r = env.run([clangxx, "--version"], CMD_TIMEOUT)
    details["clang_version"] = _first_line(r.out) if r.rc == 0 else None
    if r.rc != 0:
        return _result("metal", False, f"clang++ could not run ({_first_line(r.out, 'no output')}).",
                       "Run `xcode-select --install`; if full Xcode was moved or deleted, run "
                       "`sudo xcode-select --reset`.", details=details)
    r = env.run([xcrun, "--sdk", "macosx", "--find", "metal"], CMD_TIMEOUT)
    details["offline_metal_compiler"] = (r.out.strip().splitlines()[0].strip()
                                       if r.rc == 0 and r.out.strip() else None)
    r = env.run([env.which("sw_vers") or "sw_vers", "-productVersion"], CMD_TIMEOUT)
    details["macos"] = _first_line(r.out) if r.rc == 0 else None
    r = env.run([env.which("sysctl") or "sysctl", "-n", "machdep.cpu.brand_string"], CMD_TIMEOUT)
    details["chip"] = _first_line(r.out) if r.rc == 0 else None

    profiler = env.which("system_profiler")
    names: list[str] = []
    if not profiler:
        details["system_profiler"] = "not found; using the fallback GPU name"
    else:
        r = env.run([profiler, "-json", "SPDisplaysDataType"], METAL_PROFILER_TIMEOUT)
        if r.timed_out:
            details["system_profiler"] = f"timed out after {METAL_PROFILER_TIMEOUT} s; using the fallback GPU name"
        elif r.rc != 0:
            details["system_profiler"] = f"failed ({_first_line(r.out, 'no output')}); using the fallback GPU name"
        else:
            names = _metal_profiler_names(r.out)
            details["system_profiler"] = "ok" if names else "no GPU name in the JSON; using the fallback"
    device = names[0] if names else "Apple GPU"
    details["devices"] = names
    details["device"] = device
    note = "" if details.get("offline_metal_compiler") else " (offline `metal` compiler not found; runtime compilation is used)"
    extra = ""
    if isinstance(details.get("system_profiler"), str) and "timed out" in details["system_profiler"]:
        extra = "; system_profiler timed out, so the GPU name is a fallback"
    elif not names:
        extra = "; GPU name is a fallback"
    arch_note = "" if env.machine in ("arm64", "aarch64") else f" ({env.machine} Python on Apple Silicon)"
    return _result("metal", True,
                   f"Metal runtime compilation (clang++) is available; device {device}{arch_note}{extra}{note}.",
                   device=device, details=details)

METAL_SELFTEST_SRC = r'''#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
int main() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) { printf("STEP device FAIL no Metal device\n"); return 2; }
        printf("STEP device OK %s\n", [[d name] UTF8String]);
        NSError* e = nil;
        NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                         "kernel void bump(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) "
                         "{ x[i] = x[i] + 1.0f; }";
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
        if (!lib) { printf("STEP compile FAIL %s\n", e ? [[e localizedDescription] UTF8String] : "unknown"); return 3; }
        printf("STEP compile OK\n");
        id<MTLFunction> fn = [lib newFunctionWithName:@"bump"];
        id<MTLComputePipelineState> pso = [d newComputePipelineStateWithFunction:fn error:&e];
        if (!pso) { printf("STEP pipeline FAIL %s\n", e ? [[e localizedDescription] UTF8String] : "unknown"); return 4; }
        printf("STEP pipeline OK\n");
        id<MTLBuffer> buf = [d newBufferWithLength:4 * sizeof(float) options:MTLResourceStorageModeShared];
        float* p = (float*)[buf contents];
        p[0] = 1; p[1] = 2; p[2] = 3; p[3] = 4;
        id<MTLCommandQueue> q = [d newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { printf("STEP run FAIL command buffer status %ld\n", (long)cb.status); return 5; }
        if (p[0] == 2 && p[1] == 3 && p[2] == 4 && p[3] == 5) printf("STEP run OK\n");
        else { printf("STEP run FAIL got %g %g %g %g\n", p[0], p[1], p[2], p[3]); return 6; }
        printf("SELFTEST OK\n");
        return 0;
    }
}
'''


def metal_selftest(env: Env | None = None) -> dict:
    # Compile and run one tiny Metal kernel, one visible step per action for doctor --metal-selftest.
    import tempfile
    env = env or Env()
    probe = probe_metal(env)
    if not probe["can_run"]:
        return {"ok": False,
                "steps": [{"name": "Metal", "ok": False,
                           "detail": probe["reason"] + ((" Fix: " + probe["fix"]) if probe.get("fix") else "")}],
                "log": probe["reason"]}
    steps = [{"name": "probe", "ok": True, "detail": probe["reason"]}]
    tmp = Path(tempfile.mkdtemp(prefix="pz_metal_selftest_"))
    src = tmp / "selftest.mm"
    binary = tmp / "selftest"
    src.write_text(METAL_SELFTEST_SRC)
    try:
        import runner as _runner
        cmd = _runner.metal_build_command(src, binary, [], env.which("xcrun"))
        r = env.run(cmd, 120)
        if r.rc != 0:
            steps.append({"name": "clang++", "ok": False, "detail": _first_line(r.out, "no output")})
            return {"ok": False, "steps": steps, "log": r.out}
        steps.append({"name": "clang++", "ok": True, "detail": "test host compiled"})
        r = env.run([str(binary)], 60)
        for line in r.out.splitlines():
            if line.startswith("STEP "):
                parts = line[5:].split(" ", 2)
                steps.append({"name": parts[0], "ok": len(parts) > 1 and parts[1] == "OK",
                              "detail": parts[2] if len(parts) > 2 else ""})
        ok = r.rc == 0 and "SELFTEST OK" in r.out
        if not ok and not any(x["name"] == "run" for x in steps):
            steps.append({"name": "run", "ok": False, "detail": _first_line(r.out, "no output")})
        return {"ok": ok, "steps": steps, "log": r.out}
    finally:
        import shutil as _shutil
        _shutil.rmtree(tmp, ignore_errors=True)


PROBES = {"cuda": probe_cuda, "triton": probe_triton, "metal": probe_metal}


def _safe_probe(lang: str, env: Env | None) -> dict:
    t0 = time.time()
    try:
        res = PROBES[lang](env)
    except Exception as e:   # a probe must never take the server down
        res = _result(lang, False, f"the check itself failed: {type(e).__name__}: {e}", "Run `python3 pz.py doctor` for details.")
    res["elapsed_ms"] = round((time.time() - t0) * 1000)
    return res


def platform_info(env: Env | None = None) -> dict:
    env = env or Env()
    return {"system": env.system, "machine": env.machine, "python": platform.python_version()}


def detect(env: Env | None = None, languages: list[str] | None = None) -> dict:
    """Blocking: probe the languages in parallel threads and return the full report."""
    langs = languages or LANGUAGE_IDS
    out: dict[str, dict] = {}

    def work(l):
        out[l] = _safe_probe(l, env)
    ts = [threading.Thread(target=work, args=(l,), daemon=True) for l in langs]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return {"platform": platform_info(env), "languages": {l: out[l] for l in langs}, "checked_at": time.time(),
            "took_ms": round((time.time() - t0) * 1000)}


# ----------------------------------------------------------------------------
# Cache for the server: probes run in background threads
# ----------------------------------------------------------------------------
_lock = threading.Lock()
_cache: dict[str, dict] = {}        # language -> last finished result
_running: dict[str, float] = {}     # language -> start time of the probe in flight
_checked_at = 0.0
_env_override: Env | None = None    # tests set this


def _probe_thread(lang: str) -> None:
    global _checked_at
    res = _safe_probe(lang, _env_override)
    with _lock:
        _cache[lang] = res
        _running.pop(lang, None)
        _checked_at = time.time()


def refresh(languages: list[str] | None = None) -> None:
    """Start background probes (non-blocking). A language already being probed is left alone."""
    for lang in languages or LANGUAGE_IDS:
        with _lock:
            if lang in _running:
                continue
            _running[lang] = time.time()
        threading.Thread(target=_probe_thread, args=(lang,), daemon=True, name=f"probe-{lang}").start()


def start_background() -> None:
    refresh()


def snapshot() -> dict:
    """The cached report at once. Languages never probed or being probed show state 'checking' (with the previous answer, if any)."""
    with _lock:
        langs = {}
        for l in LANGUAGE_IDS:
            prev = _cache.get(l)
            if l in _running:
                langs[l] = {"language": l, "name": tracks.LANGUAGES[l]["name"], "state": "checking", "can_run": None,
                            "reason": "Checking…", "fix": None, "device": None, "details": {}, "previous": prev}
            elif prev is not None:
                langs[l] = prev
            else:
                langs[l] = {"language": l, "name": tracks.LANGUAGES[l]["name"], "state": "checking", "can_run": None,
                            "reason": "Checking…", "fix": None, "device": None, "details": {}, "previous": None}
        return {"platform": platform_info(_env_override), "languages": langs, "checked_at": _checked_at,
                "checking": any(v["state"] == "checking" for v in langs.values())}


class RunBlocked(Exception):
    """This machine cannot run the language; str() is the reason."""

    def __init__(self, language: str, reason: str, fix: str | None):
        super().__init__(reason)
        self.language, self.reason, self.fix = language, reason, fix


def require(lang: str) -> None:
    """Raise RunBlocked unless `lang` can run here. A cached 'no' is re-probed once (this one language) before it blocks,
    so a stale answer (driver loaded after the server started) never blocks a machine that works."""
    with _lock:
        cur = _cache.get(lang)
    if cur is not None and cur.get("can_run"):
        return
    res = _safe_probe(lang, _env_override)
    with _lock:
        _cache[lang] = res
    if not res["can_run"]:
        raise RunBlocked(lang, res["reason"], res.get("fix"))


def require_arena(lang: str) -> None:
    """Arena Triton additionally needs nvcc: the shared test-data exporter is a
    generated CUDA binary and reuses reference.h/cuda solution.cu.  Triton
    puzzles do not need this, so the extra check lives here, not in probe_triton."""
    require(lang)
    if lang != "triton":
        return
    env = _env_override or Env()
    if find_nvcc(env) is None:
        raise RunBlocked("triton", "arena Triton needs nvcc (the shared test-data exporter is a CUDA binary).",
                         "Install the CUDA Toolkit with nvcc (or set CUDA_HOME); Triton puzzles alone do not need it.")
