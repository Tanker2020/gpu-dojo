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
def probe_metal(env: Env | None = None) -> dict:
    env = env or Env()
    here = f"{env.system} {env.machine}"
    details = {"platform": here}
    if env.system != "Darwin" or env.machine not in ("arm64", "aarch64"):
        return _result("metal", False, f"Metal runs only on macOS with Apple Silicon (arm64); this machine is {here}.",
                       "Run this app on an Apple Silicon Mac to use the Metal track.", details=details)
    xcrun = env.which("xcrun")
    if not xcrun:
        return _result("metal", False, "xcrun was not found, so the Xcode command line tools are not installed.",
                       "Run `xcode-select --install`.", details=details)
    r = env.run([xcrun, "-sdk", "macosx", "--find", "metal"], CMD_TIMEOUT)
    if r.rc != 0 or not r.out.strip():
        return _result("metal", False, f"xcrun cannot find the Metal compiler ({_first_line(r.out, 'no output')}).",
                       "Install Xcode (the Metal compiler is part of full Xcode, not only the command line tools), run it once, "
                       "then `sudo xcode-select -s /Applications/Xcode.app`.", details=details)
    details["metal_compiler"] = r.out.strip().splitlines()[0]
    r = env.run([env.which("system_profiler") or "system_profiler", "SPDisplaysDataType"], 20)
    names = [ln.split(":", 1)[1].strip() for ln in r.out.splitlines() if ln.strip().startswith("Chipset Model:")]
    metal_ok = r.rc == 0 and "Metal" in r.out
    if not (names and metal_ok):
        return _result("metal", False, f"no Metal device was reported by system_profiler ({_first_line(r.out, 'no output')}).",
                       "Metal needs an Apple Silicon GPU; check System Information > Graphics.", details=details)
    details["devices"] = names
    return _result("metal", True, f"Metal compiler and {names[0]} found.", device=names[0], details=details)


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
