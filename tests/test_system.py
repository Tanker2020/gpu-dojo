"""Tests for checker/system.py with injected command results (no GPU, nvcc, torch or Mac needed).

Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checker"))
import system  # noqa: E402
from system import CmdResult, Env  # noqa: E402

PY = "/fake/triton-venv/bin/python"
HDR = "/fake/headers/include"


def smi_ok():
    return CmdResult(0, "NVIDIA GeForce RTX 9999, 9.9, 24000 MiB, 600.01\n")


def torch_json(cuda=True, triton="3.9.0", include="/nonexistent/include/python3.12"):
    out = {"include": include, "pyver": "3.12", "torch": "2.15.0+cu134", "cuda": cuda,
           "device": "NVIDIA GeForce RTX 9999" if cuda else None, "triton": triton}
    if triton is None:
        out["triton_error"] = "ImportError: no triton"
    return CmdResult(0, "noise\nPZJSON " + json.dumps(out) + "\n")


def make_env(system_="Linux", machine="x86_64", tools=(), files=(), cmds=None, environ=None):
    """tools: names `which` finds. files: paths that exist. cmds: {basename or 'python': fn(cmd) -> CmdResult}."""
    cmds = cmds or {}
    calls = []

    def run(cmd, timeout, env=None):
        calls.append((list(cmd), timeout))
        key = "python" if cmd[0] == PY else os.path.basename(cmd[0])
        fn = cmds.get(key)
        if fn is None:
            return CmdResult(None, f"{cmd[0]}: not found")
        return fn(cmd) if callable(fn) else fn

    def which(name):
        return f"/usr/bin/{name}" if name in tools else None

    e = Env(run=run, which=which, exists=lambda p: p in files, environ=dict(environ or {}), system=system_, machine=machine)
    e.calls = calls
    return e


NVCC_OUT = CmdResult(0, "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.4, V13.4.1\n")


def linux_nvidia(**kw):
    env = dict(PZ_TRITON_PYTHON=PY, PZ_TRITON_CPATH=HDR)
    return make_env("Linux", "x86_64", tools=("nvcc", "nvidia-smi", "compute-sanitizer", "gcc"),
                    files=(PY, HDR + "/Python.h"),
                    cmds={"nvcc": NVCC_OUT, "nvidia-smi": smi_ok(), "compute-sanitizer": CmdResult(0, "NVIDIA (R) Compute Sanitizer\nVersion 2026.3\n"),
                          "python": torch_json(**kw)}, environ=env)


class LinuxNvidia(unittest.TestCase):
    def test_everything_runs_except_metal(self):
        rep = system.detect(linux_nvidia())
        L = rep["languages"]
        self.assertTrue(L["cuda"]["can_run"], L["cuda"]["reason"])
        self.assertEqual(L["cuda"]["device"], "NVIDIA GeForce RTX 9999")      # taken from nvidia-smi, not hard coded
        self.assertEqual(L["cuda"]["details"]["nvcc"]["version"], "13.4")
        self.assertTrue(L["cuda"]["details"]["compute_sanitizer"]["available"])
        self.assertTrue(L["triton"]["can_run"], L["triton"]["reason"])
        self.assertFalse(L["metal"]["can_run"])
        self.assertIn("Linux x86_64", L["metal"]["reason"])
        self.assertTrue(L["metal"]["fix"])
        self.assertEqual(rep["platform"]["system"], "Linux")

    def test_triton_probe_really_imports_torch_and_checks_cuda(self):
        env = linux_nvidia()
        system.probe_triton(env)
        cmd, timeout = env.calls[0]
        self.assertEqual(cmd[0], PY)
        script = cmd[2]
        self.assertIn("import torch", script)
        self.assertIn("torch.cuda.is_available()", script)
        self.assertLessEqual(timeout, 120)

    def test_sanitizer_missing_is_reported_separately(self):
        env = linux_nvidia()
        env.which = lambda n: None if n == "compute-sanitizer" else f"/usr/bin/{n}"
        r = system.probe_cuda(env)
        self.assertTrue(r["can_run"])
        self.assertFalse(r["details"]["compute_sanitizer"]["available"])
        self.assertIn("compute-sanitizer", r["reason"])


class Mac(unittest.TestCase):
    CLANG = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"
    METAL = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal"

    def mac(self, **kw):
        profiler = CmdResult(0, json.dumps({"SPDisplaysDataType": [
            {"sppci_model": "Apple M3 Pro", "_name": "Apple M3 Pro"}]}))
        def xcrun(cmd):
            return CmdResult(0, (self.CLANG if "clang++" in cmd else self.METAL) + "\n")
        def sysctl(cmd):
            return CmdResult(0, "1\n" if "hw.optional.arm64" in cmd else "Apple M3 Pro\n")
        cmds = {"xcrun": xcrun, "clang++": CmdResult(0, "Apple clang version 16.0.0 (clang-1600.0.26.4)\n"),
                "system_profiler": profiler, "sw_vers": CmdResult(0, "14.5\n"), "sysctl": sysctl}
        cmds.update(kw.pop("cmds", {}))
        machine = kw.pop("machine", "arm64")
        return make_env("Darwin", machine, tools=("xcrun", "system_profiler", "gcc", "sw_vers", "sysctl"), cmds=cmds, **kw)

    def test_metal_runs_cuda_and_triton_do_not(self):
        L = system.detect(self.mac())["languages"]
        self.assertTrue(L["metal"]["can_run"], L["metal"]["reason"])
        self.assertEqual(L["metal"]["device"], "Apple M3 Pro")
        self.assertFalse(L["cuda"]["can_run"])
        self.assertIn("nvcc", L["cuda"]["reason"])
        self.assertFalse(L["triton"]["can_run"])
        self.assertIn("does not exist", L["triton"]["reason"])

    def test_intel_mac_cannot_run_metal(self):
        env = make_env("Darwin", "x86_64", tools=("xcrun",))
        r = system.probe_metal(env)
        self.assertFalse(r["can_run"])
        self.assertIn("Apple Silicon", r["reason"])

    def test_no_xcode(self):
        env = make_env("Darwin", "arm64", tools=())
        r = system.probe_metal(env)
        self.assertFalse(r["can_run"])
        self.assertIn("xcode-select", r["fix"])

    def test_compiler_missing(self):
        r = system.probe_metal(self.mac(cmds={"xcrun": CmdResult(1, "xcrun: error: unable to find utility \"clang++\"")}))
        self.assertFalse(r["can_run"])
        self.assertIn("xcode-select", r["fix"])

    def test_metal_details_are_pasteable(self):
        r = system.probe_metal(self.mac())
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["details"]["macos"], "14.5")
        self.assertEqual(r["details"]["chip"], "Apple M3 Pro")
        self.assertEqual(r["details"]["clangxx"], self.CLANG)
        self.assertEqual(r["details"]["device"], "Apple M3 Pro")

    def test_profiler_without_a_name_uses_the_fallback(self):
        r = system.probe_metal(self.mac(cmds={"system_profiler": CmdResult(0, json.dumps({"SPDisplaysDataType": [{}]}))}))
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["device"], "Apple GPU")
        self.assertIn("fallback", r["reason"])

    def test_localized_profiler_labels_do_not_matter(self):
        # system_profiler's human labels are localized; only the JSON keys are stable.
        r = system.probe_metal(self.mac(cmds={"system_profiler": CmdResult(0, json.dumps(
            {"SPDisplaysDataType": [{"sppci_model": "Apple M3 Max"}]}))}))
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["device"], "Apple M3 Max")

    def test_profiler_timeout_does_not_block_the_track(self):
        r = system.probe_metal(self.mac(cmds={"system_profiler": CmdResult(None, "", True)}))
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["device"], "Apple GPU")
        self.assertIn("timed out", r["details"]["system_profiler"])
        self.assertIn("fallback", r["reason"])

    def test_rosetta_x86_64_python_on_apple_silicon(self):
        env = self.mac(machine="x86_64")
        r = system.probe_metal(env)
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["details"]["arch"], "x86_64")
        self.assertTrue(r["details"]["apple_silicon"])

    def test_intel_mac_is_rejected(self):
        env = self.mac(machine="x86_64")
        old = env.run
        env.run = lambda cmd, timeout, env=None: (CmdResult(0, "0\n")
            if os.path.basename(cmd[0]) == "sysctl" and "hw.optional.arm64" in cmd else old(cmd, timeout, env))
        r = system.probe_metal(env)
        self.assertFalse(r["can_run"])
        self.assertIn("Apple Silicon", r["reason"])

    def test_mac_never_runs_linux_only_commands(self):
        env = self.mac()
        system.detect(env)
        used = {os.path.basename(c[0]) for c, _ in env.calls}
        self.assertNotIn("nvidia-smi", used)
        self.assertNotIn("nvcc", used)


class NothingAvailable(unittest.TestCase):
    def test_all_false_each_with_reason_and_fix(self):
        env = make_env("Linux", "x86_64")
        rep = system.detect(env)
        for lang, r in rep["languages"].items():
            self.assertFalse(r["can_run"], lang)
            self.assertTrue(r["reason"], lang)
            self.assertTrue(r["fix"], lang)
        self.assertEqual(env.calls, [])   # nothing to run, so nothing was run

    def test_nvcc_without_driver(self):
        env = make_env(tools=("nvcc",), cmds={"nvcc": NVCC_OUT})
        r = system.probe_cuda(env)
        self.assertFalse(r["can_run"])
        self.assertIn("nvidia-smi", r["reason"])

    def test_nvidia_smi_lists_no_gpu(self):
        env = make_env(tools=("nvcc", "nvidia-smi"), cmds={"nvcc": NVCC_OUT, "nvidia-smi": CmdResult(9, "NVIDIA-SMI has failed")})
        r = system.probe_cuda(env)
        self.assertFalse(r["can_run"])
        self.assertIn("no GPU", r["reason"])

    def test_timeouts_are_reported_not_raised(self):
        env = make_env(tools=("nvcc",), cmds={"nvcc": CmdResult(None, "", True)})
        r = system.probe_cuda(env)
        self.assertFalse(r["can_run"])
        self.assertIn("timed out", r["reason"])

    def test_a_crashing_probe_does_not_escape(self):
        def boom(env):
            raise RuntimeError("kaput")
        old = system.PROBES["metal"]
        system.PROBES["metal"] = boom
        try:
            r = system.detect(make_env(), ["metal"])["languages"]["metal"]
        finally:
            system.PROBES["metal"] = old
        self.assertFalse(r["can_run"])
        self.assertIn("kaput", r["reason"])


class TritonSubCases(unittest.TestCase):
    def test_missing_venv(self):
        env = linux_nvidia()
        env.exists = lambda p: p == HDR + "/Python.h"      # the interpreter is not there
        r = system.probe_triton(env)
        self.assertFalse(r["can_run"])
        self.assertIn(PY, r["reason"])
        self.assertIn("requirements-triton.txt", r["fix"])
        self.assertEqual(env.calls, [])

    def test_missing_python_h(self):
        env = linux_nvidia()
        env.exists = lambda p: p == PY
        r = system.probe_triton(env)
        self.assertFalse(r["can_run"])
        self.assertIn("Python.h", r["reason"])
        self.assertIn("python3-dev", r["fix"])

    def test_python_h_found_next_to_the_interpreters_own_include_dir(self):
        env = linux_nvidia(include="/usr/include/python3.12")
        env.exists = lambda p: p in (PY, "/usr/include/python3.12/Python.h")
        self.assertTrue(system.probe_triton(env)["can_run"])

    def test_cuda_unavailable(self):
        r = system.probe_triton(linux_nvidia(cuda=False))
        self.assertFalse(r["can_run"])
        self.assertIn("torch.cuda.is_available() is False", r["reason"])

    def test_torch_import_fails(self):
        env = linux_nvidia()
        env.run = lambda cmd, timeout, e=None: CmdResult(1, "Traceback...\nModuleNotFoundError: No module named 'torch'\n")
        r = system.probe_triton(env)
        self.assertFalse(r["can_run"])
        self.assertIn("No module named 'torch'", r["reason"])

    def test_import_torch_times_out(self):
        env = linux_nvidia()
        env.run = lambda cmd, timeout, e=None: CmdResult(None, "", True)
        r = system.probe_triton(env)
        self.assertFalse(r["can_run"])
        self.assertIn("did not finish", r["reason"])

    def test_triton_package_missing(self):
        r = system.probe_triton(linux_nvidia(triton=None))
        self.assertFalse(r["can_run"])
        self.assertIn("import triton", r["reason"])

    def test_gcc_missing(self):
        env = linux_nvidia()
        env.which = lambda n: None
        r = system.probe_triton(env)
        self.assertFalse(r["can_run"])
        self.assertIn("gcc", r["reason"])

    def test_environment_settings(self):
        env = make_env(environ={"PZ_TRITON_PYTHON": PY, "PZ_TRITON_CPATH": HDR, "CPATH": "/mine", "PZ_TRITON_CACHE": "/c"})
        ce = system.triton_child_env(env)
        self.assertEqual(ce["CPATH"], HDR + os.pathsep + "/mine")
        self.assertEqual(ce["TRITON_DEFAULT_FP_FUSION"], "1")
        self.assertEqual(ce["TRITON_CACHE_DIR"], "/c")
        self.assertEqual(system.triton_python(env), PY)

    def test_defaults_are_under_toolchains(self):
        env = make_env(environ={})
        self.assertTrue(system.triton_python(env).endswith(os.path.join("toolchains", "triton-venv", "bin", "python")))
        self.assertIn("pyheaders", system.triton_cpath(env))
        env = make_env(environ={"PZ_TOOLCHAINS": "/elsewhere"})
        self.assertEqual(system.triton_python(env), "/elsewhere/triton-venv/bin/python")


class CacheAndRequire(unittest.TestCase):
    def setUp(self):
        self._old = (system._env_override, dict(system._cache), dict(system._running))
        system._cache.clear()
        system._running.clear()

    def tearDown(self):
        system._env_override = self._old[0]
        system._cache.clear(); system._cache.update(self._old[1])
        system._running.clear(); system._running.update(self._old[2])

    def wait(self):
        import time
        for _ in range(200):
            if not system.snapshot()["checking"]:
                return
            time.sleep(0.01)
        self.fail("probes did not finish")

    def test_snapshot_is_immediate_and_shows_checking(self):
        import threading
        gate = threading.Event()
        env = linux_nvidia()
        real = env.run
        env.run = lambda cmd, timeout, e=None: (gate.wait(5), real(cmd, timeout, e))[1]
        system._env_override = env
        system.refresh()
        snap = system.snapshot()
        self.assertEqual(snap["languages"]["cuda"]["state"], "checking")
        self.assertTrue(snap["checking"])
        gate.set()
        self.wait()
        self.assertTrue(system.snapshot()["languages"]["cuda"]["can_run"])

    def test_require_blocks_with_reason_and_fix(self):
        system._env_override = make_env()
        with self.assertRaises(system.RunBlocked) as cm:
            system.require("cuda")
        self.assertIn("nvcc", cm.exception.reason)
        self.assertTrue(cm.exception.fix)

    def test_require_reprobes_a_stale_no(self):
        system._env_override = make_env()
        system.refresh(); self.wait()
        self.assertFalse(system.snapshot()["languages"]["cuda"]["can_run"])
        system._env_override = linux_nvidia()          # the driver came up after the server started
        system.require("cuda")                          # does not raise
        self.assertTrue(system.snapshot()["languages"]["cuda"]["can_run"])


if __name__ == "__main__":
    unittest.main()
