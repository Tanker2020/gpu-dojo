"""Metal runner, detector and M01 tests. No Mac and no Metal device is needed.

The driver itself is Objective-C++ and is part of the M0 review; these tests
cover the Python side: build command construction, Metal compiler diagnostics,
the event protocol, every verdict path (with a fake child), the simulated Mac
detector cases, the doctor self-test on Linux, and the M01 puzzle/lesson.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checker"))
sys.path.insert(0, str(ROOT / "learning" / "measure"))
import lint  # noqa: E402
import runner  # noqa: E402
import system  # noqa: E402
import tracks  # noqa: E402
from system import CmdResult, Env  # noqa: E402

sys.path.insert(0, str(ROOT))
import pz  # noqa: E402


def fake_run_result(**kw):
    base = {"device": {"name": "Apple M3 Pro"}, "plan": [{"name": "test", "points": 10}],
            "tests": [{"name": "test", "points": 10, "passed": True,
                       "checks": [{"label": "out", "passed": True, "kind": "memory"}]}],
            "perf": [], "fatal": None, "timed_out": False, "done": True, "stdout": "",
            "compile_error": None, "returncode": 0}
    base.update(kw)
    return base


class MetalRunnerVerdicts(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pz_metal_test_"))
        self.meta = {"id": "m01_demo", "dir": self.tmp, "scoring": {"tests": 50, "memory": 20, "perf": 30},
                     "rules": []}
        self.comp = {"ok": True, "binary": Path("/bin/true"), "user": self.tmp / "your_code.metal",
                     "build_dir": self.tmp, "cached": False, "log": ""}
        self.old_compile = runner.compile_metal
        self.old_run = runner.run_metal
        self.old_ref = runner.metal_reference_perf
        self.old_val = runner.metal_validation
        runner.compile_metal = lambda meta, code, tag: self.comp
        runner.metal_reference_perf = lambda meta, device: {"bench": {"ms": 1.0}}

    def tearDown(self):
        runner.compile_metal = self.old_compile
        runner.run_metal = self.old_run
        runner.metal_reference_perf = self.old_ref
        runner.metal_validation = self.old_val

    def judge(self, result, **kw):
        runner.run_metal = lambda meta, comp, extra=None: result
        return runner.check_metal(self.meta, "kernel void add_ten() {}", record=False, **kw)

    def test_accept_path_and_perf_tier(self):
        r = self.judge(fake_run_result(perf=[{"name": "bench", "ms": 1.0}]))
        self.assertEqual(r["verdict"], "Accepted")
        self.assertTrue(r["solved"])
        self.assertEqual(r["score"]["total"], 100)
        self.assertEqual(r["perf"][0]["tier"], "gold")

    def test_compile_error_event(self):
        ev = {"kind": "metal", "log": "your_code.metal:4:9: error: use of undeclared identifier 'x'",
              "diagnostics": [{"line": 4, "col": 9, "severity": "error", "message": "use of undeclared identifier 'x'"}]}
        r = self.judge(fake_run_result(plan=[], tests=[], done=False, compile_error=ev))
        self.assertEqual(r["verdict"], "Compile Error")
        self.assertEqual(r["compile"]["diagnostics"][0]["line"], 4)
        self.assertEqual(r["status"], "compile_error")

    def test_compile_error_diagnostics_fallback(self):
        ev = {"kind": "metal", "log": "your_code.metal:5:1: error: unknown type name 'float4x4'", "diagnostics": []}
        r = self.judge(fake_run_result(plan=[], tests=[], done=False, compile_error=ev))
        self.assertEqual(r["verdict"], "Compile Error")
        self.assertEqual(r["compile"]["diagnostics"][0]["line"], 5)
        self.assertIn("unknown type name", r["compile"]["diagnostics"][0]["message"])

    def test_host_compile_failure(self):
        bad = {"ok": False, "log": "clang++: command not found", "binary": None,
               "user": self.tmp / "your_code.metal", "build_dir": self.tmp, "cached": False}
        runner.compile_metal = lambda meta, code, tag: bad
        r = runner.check_metal(self.meta, "x", record=False)
        self.assertEqual(r["verdict"], "Compile Error")
        self.assertIn("clang++", r["compile"]["log"])

    def test_timeout_and_runtime(self):
        r = self.judge(fake_run_result(timed_out=True, done=False, fatal=None))
        self.assertEqual(r["verdict"], "Time Limit Exceeded")
        r = self.judge(fake_run_result(tests=[{"name": "test", "points": 10, "passed": False,
                                                "checks": [{"label": "runtime", "passed": False, "message": "boom"}]}]))
        self.assertEqual(r["verdict"], "Runtime Error")

    def test_wrong_answer_and_memory_error(self):
        wrong = [{"name": "test", "points": 10, "passed": False,
                  "checks": [{"label": "out", "passed": False, "message": "1 of 4 values are wrong"}]}]
        r = self.judge(fake_run_result(tests=wrong))
        self.assertEqual(r["verdict"], "Wrong Answer")
        damaged = [{"name": "test", "points": 10, "passed": True,
                    "checks": [{"label": "out bounds", "passed": False, "kind": "memory",
                                "message": "Out-of-bounds write!"}]}]
        r = self.judge(fake_run_result(tests=damaged))
        self.assertEqual(r["verdict"], "Memory Error")
        self.assertFalse(r["memory"]["clean"])
        self.assertIn("data races", " ".join(r["memory"]["not_checked"]))

    def test_validation_run_can_make_memory_dirty(self):
        self.meta["metal_validation"] = True
        runner.metal_validation = lambda meta, comp: {"ran": True, "clean": False,
                                                      "summary": "1 Metal API/shader validation message(s)",
                                                      "report": "Metal Validation: buffer overrun"}
        r = self.judge(fake_run_result())
        self.assertEqual(r["verdict"], "Memory Error")
        self.assertEqual(r["memory"]["validation"]["ran"], True)

    def test_rule_violated(self):
        self.meta["rules"] = [{"desc": "uses __shared__", "pattern": "__shared__", "require": True}]
        r = self.judge(fake_run_result())
        self.assertEqual(r["verdict"], "Rule Violated")
        self.assertFalse(r["solved"])


class MetalBuildAndParsing(unittest.TestCase):
    def test_build_command(self):
        cmd = runner.metal_build_command(Path("/p/test.mm"), Path("/p/test"), [Path("/checker")], "/usr/bin/xcrun")
        self.assertEqual(cmd[0], "/usr/bin/xcrun")
        self.assertEqual(cmd[1], "clang++")
        self.assertIn("-fobjc-arc", cmd)
        self.assertIn("-std=c++17", cmd)
        self.assertIn("-framework", cmd)
        self.assertIn("Metal", cmd)
        self.assertIn("Foundation", cmd)
        self.assertEqual(cmd[-2:], ["-framework", "Foundation"])

    def test_compile_error_line_mapping(self):
        log = "program_source:7:19: error: use of undeclared identifier 'foo'\nyour_code.metal:3:1: warning: unused"
        diags = runner.parse_metal_diagnostics(log)
        self.assertEqual((diags[0]["line"], diags[0]["col"], diags[0]["severity"]), (7, 19, "error"))
        self.assertEqual((diags[1]["line"], diags[1]["severity"]), (3, "warning"))

    def test_clangxx_timeout_is_handled(self):
        old = runner.subprocess.run
        def boom(*a, **kw):
            raise subprocess.TimeoutExpired("xcrun", 10)
        runner.subprocess.run = boom
        try:
            self.assertIsNone(runner.metal_clangxx("/usr/bin/xcrun"))
        finally:
            runner.subprocess.run = old

    def test_compile_metal_toolchain_message(self):
        tmp = Path(tempfile.mkdtemp(prefix="pz_metal_build_"))
        (tmp / "test.mm").write_text("int main() { return 0; }\n")
        meta = {"id": "t", "dir": tmp}
        old_find, old_clang, old_build = runner.find_xcrun, runner.metal_clangxx, runner.METAL_BUILD
        runner.find_xcrun, runner.metal_clangxx, runner.METAL_BUILD = (lambda: "/usr/bin/xcrun"), (lambda x: None), tmp / "build"
        try:
            r = runner.compile_metal(meta, "// code\n", "user")
            self.assertFalse(r["ok"])
            self.assertIn("xcode-select", r["log"])
        finally:
            runner.find_xcrun, runner.metal_clangxx, runner.METAL_BUILD = old_find, old_clang, old_build

    def test_compile_metal_explains_a_broken_developer_path(self):
        tmp = Path(tempfile.mkdtemp(prefix="pz_metal_build_"))
        (tmp / "test.mm").write_text("int main() { return 0; }\n")
        meta = {"id": "t", "dir": tmp}
        old_find, old_clang, old_build, old_run = (runner.find_xcrun, runner.metal_clangxx,
                                                   runner.METAL_BUILD, runner.subprocess.run)
        runner.find_xcrun, runner.metal_clangxx, runner.METAL_BUILD = (lambda: "/usr/bin/xcrun"), (lambda x: "/x/clang++"), tmp / "build"
        runner.subprocess.run = lambda *a, **kw: types.SimpleNamespace(
            returncode=1, stdout="", stderr="xcrun: error: invalid active developer path (/Applications/Xcode.app)\n")
        try:
            r = runner.compile_metal(meta, "// code\n", "user")
            self.assertFalse(r["ok"])
            self.assertIn("xcode-select --reset", r["log"])
            self.assertNotIn("usually a bug", r["log"])
        finally:
            runner.find_xcrun, runner.metal_clangxx, runner.METAL_BUILD, runner.subprocess.run = old_find, old_clang, old_build, old_run

    def test_event_protocol(self):
        raw = "\n".join([
            '@@PZ {"type":"device","name":"Apple M3","cc":"metal"}',
            '@@PZ {"type":"plan","tests":[{"name":"t","points":10,"heavy":false,"example":false}]}',
            '@@PZ {"type":"test","name":"t","points":10,"passed":true,"checks":[]}',
            '@@PZ {"type":"perf","name":"bench","ms":0.5}',
            '@@PZ {"type":"done"}',
        ])
        r = runner.parse_harness_output(raw)
        self.assertTrue(r["done"])
        self.assertEqual(r["device"]["name"], "Apple M3")
        self.assertEqual(r["perf"][0]["ms"], 0.5)


class FakeMetalChild(unittest.TestCase):
    def script(self, body):
        tmp = Path(tempfile.mkdtemp(prefix="pz_metal_child_"))
        f = tmp / "fake.sh"
        f.write_text("#!/bin/sh\n" + body + "\n")
        os.chmod(f, 0o755)
        return {"binary": f, "user": tmp / "your_code.metal", "build_dir": tmp, "cached": False, "ok": True, "log": ""}

    def test_protocol_and_crash_and_timeout(self):
        meta = {"id": "fake", "time_limit": 2, "dir": Path(tempfile.mkdtemp(prefix="pz_metal_meta_"))}
        comp = self.script("""cat <<'EOF'
@@PZ {"type":"device","name":"Apple M3","cc":"metal"}
@@PZ {"type":"plan","tests":[{"name":"t","points":10,"heavy":false,"example":false}]}
@@PZ {"type":"test","name":"t","points":10,"passed":true,"checks":[]}
@@PZ {"type":"done"}
EOF""")
        r = runner.run_metal(meta, comp)
        self.assertTrue(r["done"])
        self.assertEqual(r["device"]["name"], "Apple M3")
        self.assertEqual(len(r["tests"]), 1)
        comp = self.script("exit 7")
        r = runner.run_metal(meta, comp)
        self.assertFalse(r["done"])
        self.assertIn("crashed", r["fatal"])
        comp = self.script("sleep 5")
        r = runner.run_metal(meta, comp)
        self.assertTrue(r["timed_out"])
        self.assertIn("Timed out", r["fatal"])

    def test_compile_error_protocol(self):
        meta = {"id": "fake", "time_limit": 2, "dir": Path(tempfile.mkdtemp(prefix="pz_metal_meta_"))}
        comp = self.script("""cat <<'EOF'
@@PZ {"type":"compile_error","kind":"metal","log":"your_code.metal:2:4: error: bad","diagnostics":[{"line":2,"col":4,"severity":"error","message":"bad"}]}
EOF""")
        r = runner.run_metal(meta, comp)
        self.assertEqual(r["compile_error"]["diagnostics"][0]["line"], 2)


class FakeValidationChild(unittest.TestCase):
    def script(self, body):
        tmp = Path(tempfile.mkdtemp(prefix="pz_metal_val_"))
        f = tmp / "fake.sh"
        f.write_text("#!/bin/sh\n" + body + "\n")
        os.chmod(f, 0o755)
        return {"binary": f, "user": tmp / "your_code.metal", "build_dir": tmp, "ok": True, "log": ""}

    def test_failed_assertion_and_sigabrt_are_reported(self):
        comp = self.script("""echo "validateComputeFunctionArguments:1092: failed assertion '(buffer->length() - offset) >= 4'"
echo "-[MTLComputeCommandEncoder setBuffer:offset:atIndex:]: failed assertion"
kill -ABRT $$""")
        r = runner.metal_validation({"id": "fake", "time_limit": 5}, comp)
        self.assertFalse(r["clean"])
        self.assertIn("SIGABRT", r["summary"])
        self.assertIn("failed assertion", r["report"])
        self.assertIn("validateComputeFunctionArguments", r["report"])

    def test_nonzero_exit_keeps_a_tail_and_a_reason(self):
        comp = self.script("""echo "Metal Validation: something broke"
echo "second line"
exit 3""")
        r = runner.metal_validation({"id": "fake", "time_limit": 5}, comp)
        self.assertFalse(r["clean"])
        self.assertTrue(r["summary"])
        self.assertIn("something broke", r["report"])


class SimulatedMac(unittest.TestCase):
    CLANG = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++"
    METAL = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal"

    def env(self, **kw):
        profiler = CmdResult(0, json.dumps({"SPDisplaysDataType": [{"sppci_model": "Apple M3 Pro"}]}))
        def run(cmd, timeout, env=None):
            key = os.path.basename(cmd[0])
            if key == "xcrun":
                return CmdResult(0, (self.CLANG if "clang++" in cmd else self.METAL) + "\n")
            if key == "clang++":
                return CmdResult(0, "Apple clang version 16.0.0 (clang-1600.0.26.4)\nTarget: arm64-apple-darwin23.5.0\n")
            if key == "sw_vers":
                return CmdResult(0, "14.5\n")
            if key == "sysctl":
                return CmdResult(0, "1\n" if "hw.optional.arm64" in cmd else "Apple M3 Pro\n")
            if key == "system_profiler":
                return profiler
            if key == "selftest":
                return CmdResult(0, "STEP device OK Apple M3 Pro\nSTEP compile OK\nSTEP pipeline OK\nSTEP run OK\nSELFTEST OK\n")
            return CmdResult(None, f"{cmd[0]}: not found")
        tools = ("xcrun", "system_profiler", "sw_vers", "sysctl")
        e = Env(run=run, which=lambda n: f"/usr/bin/{n}" if n in tools else None,
                exists=lambda p: True, environ={}, system="Darwin", machine="arm64")
        return e

    def test_probe_ready(self):
        r = system.probe_metal(self.env())
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["device"], "Apple M3 Pro")
        self.assertEqual(r["details"]["macos"], "14.5")
        self.assertEqual(r["details"]["chip"], "Apple M3 Pro")
        self.assertEqual(r["details"]["clangxx"], self.CLANG)
        self.assertEqual(r["details"]["offline_metal_compiler"], self.METAL)

    def test_missing_command_line_tools(self):
        env = self.env()
        env.which = lambda n: None
        r = system.probe_metal(env)
        self.assertFalse(r["can_run"])
        self.assertIn("xcode-select", r["fix"])

    def test_xcrun_cannot_find_clangxx(self):
        env = self.env()
        old = env.run
        env.run = lambda cmd, timeout, env=None: CmdResult(1, "xcrun: error: unable to find utility \"clang++\"")
        r = system.probe_metal(env)
        self.assertFalse(r["can_run"])
        self.assertIn("clang++", r["reason"])
        self.assertIn("xcode-select", r["fix"])

    def test_no_gpu_name_uses_the_fallback_and_still_runs(self):
        env = self.env()
        old = env.run
        def run(cmd, timeout, env=None):
            if os.path.basename(cmd[0]) == "system_profiler":
                return CmdResult(0, json.dumps({"SPDisplaysDataType": [{}]}))
            return old(cmd, timeout, env)
        env.run = run
        r = system.probe_metal(env)
        self.assertTrue(r["can_run"], r["reason"])
        self.assertEqual(r["device"], "Apple GPU")

    def test_selftest_steps(self):
        env = self.env()
        old = env.run
        def run(cmd, timeout, env=None):
            if os.path.basename(cmd[0]) == "selftest" or str(cmd[0]).endswith("selftest"):
                return CmdResult(0, "STEP device OK Apple M3 Pro\nSTEP compile OK\nSTEP pipeline OK\nSTEP run OK\nSELFTEST OK\n")
            return old(cmd, timeout, env)
        env.run = run
        r = system.metal_selftest(env)
        self.assertTrue(r["ok"], r)
        names = [s["name"] for s in r["steps"]]
        self.assertIn("compile", names)
        self.assertIn("run", names)

    def test_linux_selftest_is_refused(self):
        env = Env(system="Linux", machine="x86_64")
        r = system.metal_selftest(env)
        self.assertFalse(r["ok"])
        self.assertTrue(r["steps"])


class PythonFloor(unittest.TestCase):
    def test_three_nine_is_the_floor(self):
        self.assertTrue(pz.check_python((3, 9)))
        self.assertTrue(pz.check_python((3, 12)))
        buf = io.StringIO()
        with redirect_stderr(buf):
            self.assertFalse(pz.check_python((3, 8)))
        self.assertIn("3.9", buf.getvalue())
        self.assertIn("macOS", buf.getvalue())


class M01Files(unittest.TestCase):
    def test_catalogue_and_scoring(self):
        ps = runner.list_puzzles("metal")
        self.assertEqual([p["id"] for p in ps], ["m01_map"])
        meta = runner.get_puzzle("m01_map", "metal")
        self.assertEqual(meta["standard"], 2)
        self.assertEqual(meta["scoring"], {"tests": 50, "memory": 20, "perf": 30})
        d = ROOT / "puzzles_metal" / "m01_map"
        self.assertTrue((d / "starter.metal").exists())
        self.assertTrue((d / "solution.metal").exists())
        self.assertTrue((d / "test.mm").exists())
        self.assertIn('pz::pipeline("add_ten")', (d / "test.mm").read_text())
        self.assertNotIn("out[i] = a[i] + 10.0f", (d / "starter.metal").read_text())
        self.assertIn("out[i] = a[i] + 10.0f", (d / "solution.metal").read_text())

    def test_lesson_passes_the_standard(self):
        r = lint.lint_lesson(ROOT / "puzzles_metal" / "m01_map", lint.load_glossary(), lint.known_viz_types())
        self.assertEqual(r["standard"], 2)
        self.assertEqual(r["errors"], [])
        self.assertGreaterEqual(r["viz"], 1)


if __name__ == "__main__":
    unittest.main()
