"""CPU-only regressions for the arena judge: trusted plan, malformed events, perf, progress."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checker"))
from arena_engine import judge, spec  # noqa: E402


class _FakeLang:
    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        self.saved = judge.LANGUAGES["triton"]
        judge.LANGUAGES["triton"] = {
            **self.saved,
            "rules": lambda p, c: [{"desc": "ok", "ok": True}],
            "precheck": lambda c: {"ok": True, "log": "", "diagnostics": []},
            "gen_driver": lambda p, t, h: "",
            "build": lambda *a, **k: {"ok": True, "log": "", "diagnostics": [], "cached": False, "artifact": {}},
            "run": lambda art, args, to: (self.raw, 0, False),
            "selftest": None,
        }

    def __exit__(self, *exc):
        judge.LANGUAGES["triton"] = self.saved


def plan_and_tests(problem):
    tests = spec.resolved_tests(problem)
    lines = ['@@PZ ' + json.dumps({"type": "plan", "tests": [
        {"name": t["name"], "points": 1, "heavy": t["heavy"], "example": t["example"]} for t in tests]})]
    for t in tests:
        lines.append('@@PZ ' + json.dumps({"type": "test", "name": t["name"], "points": 1, "passed": True,
                                           "checks": [{"label": "output", "passed": True, "message": "ok"}],
                                           "shows": [], "info": [], "params": [], "heavy": t["heavy"],
                                           "example": t["example"]}))
    lines.append('@@PZ {"type":"done"}')
    return "\n".join(lines) + "\n", tests


class JudgeRegressions(unittest.TestCase):
    def test_empty_plan_is_runtime_error(self):
        p = spec.find_problem(1)
        with _FakeLang('@@PZ {"type":"done"}\n'):
            r = judge.judge(p, "triton", "code", "submit", sanitize=False)
        self.assertEqual(r["verdict"], "Runtime Error", r)
        self.assertIn("test plan", r["message"])
        self.assertEqual(r["total"], len(spec.resolved_tests(p)))

    def test_partial_plan_is_runtime_error(self):
        p = spec.find_problem(1)
        raw = ('@@PZ {"type":"plan","tests":[{"name":"Example 1","points":1,"heavy":false,"example":true}]}\n'
               '@@PZ {"type":"test","name":"Example 1","points":1,"passed":true,"checks":'
               '[{"label":"C","passed":true,"message":"ok"}],"shows":[],"info":[],"params":[],'
               '"heavy":false,"example":true}\n'
               '@@PZ {"type":"done"}\n')
        with _FakeLang(raw):
            r = judge.judge(p, "triton", "code", "submit", sanitize=False)
        self.assertEqual(r["verdict"], "Runtime Error", r)
        self.assertIn("test plan", r["message"])

    def test_malformed_event_is_runtime_error(self):
        p = spec.find_problem(1)
        with _FakeLang('@@PZ []\n@@PZ {"type":"done"}\n'):
            r = judge.judge(p, "triton", "code", "submit", sanitize=False)
        self.assertEqual(r["verdict"], "Runtime Error", r)
        self.assertIn("malformed", r["message"].lower())
        self.assertEqual(r["total"], len(spec.resolved_tests(p)))

    def test_ranked_problem_without_bench_is_not_accepted(self):
        p = spec.find_problem(31)          # perf:true, has a naive -> ranked
        raw, tests = plan_and_tests(p)
        with _FakeLang(raw):
            r = judge.judge(p, "triton", "code", "submit", sanitize=False)
        self.assertEqual(r["verdict"], "Runtime Error", r)
        self.assertIn("ranked", r["message"])
        self.assertNotEqual(r["verdict"], "Accepted")

    def test_missing_reference_keeps_acceptance_and_warns(self):
        p = spec.find_problem(31)
        raw, tests = plan_and_tests(p)
        bench = next(t for t in tests if t.get("bench"))
        raw = raw.replace('@@PZ {"type":"done"}',
                          '@@PZ ' + json.dumps({"type": "perf", "name": bench["name"], "ms": 1.0}) +
                          '\n@@PZ {"type":"done"}')
        with _FakeLang(raw), mock.patch.object(judge, "approach_perf", return_value=None):
            r = judge.judge(p, "triton", "code", "submit", sanitize=False)
        self.assertEqual(r["verdict"], "Accepted", r)
        self.assertIsNone(r["tier"])
        self.assertTrue(any("reference timing unavailable" in w for w in r["warnings"]), r)

    def test_verify_ranked_solution_without_tier_is_bad(self):
        p = spec.find_problem(31)
        accepted_no_tier = {"verdict": "Accepted", "message": "ok", "passed": 7, "total": 7,
                            "tier": None, "perf": [{"name": "N = 40,000,000", "ms": 1.0}],
                            "runtime_ms": 1.0, "sanitizer": [], "failing": None}
        saved_selftest = judge.LANGUAGES["triton"].get("selftest")
        judge.LANGUAGES["triton"]["selftest"] = lambda problem, artifact: {
            "ok": True, "checks": [{"label": "reference self-test: output", "passed": True}], "log": ""}
        try:
            with mock.patch.multiple(
                    judge,
                    get_test_binary=lambda *a, **k: {"ok": True, "log": "", "diagnostics": [],
                                                     "artifact": {}, "cached": False},
                    approach_perf=lambda *a, **k: None,
                    judge=lambda *a, **k: accepted_no_tier,
                    starter_code=lambda *a, **k: "starter"):
                r = judge.verify_problem(p, judge.verify_context(), "triton")
            self.assertFalse(r["ok"], r)
            self.assertIn("no tier", "\n".join(r["details"]))
        finally:
            judge.LANGUAGES["triton"]["selftest"] = saved_selftest

    def test_duplicate_custom_names_are_distinct(self):
        p = spec.find_problem(1)
        cs = spec.custom_tests_to_tests(p, [
            {"name": "same", "scalars": {"N": 3}, "data": {"A": [1, 2, 3], "B": [4, 5, 6]}},
            {"name": "same", "scalars": {"N": 3}, "data": {"A": [1, 2, 3], "B": [4, 5, 6]}},
        ])
        self.assertEqual(len({c["name"] for c in cs}), 2)

    def test_program_problem_rejects_triton_in_the_judge(self):
        p = spec.find_problem(101)          # program problem: CUDA only
        with self.assertRaises(spec.SpecError) as cm:
            judge.judge(p, "triton", "x = 1", "run", sanitize=False)
        self.assertIn("CUDA only", str(cm.exception))

    def test_cuda_perf_key_ignores_the_languages_block(self):
        p = spec.find_problem(1)
        src = (p.dir / "cuda" / "solution.cu").read_text()
        saved = p.meta.get("languages")
        before = judge._perf_key(p, "cuda", src)
        try:
            p.meta["languages"] = {"cuda": {"status": "full"},
                                   "triton": {"status": "full", "reason": "x", "perf": True}}
            self.assertEqual(judge._perf_key(p, "cuda", src), before)
            self.assertEqual(judge._perf_key(p, "cuda", src),
                             judge._perf_key(p, "cuda", src))
        finally:
            if saved is None:
                p.meta.pop("languages", None)
            else:
                p.meta["languages"] = saved

    def test_new_problem_first_triton_submission_does_not_create_cuda(self):
        old = judge.WORKSPACE
        tmp = Path(tempfile.mkdtemp(prefix="pz_a11_progress_"))
        try:
            judge.WORKSPACE = tmp
            p = spec.find_problem(1)
            res = {"verdict": "Accepted", "passed": 1, "total": 1, "runtime_ms": 1.0, "tier": None}
            judge.record_submission(p, "triton", "code", res)
            prog = json.loads((tmp / "progress.json").read_text())
            self.assertEqual(list(prog[p.slug]["languages"]), ["triton"])
            self.assertNotIn("cuda", prog[p.slug]["languages"])
        finally:
            judge.WORKSPACE = old
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
