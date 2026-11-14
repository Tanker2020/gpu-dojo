"""Run / Submit / verify pipeline for arena problems.

Language-agnostic: it consumes harness-protocol events (see checker/harness.cuh), whatever produced them.

Verdicts, in precedence order:
  Compile Error > (Time Limit Exceeded: the run timed out) > Runtime Error > Wrong Answer
  > Memory Error > Race Detected > Accepted.
(A timeout is checked first among run failures because a hung program also "did not finish";
 with --stop-on-fail a Wrong Answer always stops the run before anything can hang.)
"""
from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from pathlib import Path

from . import spec
from .languages import LANGUAGES, ARENA_BUILD
from . import languages
from .spec import Problem

runner = languages.runner
ROOT = spec.ROOT
WORKSPACE = runner.WORKSPACE / "arena"
PERF_FILE = runner.BUILD / "arena_perf.json"
GPU_LOCK = runner.GPU_LOCK
_store_lock = threading.Lock()
_perf_lock = threading.Lock()
TIER_RANK = {"gold": 4, "silver": 3, "bronze": 2, "slow": 1, "very slow": 0}

_gpu_name: str | None = None


def gpu_name() -> str:
    global _gpu_name
    if _gpu_name is None:
        _gpu_name = runner.gpu_info().get("name", "unknown")
    return _gpu_name


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


# ----------------------------------------------------------------------------
# Workspace: drafts, submissions, progress
# ----------------------------------------------------------------------------
def starter_code(problem: Problem, lang: str) -> str:
    f = next(iter((problem.dir / lang).glob("starter.*")))
    return f.read_text()


def draft_file(problem: Problem, lang: str) -> Path:
    return WORKSPACE / problem.slug / f"{lang}.{LANGUAGES[lang]['ext']}"


def load_code(problem: Problem, lang: str) -> str:
    f = draft_file(problem, lang)
    return f.read_text() if f.exists() else starter_code(problem, lang)


def save_code(problem: Problem, lang: str, code: str) -> None:
    f = draft_file(problem, lang)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(code)


def reset_code(problem: Problem, lang: str) -> str:
    code = starter_code(problem, lang)
    save_code(problem, lang, code)
    return code


def _sub_file(problem: Problem) -> Path:
    return WORKSPACE / problem.slug / "submissions.json"


def load_submissions(problem: Problem) -> list[dict]:
    try:
        return json.loads(_sub_file(problem).read_text())
    except Exception:
        return []


def load_progress() -> dict:
    try:
        return json.loads((WORKSPACE / "progress.json").read_text())
    except Exception:
        return {}


def record_submission(problem: Problem, lang: str, code: str, res: dict) -> dict:
    with _store_lock:
        subs = load_submissions(problem)
        sub = {"id": (subs[-1]["id"] + 1) if subs else 1, "time": time.time(), "language": lang,
               "verdict": res["verdict"], "passed": res["passed"], "total": res["total"],
               "runtime_ms": res.get("runtime_ms"), "tier": res.get("tier"), "ratio_ref": res.get("ratio_ref"),
               "ratio_naive": res.get("speedup_vs_naive"), "code": code}
        subs.append(sub)
        f = _sub_file(problem)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(subs, indent=1))
        prog = load_progress()
        existed = problem.slug in prog
        p = prog.setdefault(problem.slug, {"status": "attempted", "attempts": 0})
        # Old progress files have only the top-level status: migrate existing
        # entries as CUDA.  A brand-new problem must not gain a bogus CUDA entry
        # when its first submission is Triton.
        langs = p.setdefault("languages", {})
        if existed and not langs and p.get("attempts", 0) > 0 and p.get("status"):
            langs["cuda"] = {"status": p.get("status"), "attempts": p.get("attempts", 0),
                             "best_ms": p.get("best_ms"), "best_tier": p.get("best_tier"),
                             "last_time": p.get("last_time")}
        lp = langs.setdefault(lang, {"status": "attempted", "attempts": 0})
        p["attempts"] += 1
        p["last_time"] = sub["time"]
        lp["attempts"] = lp.get("attempts", 0) + 1
        lp["last_time"] = sub["time"]
        if res["verdict"] == "Accepted":
            lp["status"] = "solved"
            if sub["runtime_ms"] is not None and (lp.get("best_ms") is None or sub["runtime_ms"] < lp["best_ms"]):
                lp["best_ms"] = sub["runtime_ms"]
            if sub["tier"] and TIER_RANK.get(sub["tier"], -1) > TIER_RANK.get(lp.get("best_tier"), -1):
                lp["best_tier"] = sub["tier"]
        if any(v.get("status") == "solved" for v in langs.values()):
            p["status"] = "solved"
        # Keep the historical top-level best_ms/best_tier CUDA-only; the UI can
        # read languages.<lang> for the other tracks.
        cuda = langs.get("cuda")
        if cuda:
            p["best_ms"] = cuda.get("best_ms")
            p["best_tier"] = cuda.get("best_tier")
        WORKSPACE.mkdir(parents=True, exist_ok=True)
        (WORKSPACE / "progress.json").write_text(json.dumps(prog, indent=2))
        return {k: v for k, v in sub.items() if k != "code"}


# ----------------------------------------------------------------------------
# One function: "how do I get a test binary"
# ----------------------------------------------------------------------------
def get_test_binary(problem: Problem, lang: str, code: str, tests: list[dict] | None) -> dict:
    """kernel problems: generate a driver from meta.json.  program/design problems: compile the
    hand-written <lang>/test.cu (like a puzzle's test.cu: harness.cuh, user code, tests, pz::run_all)."""
    L = LANGUAGES[lang]
    if problem.kind == "kernel":
        tests = tests if tests is not None else spec.resolved_tests(problem)
        has_oracle = any(t["oracle"] == "gpu" for t in tests)
        # The GPU oracle is always the CUDA reference solution, whichever language
        # is being judged: it is the one official expected output.
        oracle_src = (problem.dir / "cuda" / "solution.cu").read_text() if has_oracle else None
        main_src = L["gen_driver"](problem, tests, has_oracle)
        return L["build"](problem, code, "driver.cu", main_src, oracle_src, tests=tests)
    tf = problem.dir / lang / "test.cu"
    if not tf.exists():
        return {"ok": False, "log": f"internal: {tf.name} missing for a {problem.kind} problem", "diagnostics": [],
                "artifact": None, "cached": False}
    return L["build"](problem, code, "test.cu", tf.read_text(), None, [problem.dir / lang])


# ----------------------------------------------------------------------------
# Reference / approach timings (cached by GPU + source hash)
# ----------------------------------------------------------------------------
def _perf_key(problem: Problem, lang: str, source: str) -> str:
    extra = ""
    if problem.kind != "kernel":
        extra = (problem.dir / lang / "test.cu").read_text() if (problem.dir / lang / "test.cu").exists() else ""
    if lang == "cuda":
        # Keep the historical CUDA key exactly: the A1.3 `languages` triage
        # block is not part of the CUDA code, and appending an empty stamp
        # invalidated every warm CUDA timing.
        meta = {k: v for k, v in problem.meta.items() if k != "languages"}
        return runner._hash(source, json.dumps(meta, sort_keys=True), problem.reference_h(),
                            (runner.CHECKER / "harness.cuh").read_text(), runner.ARCH, extra)
    stamp = LANGUAGES[lang].get("perf_stamp")
    return runner._hash(source, json.dumps(problem.meta, sort_keys=True), problem.reference_h(),
                        (runner.CHECKER / "harness.cuh").read_text(), runner.ARCH, extra,
                        stamp() if callable(stamp) else "")


def _load_perf() -> dict:
    try:
        return json.loads(PERF_FILE.read_text())
    except Exception:
        return {}


def store_perf(problem: Problem, lang: str, fname: str, benches: list[dict]) -> dict:
    source = (problem.dir / lang / fname).read_text()
    entry = {"key": _perf_key(problem, lang, source), "benches": benches,
             "ms": _geomean([b["ms"] for b in benches]), "at": time.time()}
    with _perf_lock:
        cache = _load_perf()
        cache.setdefault(f"{problem.slug}|{lang}|{gpu_name()}", {})[fname] = entry
        runner.BUILD.mkdir(exist_ok=True)
        PERF_FILE.write_text(json.dumps(cache, indent=1))
    return entry


def cached_perf(problem: Problem, lang: str, fname: str) -> dict | None:
    f = problem.dir / lang / fname
    if not f.exists():
        return None
    ent = _load_perf().get(f"{problem.slug}|{lang}|{gpu_name()}", {}).get(fname)
    if ent and ent.get("key") == _perf_key(problem, lang, f.read_text()):
        return ent
    return None


def approach_perf(problem: Problem, lang: str, fname: str, force: bool = False) -> dict | None:
    """Timings of an approach file on this GPU (compile + run all tests; caller holds the GPU lock)."""
    if not force:
        ent = cached_perf(problem, lang, fname)
        if ent:
            return ent
    f = problem.dir / lang / fname
    if not f.exists():
        return None
    b = get_test_binary(problem, lang, f.read_text(), None)
    if not b["ok"]:
        return None
    raw, rc, to = LANGUAGES[lang]["run"](b["artifact"], [], max(problem.timeout_for(lang), 60))
    run = runner.parse_harness_output(raw)
    if not run["done"] or not all(t.get("passed") for t in run["tests"]):
        return None
    benches = [{k: p.get(k) for k in ("name", "ms", "gbps", "gflops")} for p in run["perf"]]
    if not benches:
        return None
    return store_perf(problem, lang, fname, benches)


def compare_perf(user: list[dict], ref: dict | None) -> dict:
    """Per-bench rows with ratio/tier plus overall geomean ratio and tier."""
    rows, ratios = [], []
    refmap = {b["name"]: b for b in (ref or {}).get("benches", [])}
    for p in user:
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not isinstance(p.get("ms"), (int, float)):
            continue
        row = {k: p.get(k) for k in ("name", "ms", "gbps", "gflops")}
        r = refmap.get(p["name"])
        if r:
            ratio = p["ms"] / max(r["ms"], 1e-9)
            row.update({"ref_ms": r["ms"], "ratio": ratio, "tier": runner.perf_tier(ratio)[1]})
            ratios.append(ratio)
        rows.append(row)
    out = {"perf": rows, "runtime_ms": _geomean([p["ms"] for p in user]) if user else None}
    if ratios:
        ratio = _geomean(ratios)
        out.update({"ratio_ref": ratio, "tier": runner.perf_tier(ratio)[1], "ref_ms": ref.get("ms")})
    return out



# ----------------------------------------------------------------------------
# Resource limits (program / design problems, plan section 11.3)
# ----------------------------------------------------------------------------
UNITS = {"KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30}
LIMIT_FIELDS = ("device_bytes_peak", "allocations", "pinned_host_bytes", "h2d_bytes", "d2h_bytes", "d2d_bytes",
                "memcpy_calls")


def _fmt_val(name: str, v: float) -> str:
    if name.endswith("bytes") or name.endswith("bytes_peak"):
        for u, d in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
            if abs(v) >= d:
                return f"{v / d:.2f} {u} ({v:,.0f} bytes)"
        return f"{v:.0f} bytes"
    return f"{v:.0f}"


def eval_limits(problem: Problem, ev: dict) -> dict:
    """meta.limits expressions evaluated with the test's exposed vars + KB/MB/GB -> {name: number}."""
    env = dict(UNITS)
    env.update(ev.get("vars") or {})
    out = {}
    for name, expr in (problem.meta.get("limits") or {}).items():
        try:
            out[name] = float(spec.eval_expr(expr, env, real=True))
        except spec.SpecError:
            continue   # a name this test does not expose: the limit does not apply to it
    return out


def resource_verdict(problem: Problem, res: dict, run: dict) -> None:
    """Fills res['resources'] (the most demanding test, with its limits) and, if a limit is broken or memory
    leaks, the verdict.  Precedence: Resource Limit Exceeded > Memory Leak (both after Wrong Answer / TLE)."""
    evs = run.get("resources_all") or []
    if not evs:
        return
    violation = leak = None
    for ev in evs:
        lim = eval_limits(problem, ev)
        ev["limits"] = dict(lim, leaked_bytes=0)
        for name, limit in lim.items():
            if name == "leaked_bytes" or name not in ev:
                continue
            if ev[name] > limit + 1e-9 and violation is None:
                violation = (ev, name, ev[name], limit)
        if ev.get("leaked_bytes", 0) > 0 and leak is None:
            leak = ev
    # card: the violating / leaking test, else the one that moves the most data
    pick = (violation[0] if violation else leak) or max(evs, key=lambda e: e.get("device_bytes_peak", 0) + e.get("h2d_bytes", 0) + e.get("d2h_bytes", 0))
    pick = {k: v for k, v in pick.items() if k != "vars"}
    res["resources"] = pick
    if violation:
        ev, name, val, limit = violation
        res.update({"verdict": "Resource Limit Exceeded",
                    "message": f"Resource Limit Exceeded on test '{ev['test']}': {name} = {_fmt_val(name, val)}, "
                               f"but at most {_fmt_val(name, limit)} is allowed ({problem.meta['limits'][name]})."})
    elif leak:
        res.update({"verdict": "Memory Leak",
                    "message": f"Memory Leak on test '{leak['test']}': {_fmt_val('bytes', leak['leaked_bytes'])} of device memory "
                               + (f"were still allocated after the last call returned (your destroy function must free everything the object owns, "
                                  f"also blocks it still holds when it is destroyed)." if problem.kind == "design" else
                                  f"were still allocated after solve() returned. Every cudaMalloc needs a matching cudaFree "
                                  f"before you return (static buffers count as leaks in Program problems).")})

# ----------------------------------------------------------------------------
# The judge
# ----------------------------------------------------------------------------
def _fail_text(t: dict) -> str:
    for c in t.get("checks", []):
        if not c.get("passed"):
            return f"{c.get('label', '')}: {c.get('message', '')}".strip(": ")
    return ""


def _test_ok(t: dict) -> bool:
    """Recompute a test's result from its checks (never trust the event boolean)."""
    checks = t.get("checks")
    if not isinstance(checks, list) or not checks:
        return False
    for c in checks:
        if not isinstance(c, dict) or c.get("passed") is not True:
            return False
    return True


def _merge_plan(run: dict, expected_names: list[str]) -> list[dict]:
    """Use the trusted expected test list, not the child's own plan."""
    by = {}
    for t in run.get("tests", []):
        if not isinstance(t, dict) or not isinstance(t.get("name"), str):
            raise ValueError("malformed test event: no name")
        checks = t.get("checks")
        if not isinstance(checks, list) or not all(
                isinstance(c, dict) and isinstance(c.get("label"), str) and isinstance(c.get("passed"), bool)
                for c in checks):
            raise ValueError(f"malformed checks in test {t['name']!r}")
        if t["name"] in by:
            raise ValueError(f"duplicate test event {t['name']!r}")
        by[t["name"]] = t
    extra = set(by) - set(expected_names)
    if extra:
        raise ValueError("unexpected test event(s): " + ", ".join(sorted(extra)))
    tests = []
    for name in expected_names:
        t = by.get(name)
        if t is None:
            t = {"name": name, "passed": False, "not_run": True, "checks": [], "shows": [], "info": [],
                 "params": [], "heavy": False, "example": False}
        else:
            t["passed"] = _test_ok(t)
        tests.append(t)
    return tests


def judge(problem: Problem, lang: str, code: str, mode: str = "submit", custom_tests: list | None = None,
          sanitize: bool = True) -> dict:
    """mode: 'run' (examples or custom tests; no sanitizers, no perf) | 'submit' (everything).
    Caller holds GPU_LOCK.  Returns the result dict consumed by the UI / CLI."""
    t0 = time.time()
    if lang != "cuda" and problem.kind != "kernel":
        raise spec.SpecError(f"{problem.kind} problems support CUDA only; "
                             f"{lang} is available for kernel problems")
    L = LANGUAGES[lang]
    res: dict = {"slug": problem.slug, "language": lang, "mode": mode, "verdict": None, "message": "",
                 "passed": 0, "total": 0, "compile": {"ok": True, "log": "", "diagnostics": []}, "rules": [],
                 "tests": [], "failing": None, "stdout": "", "fatal": None, "sanitizer": [], "warnings": [],
                 "perf": [], "runtime_ms": None, "tier": None, "resources": None, "device": None, "memory": None}
    # 1a. Python syntax (Triton): report it before the AST rules, which cannot
    # analyse an unparsable file.
    pre = L.get("precheck")
    if pre is not None:
        pc = pre(code)
        if not pc["ok"]:
            res.update({"verdict": "Compile Error", "message": pc["log"].splitlines()[0] if pc["log"] else "syntax error",
                        "compile": {"ok": False, "log": pc["log"], "diagnostics": pc["diagnostics"]}})
            res["elapsed"] = round(time.time() - t0, 2)
            return res
    # 1b. static rules
    res["rules"] = L["rules"](problem, code)
    bad = [r for r in res["rules"] if not r["ok"]]
    if bad:
        msg = "\n".join(r.get("message", r["desc"]) for r in bad)
        res.update({"verdict": "Compile Error", "message": msg, "compile": {"ok": False, "log": msg, "diagnostics": []}})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    # 2. tests + build
    tests = None
    if custom_tests is not None:
        if problem.kind != "kernel":
            raise spec.SpecError("custom tests are only supported for kernel problems")
        tests = spec.custom_tests_to_tests(problem, custom_tests)
    b = get_test_binary(problem, lang, code, tests)
    res["compile"] = {"ok": b["ok"], "log": b["log"], "diagnostics": b["diagnostics"], "cached": b.get("cached")}
    if not b["ok"]:
        res.update({"verdict": "Compile Error", "message": b["log"].splitlines()[0] if b["log"] else "compile failed"})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    art = b["artifact"]
    # The trusted expected test list.  It comes from the resolved meta/custom
    # tests, never from the child's plan.
    expected = tests if tests is not None else problem.tests
    if mode == "run" and custom_tests is None:
        expected = [t for t in expected if t.get("example")]
    expected_names = [t.get("name", f"Test {i + 1}") for i, t in enumerate(expected)]
    # 3. run
    args = ["--examples", "--no-perf"] if mode == "run" and custom_tests is None else (
        ["--no-perf"] if mode == "run" else ["--stop-on-fail"])
    timeout = problem.timeout_for(lang)
    raw, rc, timed_out = L["run"](art, args, timeout)
    run = runner.parse_harness_output(raw)
    ce = run.get("compile_error")
    if ce:
        res.update({"verdict": "Compile Error", "message": ce.get("message", "compile error"),
                    "compile": {"ok": False, "log": ce.get("log", ce.get("message", "")),
                                "diagnostics": ce.get("diagnostics", []), "kind": ce.get("kind")}})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    res.update({"stdout": run["stdout"], "device": run["device"], "resources": run.get("resources"),
                "fatal": run["fatal"]})
    if run.get("malformed"):
        res.update({"verdict": "Runtime Error", "total": len(expected_names),
                    "message": "The program printed a malformed event: " + "; ".join(run["malformed"][:3])})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    plan_names = [p.get("name") for p in run.get("plan", []) if isinstance(p, dict)]
    if plan_names != expected_names:
        res.update({"verdict": "Runtime Error", "total": len(expected_names),
                    "message": f"The test plan was {plan_names or 'empty'} but the problem has {len(expected_names)} "
                               f"test(s) {expected_names}. A submission cannot skip tests."})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    try:
        res["tests"] = _merge_plan(run, expected_names)
    except ValueError as e:
        res.update({"verdict": "Runtime Error", "total": len(expected_names),
                    "message": "Malformed test result: " + str(e)})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    res["total"] = len(expected_names)
    res["passed"] = sum(1 for t in res["tests"] if _test_ok(t))
    failed = next((t for t in res["tests"] if not _test_ok(t) and not t.get("not_run")), None)
    missing = [t for t in res["tests"] if t.get("not_run")]
    runtime_fail = any(not c.get("passed") and c.get("label") == "runtime" for t in res["tests"] for c in t.get("checks", []))
    # Partial memory card (Triton has no sanitizer): guard-zone checks have kind="memory".
    def is_guard(c):
        return c.get("kind") == "memory" or (lang == "triton" and str(c.get("label", "")).endswith(" bounds"))
    mem = [c for t in res["tests"] for c in t.get("checks", []) if is_guard(c)]
    if mem:
        damaged = [{"test": t["name"], "message": c.get("message", "")}
                   for t in res["tests"] for c in t.get("checks", []) if is_guard(c) and not c.get("passed")]
        res["memory"] = {"title": "Memory check (partial)", "clean": not damaged,
                         "summary": ("no damage found in the guard zones" if not damaged else
                                     f"{len(damaged)} guard zone(s) damaged"),
                         "checked": [
                             "writes just before or after each output/inout buffer (4 MiB 0xA5 zones)",
                             "writes far outside every buffer, when they end in an illegal-address error",
                         ],
                         "not_checked": [
                             "out-of-bounds reads",
                             "the contents of input buffers (a kernel that modifies an input is not detected)",
                             "writes just outside an input buffer (its guard zone is not checked)",
                             "small overruns inside an allocator block",
                             "data races: a race shows up only as a wrong answer",
                         ],
                         "damaged": damaged}

    if timed_out:
        res.update({"verdict": "Time Limit Exceeded", "fatal": None,
                    "message": f"The run did not finish within {timeout:g}s. A kernel probably never finishes "
                               f"(infinite loop, or a __syncthreads() not every thread reaches), or the solution is far too slow."})
        res["failing"] = missing[0] if missing else None
    elif run["fatal"] or runtime_fail:
        msg = run["fatal"] or (_fail_text(failed) if failed else "") or f"The program crashed (exit code {rc})."
        res.update({"verdict": "Runtime Error", "message": msg, "failing": failed})
        if not run["fatal"] and not failed:
            res["fatal"] = msg
    elif failed is not None:
        res.update({"verdict": "Wrong Answer", "failing": failed,
                    "message": f"Wrong Answer on test {res['tests'].index(failed) + 1}: {failed['name']}. {_fail_text(failed)}"})
    elif missing:
        res.update({"verdict": "Runtime Error", "failing": missing[0],
                    "message": f"The run reported {res['total'] - len(missing)} of {res['total']} tests; "
                               f"{len(missing)} test(s) have no result (the program stopped early)."})
    elif not res["total"]:
        res.update({"verdict": "Runtime Error", "message": "This problem resolved to zero tests."})
    elif not run["done"] and not run["stopped"]:
        res.update({"verdict": "Runtime Error",
                    "message": f"The program did not finish (exit code {rc})."})
    elif mode == "run":
        if run.get("resources_all"):
            resource_verdict(problem, res, run)
            res["verdict"] = None
            res["message"] = ""
        res.update({"verdict": "Passed", "message": f"All {res['total']} cases match the expected output."})
        res["elapsed"] = round(time.time() - t0, 2)
        return res
    if res["verdict"]:
        res["elapsed"] = round(time.time() - t0, 2)
        return res

    # 3b. resource limits / leaks (after correctness, before the sanitizers)
    if run.get("resources_all"):
        resource_verdict(problem, res, run)
        if res["verdict"]:
            res["elapsed"] = round(time.time() - t0, 2)
            return res
    # 4. sanitizers (submit only; non-heavy tests).  A language with no
    # sanitizers (Triton) must not invent one: res["sanitizer"] stays [].
    if sanitize and L.get("sanitizers"):
        tools = ["memcheck"]
        if "racecheck" in problem.sanitizers or L.get("uses_shared_memory", lambda c: False)(code):
            tools.append("racecheck")
        for tool in tools:
            s = L["sanitize"](problem, art, tool)
            res["sanitizer"].append(s)
        for s in res["sanitizer"]:
            if s["clean"]:
                continue
            if s["summary"].startswith("timed out"):
                if s["tool"] == "racecheck" and re.search(r"hazard detected", s["report"]):
                    # racecheck did not finish, but it had already found real hazards: that is a verdict
                    s["summary"] = "hazards found (racecheck then timed out: there are very many)"
                    continue
                if s["tool"] == "racecheck":
                    res["warnings"].append("racecheck timed out; it is reported as a warning, not a verdict. " + s["report"][:300])
                    s["clean"] = True
                    s["timed_out"] = True
                    continue
                res.update({"verdict": "Time Limit Exceeded", "message": f"{s['tool']} {s['summary']}"})
                break
        if not res["verdict"]:
            mc = next((s for s in res["sanitizer"] if s["tool"] == "memcheck" and not s["clean"]), None)
            rc_ = next((s for s in res["sanitizer"] if s["tool"] == "racecheck" and not s["clean"]), None)
            if mc:
                res.update({"verdict": "Memory Error",
                            "message": "Your outputs are correct, but compute-sanitizer memcheck found memory errors "
                                       f"({mc['summary']}). See the report below."})
            elif rc_:
                res.update({"verdict": "Race Detected",
                            "message": "Your outputs are correct, but compute-sanitizer racecheck found shared-memory "
                                       f"hazards ({rc_['summary']}). A race can pass the tests by luck and fail elsewhere."})
    if res["verdict"]:
        res["elapsed"] = round(time.time() - t0, 2)
        return res

    # 5. perf + Accepted.  `perf_for("cuda")` is always true (CUDA keeps
    # ranking Easy problems with a bench), so `ranked` uses problem.perf for CUDA.
    user_perf = [p for p in run["perf"]]
    compute_perf = problem.perf_for(lang)
    bench_names = [t["name"] for t in expected if t.get("bench")]
    # Program/design problems may be "perf": true but have no bench rows (they
    # are timed end to end); only a problem with benchmarks can be ranked.
    ranked = (problem.perf if lang == "cuda" else compute_perf) and bool(bench_names)
    if mode == "submit" and ranked:
        got = {p.get("name"): p for p in user_perf}
        bad = [n for n in bench_names if n not in got]
        bad += [n for n, p in got.items()
                if not isinstance(p.get("ms"), (int, float)) or not math.isfinite(float(p["ms"])) or p["ms"] <= 0]
        if bad:
            res.update({"verdict": "Runtime Error",
                        "message": "This problem is ranked: every benchmark must run and report a finite "
                                   "positive time; missing/invalid: " + (", ".join(bad) or "all benchmarks")})
            res["elapsed"] = round(time.time() - t0, 2)
            return res
    res["verdict"] = "Accepted"
    res["message"] = f"All {res['total']} testcases passed."
    if user_perf:
        ext = LANGUAGES[lang]["ext"]
        ref = approach_perf(problem, lang, f"solution.{ext}") if compute_perf else None
        if ref is not None:
            res.update(compare_perf(user_perf, ref))
            naive_file = problem.dir / lang / f"naive.{ext}"
            naive = approach_perf(problem, lang, f"naive.{ext}") if naive_file.exists() else None
            if naive and naive.get("ms") and res["runtime_ms"]:
                res["naive_ms"] = naive["ms"]
                res["speedup_vs_naive"] = naive["ms"] / res["runtime_ms"]
            if ref.get("ms"):
                res["ref_ms"] = ref["ms"]
            res["perf_tier_rank"] = TIER_RANK.get(res.get("tier"), None)
        else:
            res.update(compare_perf(user_perf, None))
        if ranked and res.get("tier") is None:
            res.setdefault("warnings", []).append("reference timing unavailable, tier not computed")
    res["elapsed"] = round(time.time() - t0, 2)
    return res


def run_problem(problem: Problem, lang: str, code: str, custom_tests=None) -> dict:
    with GPU_LOCK:
        return judge(problem, lang, code, "run", custom_tests)


def submit_problem(problem: Problem, lang: str, code: str, record: bool = True) -> dict:
    with GPU_LOCK:
        res = judge(problem, lang, code, "submit")
    if record:
        res["submission"] = record_submission(problem, lang, code, res)
    return res


def benchmark_problem(problem: Problem, lang: str) -> dict:
    """Measure every approach on this GPU (no submission recorded)."""
    out = {}
    with GPU_LOCK:
        for fname in problem.approaches(lang):
            ent = approach_perf(problem, lang, fname, force=True)
            out[fname] = ent
    return approach_timings(problem, lang)


def approach_timings(problem: Problem, lang: str) -> dict:
    """{fname: {ms, benches, tier, ratio_ref}} for cached approach timings (tier relative to solution.cu)."""
    sol = cached_perf(problem, lang, f"solution.{LANGUAGES[lang]['ext']}")
    out = {}
    for fname in problem.approaches(lang):
        ent = cached_perf(problem, lang, fname)
        if not ent:
            continue
        d = {"ms": ent["ms"], "benches": ent["benches"]}
        if sol and sol.get("ms") and ent.get("ms"):
            cmp_ = compare_perf(ent["benches"], sol)
            d.update({"tier": cmp_.get("tier"), "ratio_ref": cmp_.get("ratio_ref")})
        out[fname] = d
    return out


# ----------------------------------------------------------------------------
# verify (maintainers)
# ----------------------------------------------------------------------------
def _check_docs(problem: Problem, errs: list[str], warns: list[str]):
    d = problem.dir
    desc = (d / "description.md").read_text() if (d / "description.md").exists() else None
    ed = (d / "editorial.md").read_text() if (d / "editorial.md").exists() else None
    if desc is None:
        errs.append("description.md missing")
    else:
        heads = ("## Implementation requirements", "## Constraints") if problem.kind == "kernel" else \
                ("## API", "## Requirements", "### Functional", "### Non-functional", "## Example", "## Constraints")
        for h in heads:
            if h not in desc:
                errs.append(f"description.md: missing heading {h!r}")
        if problem.kind == "kernel" and re.search(r"^#{1,3}\s*Examples?\b", desc, re.M):
            warns.append("description.md should not contain examples (the UI renders them from meta)")
        # constraints: "lo <= NAME <= hi" lines vs the largest test value
        sec = desc.split("## Constraints", 1)[-1]
        sizes: dict[str, float] = {}
        for t in problem.tests:
            for k, v in (t.get("scalars") or {}).items():
                sizes[k] = max(sizes.get(k, v), v)
        for m in re.finditer(r"(?:[-\d.,]+\s*≤\s*)?\b([A-Za-z_]\w*)\s*≤\s*([\d][\d,\.]*)(?:\s*[×x*]\s*([\d][\d,\.]*))?", sec):
            name, hi = m.group(1), m.group(2).replace(",", "")
            try:
                hi_v = float(hi) * (float(m.group(3).replace(",", "")) if m.group(3) else 1)
            except ValueError:
                continue
            if name in sizes and sizes[name] > hi_v:
                errs.append(f"constraint {name} ≤ {m.group(2)} violated by a test (max {sizes[name]})")
    if ed is None:
        errs.append("editorial.md missing")
    else:
        eheads = ("## Overview", "## Common mistakes") if problem.kind == "kernel" else \
                 ("## Overview", "## Clarifying the requirements", "## Design 1", "## Design 2", "## Resource & performance analysis",
                  "## Trade-offs and alternatives", "## Common mistakes")
        for h in eheads:
            if h not in ed:
                errs.append(f"editorial.md: missing heading {h!r}")
        if problem.kind == "kernel" and not re.search(r"^#{2,3}\s*Complexity", ed, re.M):
            errs.append("editorial.md: missing a Complexity section")
        if problem.perf and "```perf-table" not in ed:
            errs.append("editorial.md: perf problems need a ```perf-table fence")
        if "## Going further" not in ed:
            warns.append("editorial.md: missing '## Going further'")
        for m in re.finditer(r"```include\s+([^\s`]+)", ed):
            if not (d / m.group(1)).is_file():
                errs.append(f"editorial.md: include fence references missing file {m.group(1)}")


def verify_problem(problem: Problem, ctx: dict, lang: str = "cuda") -> dict:
    """Full maintainer verification of one problem.  Returns {ok, line, details[], warnings[]}."""
    t0 = time.time()
    details: list[str] = []
    errs, warns = spec.validate(problem, ctx["tags"], ctx["puzzles"], ctx["slugs"])
    _check_docs(problem, errs, warns)
    ext = LANGUAGES[lang]["ext"]
    d = problem.dir / lang
    if not list(d.glob("starter.*")):
        errs.append(f"{lang}/starter.* missing")
    if not (d / f"solution.{ext}").exists():
        errs.append(f"{lang}/solution.{ext} missing")
    has_bench = any(t.get("bench") for t in problem.tests)
    ranked = (problem.perf if lang == "cuda" else problem.perf_for(lang)) and has_bench
    need_gold = ranked
    if need_gold and not (d / f"naive.{ext}").exists():
        errs.append(f"{lang}/naive.{ext} required (perf problem)")
    if problem.kind != "kernel" and lang != "cuda":
        errs.append(f"{lang} supports kernel problems only")
    if errs:
        return {"ok": False, "line": f"BAD {problem.id:03d} {problem.slug}  {problem.difficulty}  invalid: {errs[0]}",
                "details": errs, "warnings": warns}
    sol_code = (d / f"solution.{ext}").read_text()
    sol_txt = naive_txt = ""
    ok = True
    with GPU_LOCK:
        # (a) reference self-test (+ GPU-oracle agreement on CUDA)
        b = get_test_binary(problem, lang, sol_code, None)
        if not b["ok"]:
            ok = False
            details.append(f"solution.{ext} does not compile (also as the oracle namespace?):\n" + b["log"][:1500])
        elif problem.kind == "kernel" and lang != "cuda":
            st = LANGUAGES[lang].get("selftest")
            sr = st(problem, b["artifact"]) if st else {"ok": True, "checks": [], "log": "no selftest"}
            n_self = len(sr.get("checks", []))
            n_ex = sum(1 for t in problem.tests if t.get("example") and t.get("expect"))
            if not sr.get("ok"):
                ok = False
                details.append("reference self-test: " + (sr.get("log") or "failed"))
            elif n_self == 0 and n_ex:
                ok = False
                details.append("no example self-test checks were produced")
            shutil.rmtree(b["artifact"].get("user_dir", ""), ignore_errors=True)
        elif problem.kind == "kernel":
            raw, rc, to = LANGUAGES[lang]["run"](b["artifact"], ["--selftest", "--cross-oracle", "--no-perf"], 120)
            st = runner.parse_harness_output(raw)
            n_self = 0
            for t in st["tests"]:
                for c in t.get("checks", []):
                    if c["label"].startswith("reference self-test"):
                        n_self += 1
                    if not c.get("passed"):
                        ok = False
                        details.append(f"self-test/oracle: test {t['name']!r}: {c['label']}: {c['message']}")
            n_ex = sum(1 for t in problem.tests if t.get("example") and t.get("expect"))
            if not st["done"]:
                ok = False
                details.append("self-test run did not finish: " + (st["fatal"] or "crash"))
            elif n_self == 0 and n_ex:
                ok = False
                details.append("no example self-test checks were produced")
        else:
            raw, rc, to = LANGUAGES[lang]["run"](b["artifact"], ["--examples", "--no-perf"], 120)
            st = runner.parse_harness_output(raw)
            nex = len(st["plan"])
            if nex < 2:
                ok = False
                details.append(f"test.cu registers {nex} example tests (need >= 2)")
            if not st["done"] or not all(t.get("passed") for t in st["tests"]):
                ok = False
                details.append("example tests do not pass with solution.cu: " + (st["fatal"] or ""))
            meta_ex = [t["name"] for t in problem.tests if t.get("example")]
            if meta_ex != [p["name"] for p in st["plan"]]:
                ok = False
                details.append(f"meta.json example names {meta_ex} != test.cu example names {[p['name'] for p in st['plan']]}")
        # (b) solution: Accepted + gold (when this language ranks perf)
        if ok:
            if ranked:
                approach_perf(problem, lang, f"solution.{ext}", force=True)
            r = judge(problem, lang, sol_code, "submit")
            if r["verdict"] != "Accepted":
                ok = False
                details.append(f"solution.{ext}: {r['verdict']}: {r['message']}")
                details.extend(_san_lines(r))
            else:
                if ranked and (r.get("tier") is None or r["tier"] != "gold"):
                    ok = False
                    details.append(f"solution.{ext}: tier {r.get('tier')} (ratio {r.get('ratio_ref')}) is not gold"
                                   if r.get("tier") else
                                   f"solution.{ext}: ranked problem but no tier was produced")
                sol_txt = f"sol={r['runtime_ms']:.3f}ms {r.get('tier') or ''}".strip() if r.get("runtime_ms") else "sol=ok"
                if need_gold and not r.get("perf"):
                    ok = False
                    details.append("perf problem but no benchmark ran")
        # (c) starter: compiles, not Accepted
        if ok:
            r = judge(problem, lang, starter_code(problem, lang), "submit", sanitize=False)
            if r["verdict"] == "Compile Error":
                ok = False
                details.append("starter does not compile:\n" + r["message"])
            elif r["verdict"] == "Accepted":
                ok = False
                details.append(f"starter.{ext} is Accepted (it must not solve the problem)")
        # (d) naive
        nv = d / f"naive.{ext}"
        if ok and nv.exists():
            r = judge(problem, lang, nv.read_text(), "submit")
            if r["verdict"] != "Accepted":
                ok = False
                details.append(f"naive.{ext}: {r['verdict']}: {r['message']}")
                details.extend(_san_lines(r))
            else:
                if r.get("perf"):
                    store_perf(problem, lang, f"naive.{ext}", [{k: p.get(k) for k in ("name", "ms", "gbps", "gflops")} for p in r["perf"]])
                tier = r.get("tier")
                naive_txt = f"  naive={r['runtime_ms']:.3f}ms({tier})" if r.get("runtime_ms") else "  naive=ok"
                if need_gold and (tier is None or TIER_RANK[tier] >= TIER_RANK["gold"]):
                    ok = False
                    details.append(f"naive.{ext}: tier {tier} is not strictly lower than gold "
                                   f"(ratio {r.get('ratio_ref')}). Make the naive version slower or the bench more discriminating.")
        # (e) alternatives
        alts = sorted(p.name for p in d.glob("alt_*"))
        for a in alts:
            if not ok:
                break
            r = judge(problem, lang, (d / a).read_text(), "submit")
            if r["verdict"] != "Accepted":
                ok = False
                details.append(f"{a}: {r['verdict']}: {r['message']}")
                details.extend(_san_lines(r))
            else:
                if r.get("perf"):
                    store_perf(problem, lang, a, [{k: p.get(k) for k in ("name", "ms", "gbps", "gflops")} for p in r["perf"]])
                naive_txt += f"  {a.rsplit('.', 1)[0]}={r['runtime_ms']:.3f}ms({r.get('tier')})" if r.get("runtime_ms") else f"  {a.rsplit('.', 1)[0]}=ok"
    el = time.time() - t0
    if el > 90:
        warns.append(f"verify took {el:.0f}s (> 90 s budget)")
    prefix = f"{lang}: " if lang != "cuda" else ""
    line = f"{'OK ' if ok else 'BAD'} {problem.id:03d} {problem.slug}  {problem.difficulty}  {prefix}{sol_txt}{naive_txt}  {el:.1f}s"
    return {"ok": ok, "line": line, "details": details, "warnings": warns}


def _san_lines(r: dict) -> list[str]:
    out = []
    for s in r.get("sanitizer", []):
        if not s["clean"]:
            out.append(f"  {s['tool']}: {s['summary']}\n" + "\n".join("    " + l for l in s["report"].splitlines()[:12]))
    f = r.get("failing")
    if f:
        out.append("  failing test: " + f["name"])
    return out


def verify_global() -> tuple[list[str], list[str]]:
    errs, warns = [], []
    probs = spec.list_problems()
    ids = [p.id for p in probs]
    if len(ids) != len(set(ids)):
        errs.append("duplicate problem ids")
    slugs = {p.slug for p in probs}
    for p in probs:
        if p.dirname != f"{p.id:03d}-{p.slug}":
            errs.append(f"{p.dirname}: directory name does not match id/slug")
    missing = sorted(set(range(1, max(ids, default=0) + 1)) - set(ids))
    if len(ids) < 100:
        warns.append(f"{len(ids)} of 100 problems present (ids {len(missing)} gaps below the max id are expected until Phase G)")
    for lst in spec.load_lists():
        for s in lst.get("slugs", []):
            if s not in slugs:
                errs.append(f"lists.json: list {lst.get('id')!r} references unknown slug {s!r}")
    return errs, warns


def verify_context() -> dict:
    return {"tags": spec.load_tags(), "puzzles": {p["id"] for p in runner.list_puzzles()},
            "slugs": {p.slug for p in spec.list_problems()}}
