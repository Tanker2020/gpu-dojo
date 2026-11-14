#!/usr/bin/env python3
"""CUDA Puzzles command line.

  python3 pz.py serve [--port 8000] [--host 127.0.0.1]   start the web app
  python3 pz.py list [--track cuda|triton|metal]          show puzzles and your progress
  python3 pz.py check <puzzle>                            check workspace/<puzzle>.cu (or a starter copy)
  python3 pz.py check <puzzle> --file path/to/kernel.cu   check a specific file
  python3 pz.py verify [puzzle ...]                       (maintainers) solutions must solve, starters must not,
                                                          naive.cu (if present) must pass its tests with lower perf

LeetCUDA / arena track (practice problems):
  python3 pz.py arena list [--difficulty Easy] [--tag reduction]
  python3 pz.py arena run <slug|id> [--file f.cu]          examples only
  python3 pz.py arena submit <slug|id> [--file f.cu]       full judge, records a submission
  python3 pz.py arena verify [--lang cuda|triton|all] [--strict] [slug|id ...] [-v]  (maintainers)

  python3 pz.py lint-lessons [--track t] [--compile] [id ...]   (maintainers) check lessons against docs/TEACHING_GUIDE.md;
                                                          only lessons with "standard": 2 in meta.json can fail

  python3 pz.py doctor [--json]                           what this machine can run (nvcc/GPU, Triton, Metal) and why not

<puzzle> may be the full id (p03_guards) or just the number (3).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "checker"))
import runner  # noqa: E402
import system  # noqa: E402
import tracks  # noqa: E402

C = {"g": "\033[32m", "r": "\033[31m", "y": "\033[33m", "b": "\033[1m", "d": "\033[2m", "x": "\033[0m"}
if not sys.stdout.isatty():
    C = {k: "" for k in C}


def resolve(pid: str, track: str = "cuda") -> str:
    ids = [p["id"] for p in runner.list_puzzles(track)]
    if pid in ids:
        return pid
    if pid.isdigit():
        for i in ids:
            if int(i[1:3]) == int(pid):
                return i
    matches = [i for i in ids if pid in i]
    if len(matches) == 1:
        return matches[0]
    sys.exit(f"unknown puzzle '{pid}'. Try: python3 pz.py list")


MIN_PYTHON = (3, 9)


def check_python(version=None) -> bool:
    """The app needs Python 3.9 or newer. `version` is injectable for the unit test."""
    v = tuple((version or sys.version_info)[:2])
    if v < MIN_PYTHON:
        sys.stderr.write(
            "GPU Dojo needs Python %d.%d or newer (this is %d.%d). On macOS run `xcode-select --install` "
            "for Python 3.9, or install Python 3.12 from python.org.\n" % (*MIN_PYTHON, *v))
        return False
    return True


def cmd_list(a):
    track = getattr(a, "track", "cuda")
    prog = runner.load_progress(track)
    chapter = None
    if not runner.list_puzzles(track):
        print(f"No puzzles in the {track} track yet (coming soon).")
    for p in runner.list_puzzles(track):
        if p["chapter"] != chapter:
            chapter = p["chapter"]
            print(f"\n{C['b']}{chapter}{C['x']}")
        pr = prog.get(p["id"], {})
        mark = f"{C['g']}✔{C['x']}" if pr.get("solved") else (f"{C['y']}•{C['x']}" if pr else " ")
        best = f"{pr.get('best', 0):>3}/100" if pr else "       "
        print(f"  {mark} {p['id']:<22} {best}  {p['title']}")
    print()


def print_result(r: dict):
    print()
    if r["status"] == "compile_error":
        print(f"{C['r']}{C['b']}Compile error{C['x']}\n")
        print(r["compile"]["log"])
        return
    if r.get("device"):
        lang = r.get("language", "cuda")
        if lang == "cuda":
            print(f"{C['d']}{lang} on {r['device']['name']} (sm_{r['device']['cc'].replace('.', '')}){C['x']}")
        else:
            print(f"{C['d']}{lang} on {r['device']['name']}{C['x']}")
    for rule in r["rules"]:
        tag = f"{C['g']}✔{C['x']}" if rule["ok"] else f"{C['r']}✘{C['x']}"
        print(f"  {tag} rule: {rule['desc']}" + (f"  ({rule['message']})" if rule.get("message") and not rule["ok"] else ""))
    for t in r["tests"]:
        if t.get("skipped"):
            continue
        tag = f"{C['g']}PASS{C['x']}" if t.get("passed") else f"{C['r']}FAIL{C['x']}"
        print(f"  {tag} {t['name']}  {C['d']}({t['points']} pts){C['x']}")
        if t.get("not_run"):
            print(f"       {C['d']}not run{C['x']}")
        for c in t.get("checks", []):
            if not c["passed"]:
                print(f"       {C['r']}{c['label']}{C['x']}: {c['message']}")
    if r.get("fatal"):
        print(f"\n  {C['r']}{r['fatal']}{C['x']}")
    if r.get("stdout"):
        print(f"\n{C['b']}Program output{C['x']}\n{r['stdout']}")
    for s in r.get("sanitizer", []):
        tag = f"{C['g']}clean{C['x']}" if s["clean"] else f"{C['r']}{s['summary']}{C['x']}"
        print(f"  compute-sanitizer {s['tool']}: {tag}")
        if s.get("report"):
            print("\n".join("     " + l for l in s["report"].splitlines()[:40]))
    m = r.get("memory")
    if m:
        tag = f"{C['g']}clean{C['x']}" if m["clean"] else (f"{C['r']}{m['summary']}{C['x']}" if m["clean"] is False else m["summary"])
        print(f"  {m['title']}: {tag}")
        for d in m.get("damaged", []):
            print(f"       {C['r']}{d['test']}{C['x']}: {d['message']}")
        print(f"       {C['d']}checked: " + "; ".join(m["checked"]) + C["x"])
        print(f"       {C['d']}NOT checked: " + "; ".join(m["not_checked"]) + C["x"])
    for p in r.get("perf", []):
        line = f"  perf {p['name']}: {p['ms']:.4f} ms"
        if p.get("gbps"):
            line += f", {p['gbps']:.1f} GB/s"
        if p.get("gflops"):
            line += f", {p['gflops']:.1f} GFLOP/s"
        if p.get("ref_ms"):
            line += f"  (reference {p['ref_ms']:.4f} ms → {p['tier']})"
        print(line)
    s = r["score"]
    color = C["g"] if r["solved"] else C["y"]
    san = f"memory {s['memory']}/{s['memory_max']}" if "memory_max" in s else f"sanitizer {s['sanitizer']}/{s['sanitizer_max']}"
    if r.get("verdict"):
        print(f"\nVerdict: {C['b']}{r['verdict']}{C['x']}")
    print(f"\n{color}{C['b']}Score {s['total']}/100{C['x']}  tests {s['tests']}/{s['tests_max']}  "
          f"{san}" + (f"  perf {s['perf']}/{s['perf_max']}" if s["perf_max"] else "")
          + (f"  {C['r']}(halved: rule violated){C['x']}" if s.get("rules_penalty") else ""))
    print(f"{C['g']}Solved!{C['x']}" if r["solved"] else "Not solved yet.")


def require_runnable(language: str):
    try:
        system.require(language)
    except system.RunBlocked as e:
        sys.exit(f"Cannot run {language} on this machine: {e.reason}" + (f"\nFix: {e.fix}" if e.fix else "")
                 + "\nRun: python3 pz.py doctor")


def cmd_check(a):
    track = a.track
    if track != "cuda" and tracks.get_track(track)["runner"] not in runner.RUNNERS:
        sys.exit(f"The {track} runner is not built yet.")
    require_runnable(tracks.get_track(track)["language"])
    pid = resolve(a.puzzle, track)
    if a.file:
        code = Path(a.file).read_text()
    else:
        f = runner.workspace_file(pid, track)
        if not f.exists():
            runner.save_code(pid, runner.load_code(pid, track), track)
            print(f"Created {f} from the starter. Edit it and re-run.")
        code = f.read_text()
    print(f"Checking {pid} ...")
    r = runner.check(pid, code, run_sanitizers=not a.no_sanitize, track=track)
    print_result(r)
    sys.exit(0 if r["solved"] else 1)


def cmd_verify(a):
    track = a.track
    t = tracks.get_track(track)
    ids = [p["id"] for p in runner.list_puzzles(track)]
    if not ids:
        print(f"No puzzles in the {track} track yet (coming soon); nothing to verify.")
        sys.exit(0)
    if t["runner"] not in runner.RUNNERS:
        sys.exit(f"The {track} runner is not built yet; cannot verify {len(ids)} puzzle(s).")
    if track != "cuda":      # a maintainer's run: its own Triton cache, apart from the app's and from the tests'
        os.environ.setdefault("PZ_TRITON_CACHE", str(runner.BUILD / "triton-cache-verify"))
    require_runnable(t["language"])
    ids = [resolve(x, track) for x in a.puzzles] or ids
    ext = t["ext"]
    bad = 0
    for pid in ids:
        d = t["dir"] / pid
        sol = runner.check(pid, (d / f"solution.{ext}").read_text(), record=False, track=track)
        st = runner.check(pid, (d / f"starter.{ext}").read_text(), record=False, track=track)
        ok = sol["solved"] and sol["score"]["total"] >= 95 and st["compile"]["ok"] and not st["solved"]
        perf = " ".join(f"{p['name']}={p['ms']:.3f}ms" + (f"({p['ratio']:.2f}x {p['tier']})" if track != "cuda" and "ratio" in p else "") for p in sol.get("perf", []))
        naive_txt = ""
        nv_file = d / f"naive.{ext}"
        if nv_file.exists():
            # Perf puzzles: the naive kernel must be correct (compile + every test) but score strictly less perf.
            nv = runner.check(pid, nv_file.read_text(), record=False, track=track)
            nv_pass = nv["compile"]["ok"] and bool(nv.get("tests")) and all(t_.get("passed") for t_ in nv["tests"]) \
                and not nv.get("fatal")
            nv_perf, sol_perf = nv.get("score", {}).get("perf", 0), sol["score"]["perf"]
            nv_ok = nv_pass and nv_perf < sol_perf
            ok = ok and nv_ok
            tiers = ",".join(p.get("tier", "?") for p in nv.get("perf", [])) or "-"
            ratios = ",".join(f"{p['ratio']:.2f}x" for p in nv.get("perf", []) if "ratio" in p) or "-"
            naive_txt = (f" | naive={'ok' if nv_ok else 'BAD'} perf={nv_perf}/{sol_perf} tier={tiers} ratio={ratios}"
                         f"{'' if nv_pass else ' (tests/compile FAILED)'}")
        bad += not ok
        extra = f" starter-verdict={st.get('verdict')}" if track != "cuda" else ""
        print(f"{'OK ' if ok else 'BAD'} {pid:<24} solution={sol['score']['total']:>3} solved={sol['solved']!s:<5} "
              f"starter={st['score']['total']:>3} compiles={st['compile']['ok']!s:<5} {sol['elapsed']:>5.1f}s {perf}{naive_txt}{extra}")
        if not ok and a.verbose:
            print_result(sol)
    sys.exit(1 if bad else 0)


def _triton_triage(problem):
    """Classify a problem for `arena verify --lang triton`.

    Returns (action, why): 'skip' for triage none (with the reason), 'missing'
    for a full/adapted problem that has no Triton files yet, 'verify' otherwise.
    """
    cfg = (problem.meta.get("languages") or {}).get("triton")
    d = problem.dir / "triton"
    files = bool(list(d.glob("starter.*"))) or (d / "solution.py").exists()
    if cfg is None:
        return ("skip", "Triton not triaged yet") if not files else ("verify", "")
    st = problem.language_status("triton")
    if st["status"] == "none":
        return "skip", st["reason"] or "(no reason)"
    if not files:
        return "missing", "no triton files yet (A2)"
    return "verify", ""


def _verify_summary(counts: dict) -> str:
    return (f"Summary: OK {counts['OK']}  BAD {counts['BAD']}  "
            f"SKIP {counts['SKIP']}  MISSING {counts['MISSING']}")


def cmd_arena_verify(a, C):
    """`pz.py arena verify [--lang cuda|triton|all] [--strict] [problems...]`."""
    from arena_engine import judge, spec
    langs = ["cuda", "triton"] if a.lang == "all" else [a.lang]
    if "triton" in langs:
        try:
            system.require_arena("triton")
        except system.RunBlocked as e:
            sys.exit(f"Cannot verify Triton on this machine: {e.reason}"
                     + (f"\nFix: {e.fix}" if e.fix else "") + "\nRun: python3 pz.py doctor")
    ctx = judge.verify_context()
    probs = []
    for x in a.problems:
        try:
            probs.append(spec.find_problem(x))
        except KeyError:
            sys.exit(f"unknown problem '{x}'. Try: python3 pz.py arena list")
    if not probs:
        probs = spec.list_problems()
    counts = {"OK": 0, "BAD": 0, "SKIP": 0, "MISSING": 0}
    gerrs, gwarns = judge.verify_global() if not a.problems else ([], [])
    bad = 0
    for e in gerrs:
        print(f"{C['r']}BAD{C['x']} global: {e}")
        bad += 1
        counts["BAD"] += 1
    for w in gwarns:
        print(f"{C['y']}warn{C['x']} global: {w}")
    for p in probs:
        for lang in langs:
            if lang != "cuda" and p.kind != "kernel":
                continue
            if lang != "cuda":
                action, why = _triton_triage(p)
                if action == "skip":
                    print(f"{C['d']}SKIP{C['x']} {p.id:03d} {p.slug}  {why}")
                    counts["SKIP"] += 1
                    continue
                if action == "missing":
                    print(f"{C['y']}MISSING{C['x']} {p.id:03d} {p.slug}  {why}")
                    counts["MISSING"] += 1
                    if a.strict:
                        bad += 1
                    continue
                if (p.meta.get("languages") or {}).get("triton") is None:
                    print(f"     {C['y']}warn{C['x']}: {p.slug}: triton files without meta.languages (A1.3 will add triage)")
            r = judge.verify_problem(p, ctx, lang)
            bad += not r["ok"]
            counts["BAD" if not r["ok"] else "OK"] += 1
            print(r["line"])
            for w in r["warnings"]:
                print(f"     warn: {w}")
            if not r["ok"]:
                for d in r["details"][: (50 if a.verbose else 4)]:
                    print("     " + d.replace("\n", "\n     "))
    print(_verify_summary(counts))
    if a.strict and counts["MISSING"]:
        print(f"{C['r']}strict:{C['x']} {counts['MISSING']} missing problem(s) count as failures")
    sys.exit(1 if bad else 0)


def cmd_lint(a):
    import lint
    sys.exit(lint.run(lambda: runner.list_puzzles(a.track), tracks.TRACKS[a.track]["dir"],
                      a.ids, a.compile))


def cmd_doctor(a):
    rep = system.detect()
    if a.json:
        import json
        print(json.dumps(rep, indent=2))
        if getattr(a, "metal_selftest", False):
            r = system.metal_selftest()
            sys.exit(0 if r["ok"] else 1)
        return
    p = rep["platform"]
    print(f"{C['b']}GPU Dojo doctor{C['x']}  ({p['system']} {p['machine']}, Python {p['python']}, checked in {rep['took_ms']} ms)\n")
    for lang, r in rep["languages"].items():
        tag = f"{C['g']}CAN RUN {C['x']}" if r["can_run"] else f"{C['r']}CANNOT RUN{C['x']}"
        print(f"{r['name']:<16} {tag}  {r['reason']}")
        if r.get("fix"):
            print(f"{'':<16} fix: {r['fix']}")
        for k, v in r.get("details", {}).items():
            if v not in (None, "", [], {}):
                print(f"{'':<16} {C['d']}{k}: {v}{C['x']}")
        print()
    if getattr(a, "metal_selftest", False):
        r = system.metal_selftest()
        print(f"{C['b']}Metal self-test{C['x']}")
        for s in r["steps"]:
            tag = f"{C['g']}OK{C['x']}" if s["ok"] else f"{C['r']}FAIL{C['x']}"
            print(f"  {tag} {s['name']}: {s.get('detail', '')}")
        print()
    print("Paste this output when asking for help.")
    if getattr(a, "metal_selftest", False):
        sys.exit(0 if r["ok"] else 1)


def main():
    if not check_python():
        sys.exit(1)
    ap = argparse.ArgumentParser(description="GPU Dojo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    ls = sub.add_parser("list")
    ls.add_argument("--track", default="cuda", choices=tracks.TRACK_IDS)
    dr = sub.add_parser("doctor", help="what this machine can run")
    dr.add_argument("--json", action="store_true")
    dr.add_argument("--metal-selftest", action="store_true", help="compile and run one tiny Metal kernel")
    c = sub.add_parser("check")
    c.add_argument("--track", default="cuda", choices=tracks.TRACK_IDS)
    c.add_argument("puzzle")
    c.add_argument("--file")
    c.add_argument("--no-sanitize", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--track", default="cuda", choices=tracks.TRACK_IDS)
    v.add_argument("puzzles", nargs="*")
    v.add_argument("-v", "--verbose", action="store_true")
    lt = sub.add_parser("lint-lessons", help="check lessons against the teaching standard")
    lt.add_argument("--track", default="cuda", choices=tracks.TRACK_IDS)
    lt.add_argument("--compile", action="store_true", help="compile the lesson's ```cuda compile blocks with nvcc")
    lt.add_argument("ids", nargs="*")
    ar = sub.add_parser("arena", help="LeetCUDA practice problems")
    asub = ar.add_subparsers(dest="arena_cmd", required=True)
    al = asub.add_parser("list")
    al.add_argument("--difficulty")
    al.add_argument("--tag")
    for name in ("run", "submit"):
        x = asub.add_parser(name)
        x.add_argument("problem")
        x.add_argument("--file")
        x.add_argument("--lang", default="cuda")
    av = asub.add_parser("verify")
    av.add_argument("problems", nargs="*")
    av.add_argument("--lang", "--track", dest="lang", default="cuda", choices=("cuda", "triton", "all"))
    av.add_argument("--strict", action="store_true", help="count a missing problem (no Triton files yet) as a failure")
    av.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.cmd == "lint-lessons":
        return cmd_lint(a)
    if a.cmd == "arena":
        if getattr(a, "arena_cmd", None) == "verify":
            return cmd_arena_verify(a, C)
        import arena_cli
        return arena_cli.main(a, C)
    if a.cmd == "serve":
        import server
        server.serve(a.host, a.port)
    elif a.cmd == "doctor":
        cmd_doctor(a)
    elif a.cmd == "list":
        cmd_list(a)
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "verify":
        cmd_verify(a)


if __name__ == "__main__":
    main()
