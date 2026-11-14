"""`pz.py arena ...` commands (kept out of pz.py to keep that file small)."""
from __future__ import annotations

import sys
from pathlib import Path

from arena_engine import judge, spec
from arena_engine.languages import LANGUAGES

VERDICT_COLOR = {"Accepted": "g", "Passed": "g"}


def _problem(key):
    try:
        return spec.find_problem(key)
    except KeyError:
        sys.exit(f"unknown problem '{key}'. Try: python3 pz.py arena list")


def cmd_list(a, C):
    prog = judge.load_progress()
    tags = spec.load_tags()
    print()
    for p in spec.list_problems():
        if a.difficulty and p.difficulty.lower() != a.difficulty.lower():
            continue
        if a.tag and a.tag not in p.meta.get("tags", []):
            continue
        pr = prog.get(p.slug, {})
        st = pr.get("status")
        mark = f"{C['g']}✔{C['x']}" if st == "solved" else (f"{C['y']}•{C['x']}" if st else " ")
        best = f"{pr['best_ms']:.3f} ms {pr.get('best_tier', '')}" if pr.get("best_ms") else ""
        col = {"Easy": "g", "Medium": "y", "Hard": "r"}[p.difficulty]
        tg = ",".join(p.meta.get("tags", [])[:3])
        print(f"  {mark} {p.id:>3}. {p.title:<28} {C[col]}{p.difficulty:<6}{C['x']} {p.kind:<7} {C['d']}{tg}{C['x']}  {best}")
    print()


def _code(p, a):
    lang = a.lang
    if lang not in LANGUAGES or lang not in p.languages():
        sys.exit(f"{p.slug} does not support language '{lang}'")
    if a.file:
        return lang, Path(a.file).read_text()
    f = judge.draft_file(p, lang)
    if not f.exists():
        judge.save_code(p, lang, judge.load_code(p, lang))
        print(f"Created {f.relative_to(judge.ROOT)} from the starter. Edit it and re-run.")
    return lang, f.read_text()


def print_result(r, C):
    print()
    v = r["verdict"]
    col = C["g"] if v in ("Accepted", "Passed") else C["r"]
    print(f"{col}{C['b']}{v}{C['x']}  {r['passed']} / {r['total']} testcases passed")
    if r["verdict"] == "Compile Error":
        print(r["message"] if not r["compile"]["log"] else r["compile"]["log"])
        return
    for t in r["tests"]:
        if t.get("skipped"):
            continue
        tag = f"{C['g']}PASS{C['x']}" if t.get("passed") else (f"{C['d']}----{C['x']}" if t.get("not_run") else f"{C['r']}FAIL{C['x']}")
        print(f"  {tag} {t['name']}")
        for c in t.get("checks", []):
            if not c.get("passed"):
                print(f"       {C['r']}{c['label']}{C['x']}: {c['message']}")
    if r.get("message") and v not in ("Accepted", "Passed"):
        print(f"\n  {r['message']}")
    if r.get("stdout"):
        print(f"\n{C['b']}Program output{C['x']}\n{r['stdout']}")
    for s in r.get("sanitizer", []):
        print(f"  compute-sanitizer {s['tool']}: " + (f"{C['g']}clean{C['x']}" if s["clean"] else f"{C['r']}{s['summary']}{C['x']}"))
        if s.get("report"):
            print("\n".join("     " + l for l in s["report"].splitlines()[:30]))
    for w in r.get("warnings", []):
        print(f"  {C['y']}warning{C['x']}: {w}")
    for p in r.get("perf", []):
        line = f"  perf {p['name']}: {p['ms']:.4f} ms"
        if p.get("gbps"): line += f", {p['gbps']:.1f} GB/s"
        if p.get("gflops"): line += f", {p['gflops']:.1f} GFLOP/s"
        if p.get("ref_ms"): line += f"  (reference {p['ref_ms']:.4f} ms, {p['ratio']:.2f}x -> {p['tier']})"
        print(line)
    if v == "Accepted" and r.get("runtime_ms"):
        extra = f", {r['ratio_ref']:.2f}x reference ({r['tier']})" if r.get("ratio_ref") else ""
        nv = f", {r['speedup_vs_naive']:.1f}x faster than naive" if r.get("speedup_vs_naive") else ""
        print(f"\n  Runtime {r['runtime_ms']:.4f} ms{extra}{nv}")


def main(a, C):
    if a.arena_cmd == "list":
        return cmd_list(a, C)
    if a.arena_cmd in ("run", "submit"):
        p = _problem(a.problem)
        lang, code = _code(p, a)
        import system
        try:
            system.require_arena(lang)
        except system.RunBlocked as e:
            sys.exit(f"Cannot run {lang} on this machine: {e.reason}" + (f"\nFix: {e.fix}" if e.fix else "") + "\nRun: python3 pz.py doctor")
        print(f"{'Running examples for' if a.arena_cmd == 'run' else 'Judging'} {p.id}. {p.title} ...")
        r = judge.run_problem(p, lang, code) if a.arena_cmd == "run" else judge.submit_problem(p, lang, code)
        print_result(r, C)
        sys.exit(0 if r["verdict"] in ("Accepted", "Passed") else 1)
    if a.arena_cmd == "verify":
        ctx = judge.verify_context()
        probs = [_problem(x) for x in a.problems] or spec.list_problems()
        gerrs, gwarns = judge.verify_global() if not a.problems else ([], [])
        bad = 0
        for e in gerrs:
            print(f"{C['r']}BAD{C['x']} global: {e}")
            bad += 1
        for w in gwarns:
            print(f"{C['y']}warn{C['x']} global: {w}")
        for p in probs:
            r = judge.verify_problem(p, ctx)
            bad += not r["ok"]
            print(r["line"])
            for w in r["warnings"]:
                print(f"     warn: {w}")
            if not r["ok"]:
                for d in r["details"][: (50 if a.verbose else 4)]:
                    print("     " + d.replace("\n", "\n     "))
        sys.exit(1 if bad else 0)
