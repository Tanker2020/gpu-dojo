"""HTTP API for the arena (LeetCUDA) track.  server.py delegates every /api/arena/* request here.

GET  /api/arena/problems
GET  /api/arena/problem/<slug>                 GET .../editorial   GET .../submissions   GET .../submission/<id>
POST /api/arena/problem/<slug>/{save,reset,run,submit,benchmark}
GET  /api/arena/lists     GET /api/arena/stats
"""
from __future__ import annotations

import re
import time

from arena_engine import judge, spec
from arena_engine.languages import LANGUAGES
import system

APPROACH_TITLES = {"naive": "Naive", "solution": "Optimized (reference solution)"}

ADAPTED_LEARNER_NOTE = ("the task is the same; the CUDA-specific technique in the editorial "
                        "does not apply.")
TRITON_GENERIC_REQUIREMENTS = """- Implement `solve(...)` as a Python function. It receives the problem's tensors as torch CUDA tensors (dtype and shape as described above) and its scalar arguments as Python ints/floats.
- Compute the answer with one or more `@triton.jit` kernels that you launch; choose the grid and block sizes yourself.
- In Python host code, a method call on a non-module object is allowed only for these pure tensor queries/allocations: `size`, `stride`, `numel`, `dim`, `element_size`, `is_contiguous`, `data_ptr`, `new_empty`, `new_zeros`. Kernel launches like `kernel[grid](...)` are not method calls.
- The only torch calls allowed in host code are `torch.empty`, `torch.zeros`, `torch.ones`, `torch.full`, `torch.empty_like`, `torch.zeros_like`, `torch.ones_like`, `torch.full_like`, `torch.arange`, `torch.tensor`, `torch.device`, `torch.finfo`, `torch.iinfo`, `torch.numel`, the dtype constructors `torch.float16`, `torch.float32`, `torch.float64`, `torch.int8`, `torch.uint8`, `torch.int32`, `torch.uint32`, `torch.int64`, and these `torch.cuda` queries/synchronizers: `synchronize`, `current_device`, `device_count`, `is_available`, `get_device_properties`, `current_stream`. `torch.backends.*` flags are also allowed. Nothing else (no `from_numpy`, no `torch.cuda.comm`, no tensor math, indexing, gather, scatter, sort, copy, view or dtype/device move) may run in Python.
- Do not use dunder attributes (`x.__add__`, `x.__dict__`, ...). In Python, do not compute with, compare, index or view a problem tensor, do not iterate over one, and do not put one in a container and then index or use that container. Aliases (including tuple unpacking, `.data`, `.T`, function defaults/parameters and containers) count. Scalar arithmetic on Python ints (N, M, BLOCK, ...) is fine.
- Apart from `len` and `isinstance`, do not pass a problem tensor to a Python function or builtin (`sum`, `map`, `zip`, `list`, `tuple`, `sorted`, `min`, `max`, `abs`, `pow`, `int`, `float`, `triton.cdiv`, ...). A tensor may only be passed to a kernel launch `kernel[grid](...)`, a helper function you define in the file, or the allowed allocations/queries above; a helper's tensor parameters are subject to the same rules.
- Do not assign into an input or output tensor from Python; the kernel writes the outputs. Import only `triton`, `torch` and `math`.
"""


class ApiError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def _problem(slug):
    try:
        return spec.find_problem(slug)
    except KeyError:
        raise ApiError("unknown problem", 404)


def _lang(p, lang):
    lang = lang or "cuda"
    if lang not in LANGUAGES:
        raise ApiError(f"language {lang!r} is not supported by this problem")
    if lang != "cuda" and p.kind != "kernel":
        raise ApiError(f"{p.kind} problems support CUDA only; {LANGUAGES[lang]['name']} is available for kernel problems.")
    st = p.language_status(lang)
    if st["status"] == "none":
        raise ApiError(f"{LANGUAGES[lang]['name']} is not available for this problem: {st['reason'] or 'CUDA only'}")
    if lang not in p.languages():
        raise ApiError(f"{LANGUAGES[lang]['name']} files are not available for this problem yet")
    return lang


def _titles():
    return {p.slug: p for p in spec.list_problems()}


def _lang_progress(pr, lang):
    """Progress for one language, reading a legacy top-level entry as CUDA."""
    langs = pr.get("languages") or {}
    if lang in langs:
        return langs[lang]
    if lang == "cuda" and not langs and pr.get("status"):
        return pr
    return {}


def _language_notes(p):
    out = {}
    langs = ("cuda", "triton") if p.kind == "kernel" else ("cuda",)
    for lang in langs:
        st = p.language_status(lang)
        if st["status"] == "none":
            out[lang] = st["reason"]
        else:
            out[lang] = st.get("note") or st["reason"]
    return out


def _learner_note(p, lang):
    """The short, non-spoiler note shown under the language picker.

    Only an adapted language gets one.  A problem may override the generic
    sentence with `meta.languages.triton.learner_note`; no meta was edited in
    A1.4, so the generic sentence is what the pilot pages show today.
    """
    if lang != "triton" or p.language_status(lang)["status"] != "adapted":
        return ""
    cfg = (p.meta.get("languages") or {}).get("triton") or {}
    return str(cfg.get("learner_note") or ADAPTED_LEARNER_NOTE)


def _requirements(p):
    """Language-specific 'Implementation requirements' markdown (Triton only).

    The 12 pilots have `triton/requirements.md`; A2 problems without one get a
    generic list built from the arena rules.
    """
    if p.kind != "kernel" or p.language_status("triton")["status"] == "none":
        return {}
    f = p.dir / "triton" / "requirements.md"
    return {"triton": f.read_text() if f.is_file() else TRITON_GENERIC_REQUIREMENTS}


def _summary(p, prog):
    pr = prog.get(p.slug) or {}
    langs = ("cuda", "triton") if p.kind == "kernel" else ("cuda",)
    language_status = {lang: p.language_status(lang)["status"] for lang in langs}
    language_progress = {lang: (_lang_progress(pr, lang).get("status") or "todo") for lang in langs}
    solved = [lang for lang in langs if _lang_progress(pr, lang).get("status") == "solved"]
    best = {}
    for lang in langs:
        lp = _lang_progress(pr, lang)
        if lp.get("best_ms") is not None or lp.get("best_tier"):
            best[lang] = {"ms": lp.get("best_ms"), "tier": lp.get("best_tier")}
    return {"id": p.id, "slug": p.slug, "title": p.title, "difficulty": p.difficulty, "kind": p.kind,
            "tags": p.meta.get("tags", []), "learn": p.meta.get("learn", []), "languages": p.languages(),
            "language_status": language_status, "language_progress": language_progress,
            "solved_languages": solved, "best_by_language": best,
            "status": pr.get("status", "todo"), "best_ms": pr.get("best_ms"), "best_tier": pr.get("best_tier"),
            "attempts": pr.get("attempts", 0), "last_time": pr.get("last_time")}


def problems():
    prog = judge.load_progress()
    return {"problems": [_summary(p, prog) for p in spec.list_problems()], "tags": spec.load_tags()}


def _example_payload(p):
    out = []
    for t in p.tests:
        if t.get("example"):
            e = {"name": t["name"], "scalars": t.get("scalars", {}), "data": t.get("data", {}), "expect": t.get("expect", {})}
            if t.get("ops"):                      # design problems: the example operation sequence, shown read-only in the Testcase tab
                e["ops"] = t["ops"]
            out.append(e)
    return out


def problem_payload(slug):
    from arena_engine.judge import runner
    p = _problem(slug)
    allp = _titles()
    puzzles = {x["id"]: x["title"] for x in runner.list_puzzles()}
    avail = p.languages()
    prog = judge.load_progress().get(p.slug) or {}
    meta = p.meta
    notes = _language_notes(p)
    langs = [{"id": l, "name": LANGUAGES[l]["name"], "ext": LANGUAGES[l]["ext"],
              "editor_mode": LANGUAGES[l]["editor_mode"], "status": p.language_status(l)["status"],
              "reason": p.language_status(l)["reason"], "note": p.language_status(l).get("note", ""),
              "learner_note": _learner_note(p, l),
              "solved": _lang_progress(prog, l).get("status") == "solved",
              "perf": p.perf_for(l), "available": l in avail}
             for l in avail]
    # Triton is a kernel-only track.  A triage entry (full/adapted/none) is
    # shown even when the files are missing (A2) or the problem is CUDA-only,
    # so the picker can say "coming soon" / "CUDA only" instead of hiding it.
    if p.kind == "kernel" and not any(x["id"] == "triton" for x in langs):
        st = p.language_status("triton")
        langs.append({"id": "triton", "name": LANGUAGES["triton"]["name"], "ext": LANGUAGES["triton"]["ext"],
                      "editor_mode": LANGUAGES["triton"]["editor_mode"], "status": st["status"],
                      "reason": st["reason"], "note": st.get("note", ""),
                      "learner_note": _learner_note(p, "triton"),
                      "solved": _lang_progress(prog, "triton").get("status") == "solved",
                      "perf": p.perf_for("triton"), "available": False})
    progress_languages = dict(prog.get("languages") or {})
    if not progress_languages and prog.get("status"):
        progress_languages["cuda"] = {"status": prog.get("status"), "attempts": prog.get("attempts", 0),
                                      "best_ms": prog.get("best_ms"), "best_tier": prog.get("best_tier"),
                                      "last_time": prog.get("last_time")}
    return {
        "id": p.id, "slug": p.slug, "title": p.title, "difficulty": p.difficulty, "kind": p.kind,
        "tags": meta.get("tags", []), "inspired_by": meta.get("inspired_by"), "perf": p.perf,
        "hints": meta.get("hints", []), "approaches": meta.get("approaches", {}),
        "learn": [{"id": i, "title": puzzles.get(i, i)} for i in meta.get("learn", [])],
        "similar": [{"slug": s, "title": allp[s].title, "difficulty": allp[s].difficulty, "id": allp[s].id}
                    for s in meta.get("similar", []) if s in allp],
        "params": [{k: v for k, v in x.items() if k in ("name", "type", "role", "size", "shape", "derived")} for x in p.params],
        "examples": _example_payload(p),
        "description": (p.dir / "description.md").read_text(),
        "languages": langs,
        "starters": {l: judge.starter_code(p, l) for l in avail},
        "code": {l: judge.load_code(p, l) for l in avail},
        "requirements": _requirements(p),
        "progress": prog, "progress_languages": progress_languages, "language_notes": notes,
    }


def editorial(slug, lang="cuda"):
    p = _problem(slug)
    lang = _lang(p, lang)
    files = {f: (p.dir / lang / f).read_text() for f in p.approaches(lang)}
    titles = {}
    for f in files:
        stem = f.rsplit(".", 1)[0]
        titles[f] = p.meta.get("approaches", {}).get(f) or APPROACH_TITLES.get(stem) or "Alternative: " + stem[4:].replace("_", " ")
    notes_file = p.dir / lang / "notes.md"
    st = p.language_status(lang)
    if notes_file.is_file():
        note = notes_file.read_text().strip()
    else:
        note = st.get("note", "") if lang == "triton" else ""
    triton_notes = ({"reason": st["reason"], "note": st.get("note", "")} if lang == "triton" else None)
    return {"slug": p.slug, "language": lang, "editorial": (p.dir / "editorial.md").read_text(), "approaches": files,
            "titles": titles, "timings": judge.approach_timings(p, lang), "device": judge.gpu_name(),
            "language_note": note, "triton_notes": triton_notes}


def submissions(slug):
    p = _problem(slug)
    return {"submissions": [{k: v for k, v in s.items() if k != "code"} for s in reversed(judge.load_submissions(p))]}


def submission(slug, sid):
    p = _problem(slug)
    for s in judge.load_submissions(p):
        if str(s["id"]) == str(sid):
            return s
    raise ApiError("unknown submission", 404)


def lists():
    prog = judge.load_progress()
    allp = _titles()
    out = []
    for l in spec.load_lists():
        items = [{"slug": s, "id": allp[s].id, "title": allp[s].title, "difficulty": allp[s].difficulty,
                  "status": (prog.get(s) or {}).get("status", "todo")} for s in l.get("slugs", []) if s in allp]
        out.append({**{k: l.get(k) for k in ("id", "name", "description")}, "problems": items,
                    "solved": sum(1 for i in items if i["status"] == "solved"), "total": len(items)})
    return {"lists": out}


def stats():
    prog = judge.load_progress()
    probs = spec.list_problems()
    by = {d: {"solved": 0, "total": 0} for d in spec.DIFFICULTIES}
    for p in probs:
        by[p.difficulty]["total"] += 1
        if (prog.get(p.slug) or {}).get("status") == "solved":
            by[p.difficulty]["solved"] += 1
    recent = []
    for p in probs:
        for s in judge.load_submissions(p):
            recent.append({**{k: v for k, v in s.items() if k != "code"}, "slug": p.slug, "title": p.title, "problem_id": p.id})
    recent.sort(key=lambda s: -s["time"])
    return {"by_difficulty": by, "solved": sum(v["solved"] for v in by.values()), "total": len(probs),
            "attempted": sum(1 for v in prog.values() if v.get("status") == "attempted"), "recent": recent[:20]}


def practice_index():
    """puzzle id -> [{slug, title, difficulty}] (reverse index of meta.learn)."""
    idx: dict[str, list] = {}
    for p in spec.list_problems():
        for pid in p.meta.get("learn", []):
            idx.setdefault(pid, []).append({"slug": p.slug, "id": p.id, "title": p.title, "difficulty": p.difficulty})
    return idx


def handle_get(path, query=None):
    parts = path.strip("/").split("/")[2:]   # after api/arena
    if parts == ["problems"]:
        return problems()
    if parts == ["lists"]:
        return lists()
    if parts == ["stats"]:
        return stats()
    if len(parts) >= 2 and parts[0] == "problem":
        slug = parts[1]
        if len(parts) == 2:
            return problem_payload(slug)
        if parts[2:] == ["editorial"]:
            lang = (query or {}).get("lang", ["cuda"])[0]
            return editorial(slug, lang)
        if parts[2:] == ["submissions"]:
            return submissions(slug)
        if len(parts) == 4 and parts[2] == "submission":
            return submission(slug, parts[3])
    raise ApiError("not found", 404)


def handle_post(path, body):
    parts = path.strip("/").split("/")[2:]
    if len(parts) == 3 and parts[0] == "problem":
        p = _problem(parts[1])
        action = parts[2]
        lang = _lang(p, body.get("lang"))
        try:
            if action == "save":
                judge.save_code(p, lang, _code(body))
                return {"ok": True}
            if action == "reset":
                return {"code": judge.reset_code(p, lang)}
            if action in ("run", "submit", "benchmark"):
                _require_runnable(lang)
            if action == "run":
                code = _code(body)
                judge.save_code(p, lang, code)
                return judge.run_problem(p, lang, code, body.get("custom_tests"))
            if action == "submit":
                code = _code(body)
                judge.save_code(p, lang, code)
                return judge.submit_problem(p, lang, code)
            if action == "benchmark":
                return {"timings": judge.benchmark_problem(p, lang), "device": judge.gpu_name()}
        except spec.SpecError as e:
            raise ApiError(str(e))
    raise ApiError("not found", 404)


def _require_runnable(lang):
    """Run / Submit / Benchmark need the language to work on this machine (checker/system.py). 409 with the reason and fix."""
    try:
        system.require_arena(lang)
    except system.RunBlocked as e:
        raise ApiError(e.reason + (" Fix: " + e.fix if e.fix else ""), 409)


def _code(body):
    code = body.get("code")
    if not isinstance(code, str):
        raise ApiError("'code' (string) required")
    if len(code) > 500_000:
        raise ApiError("code too large")
    return code
