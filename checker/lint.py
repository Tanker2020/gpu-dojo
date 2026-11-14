"""Lesson lint: `python3 pz.py lint-lessons [--track t] [--compile] [id ...]`.

Rules come from docs/TEACHING_GUIDE.md (section 5 of docs/MULTILANG_PLAN.md). A lesson is at the new standard when its
meta.json has `"standard": 2`; only those lessons can fail the run. Every lesson is still reported, with the same checks,
so the owner can see how far the rest are from the standard (problems shown as `(info)`).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORD_LIMIT = 600           # prose outside code, visuals and the collapsed Going deeper section
DEEPER_LIMIT = 300
LONG_SENTENCE = 25         # words; warning only
BANNED = ["simply", "just", "powerful", "under the hood", "the price of admission", "blazing", "seamless", "leverage", "hello world"]
SECTIONS = ["What you will be able to do", "See it", "The idea", "The code you need", "Your task", "Common mistakes"]
KNOWN_VIZ_FALLBACK = {"thread-grid", "step-kernel", "memory-path", "tile-walk", "race", "chart-measured", "scan-tree", "warp-lanes"}
VOICE_BANNED = [r"\bI measured\b", r"\bmy measurements?\b", r"\bthis machine\b", r"\bthis GPU\b", r"\bin my\b", r"\bwhen I\b"]
PERF_NUMBER = re.compile(r"(?<![\w.{])\d+(?:[.,]\d+)?\s*(?:ms|µs|us|ns|cycles?|GB/s|GFLOPS?|TFLOPS?|%|x (?:faster|slower)|times (?:faster|slower))(?![\w])")
FENCE = re.compile(r"^```\s*([\w+#-]*)(?:[ \t]+(\S.*?))?\s*$")


def known_viz_types() -> set[str]:
    found = set()
    for f in (ROOT / "web" / "viz").glob("*.js"):
        found |= set(re.findall(r"vizRegister\('([\w-]+)'", f.read_text()))
    return found or KNOWN_VIZ_FALLBACK


def load_glossary() -> dict:
    f = ROOT / "learning" / "glossary.json"
    return json.loads(f.read_text())["terms"] if f.exists() else {}


def split_lesson(md: str) -> dict:
    """-> prose (str, code/visual blocks removed, deeper excluded), deeper (str), blocks [(lang, arg, text)], headings [(level, text)]."""
    lines = md.replace("\r\n", "\n").split("\n")
    prose, deeper, blocks, headings, goal = [], [], [], [], []
    i, in_deeper, cur = 0, False, ""
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^:::details[ \t]+(.+?)\s*$", ln)
        if m:
            in_deeper = True
            headings.append((0, m.group(1)))
            i += 1
            continue
        if re.match(r"^:::\s*$", ln):
            in_deeper = False
            i += 1
            continue
        m = FENCE.match(ln)
        if m:
            body = []
            i += 1
            while i < len(lines) and not re.match(r"^```\s*$", lines[i]):
                body.append(lines[i])
                i += 1
            i += 1
            blocks.append((m.group(1).lower(), m.group(2) or "", "\n".join(body), in_deeper))
            continue
        hm = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", ln)
        if hm:
            headings.append((len(hm.group(1)), hm.group(2)))
            cur = hm.group(2) if len(hm.group(1)) == 2 else cur
            i += 1
            continue
        if cur == "What you will be able to do":
            goal.append(ln)
        (deeper if in_deeper else prose).append(ln)
        i += 1
    return {"goal": "\n".join(goal), "prose": "\n".join(prose), "deeper": "\n".join(deeper), "blocks": blocks, "headings": headings}


def plain(text: str) -> str:
    """Prose as a reader sees it: code spans, links and markup removed; [[a|b]] -> b; {{...}} -> 0."""
    t = re.sub(r"`[^`]*`", "X", text)
    t = re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", lambda m: m.group(2) or m.group(1), t)
    t = re.sub(r"\{\{[^}]*\}\}", "N", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"[*_>|#-]{1,}", " ", t)
    return t


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][\w'’./-]*", plain(text)))


def sentences(text: str):
    t = re.sub(r"\n(?=\s*(?:[-*]|\d+\.)\s)", "\n\n", text)        # each list item is its own paragraph
    t = plain(t)
    for para in re.split(r"\n\s*\n", t):
        para = " ".join(para.split())
        if not para:
            continue
        sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", para) if s.strip()]
        yield para, sents


def resolve(data: dict, path: str):
    cur = data
    for part in path.split("."):
        if cur is None:
            return None
        if isinstance(cur, list):
            nxt = next((x for x in cur if isinstance(x, dict) and (x.get("key") == part or str(x.get("n")) == part)), None)
            if nxt is None and part.isdigit() and int(part) < len(cur):
                nxt = cur[int(part)]
            cur = nxt
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def term_regex(term: str, aliases: list[str]) -> re.Pattern:
    alts = sorted({term, *aliases}, key=len, reverse=True)
    return re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w-])", re.I if len(term) > 3 else 0)


def lint_lesson(pdir: Path, glossary: dict, viz_types: set[str], compile_code: bool = False) -> dict:
    meta = json.loads((pdir / "meta.json").read_text())
    md = (pdir / "lesson.md").read_text()
    data = {}
    if (pdir / "data.json").exists():
        data = json.loads((pdir / "data.json").read_text()).get("measurements", {})
    s = split_lesson(md)
    errors, warns = [], []
    prose_words, deeper_words = words(s["prose"]), words(s["deeper"])
    if prose_words > WORD_LIMIT:
        errors.append(f"prose is {prose_words} words (limit {WORD_LIMIT}, code and Going deeper excluded)")
    if deeper_words > DEEPER_LIMIT:
        errors.append(f"Going deeper is {deeper_words} words (limit {DEEPER_LIMIT})")
    alltext = s["prose"] + "\n" + s["deeper"]
    for b in BANNED:
        hits = re.findall(r"(?<![\w-])" + re.escape(b) + r"(?![\w-])", plain(alltext), re.I)
        if hits:
            errors.append(f'banned word "{b}" x{len(hits)}')
    for phrase in VOICE_BANNED:
        if re.search(phrase, plain(alltext), re.I):
            errors.append(f'machine-dependent or first-person wording "{phrase.replace(chr(92), "")}": name the hardware instead, with {{{{path.machine.gpu}}}} ("Measured on the ...")')
    long_n = 0
    for para, sents in sentences(alltext):
        if len(sents) > 3:
            warns.append(f"paragraph with {len(sents)} sentences: \"{para[:50]}...\"")
        for st in sents:
            n = len(st.split())
            if n > LONG_SENTENCE:
                long_n += 1
                warns.append(f"sentence of {n} words: \"{st[:60]}...\"")
    # required sections, in order
    h2 = [t for lvl, t in s["headings"] if lvl == 2]
    pos = -1
    for sec in SECTIONS:
        if sec not in h2:
            errors.append(f'missing section "{sec}"')
        else:
            if h2.index(sec) < pos:
                errors.append(f'section "{sec}" is out of order')
            pos = h2.index(sec)
    if not any(lvl == 1 for lvl, _ in s["headings"]):
        errors.append("missing title (# ...)")
    if "See it" in h2 and "The idea" in h2 and h2.index("See it") > h2.index("The idea"):
        errors.append('"See it" must come before "The idea"')
    # visuals
    vizs = [b for b in s["blocks"] if b[0] == "viz"]
    interactive = vizs + [b for b in s["blocks"] if b[0] == "explorer"]
    if not interactive:
        errors.append("no interactive visual (a ```viz or ```explorer block)")
    for _lang, _arg, text, _ in vizs:
        try:
            spec = json.loads(text)
        except ValueError as e:
            errors.append(f"viz block is not valid JSON: {e}")
            continue
        if spec.get("type") not in viz_types:
            errors.append(f'viz type "{spec.get("type")}" is not a component (known: {", ".join(sorted(viz_types))})')
        # a title that states a size is false once a slider moves: sliders need {placeholders} such as {rows} or {blockSize}
        plain_title = re.sub(r"\{\w+\}", "", str(spec.get("title", "")))
        if spec.get("controls") and re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", plain_title, re.I):
            errors.append(f'viz title "{spec.get("title")}" states a number, but the sliders can change it: use a placeholder such as {{rows}}, {{cols}}, {{blockX}}, {{blockY}}, {{elements}} or {{blockSize}}')
        if "data" in spec and spec["data"] not in data:
            errors.append(f'viz data "{spec["data"]}" is not in data.json')
    # measured values
    for expr in re.findall(r"\{\{([^}]+)\}\}", md):
        single = re.fullmatch(r"\s*[A-Za-z_][\w.]*\s*", expr.split(":")[0]) is not None
        for name in re.findall(r"[A-Za-z_][\w.]*", expr.split(":")[0]):
            if single and isinstance(resolve(data, name), str):
                continue
            if not isinstance(resolve(data, name), (int, float)):
                errors.append(f"{{{{{expr.strip()}}}}}: '{name}' is not a number in data.json")
    for m in PERF_NUMBER.finditer(plain(alltext)):
        errors.append(f'performance number "{m.group(0)}" is typed in the text; use {{{{path}}}} from data.json')
    # glossary (fenced code is code: MSL attributes such as [[buffer(0)]] are not term links)
    link_src = re.sub(r"```.*?```", "", md, flags=re.S)
    for term in re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", link_src):
        key = term.strip().lower()
        if not any(key == t.lower() or key in [a.lower() for a in v.get("aliases", [])] for t, v in glossary.items()):
            errors.append(f"[[{term}]] is not in learning/glossary.json")
    # the one-sentence goal at the top may use terms that the lesson defines right after it
    body_src = alltext
    if s["goal"].strip():
        body_src = alltext.replace(s["goal"], "", 1)
    body = re.sub(r"`[^`]*`|\{\{[^}]*\}\}", lambda m: " " * len(m.group(0)), body_src)
    body = "\n".join(l for l in body.split("\n") if not l.startswith("#"))
    spans = [(m.start(), m.end(), "gl") for m in re.finditer(r"\[\[.*?\]\]", body)] + [(m.start(), m.end(), "bold") for m in re.finditer(r"\*\*.*?\*\*", body)]
    for term, v in glossary.items():
        if v.get("lint") == "loose":
            continue
        occ = [m for m in term_regex(term, v.get("aliases", [])).finditer(body)]
        if not occ:
            continue
        kinds = [next((k for a, b, k in spans if a <= m.start() < b), "plain") for m in occ]
        if kinds[0] == "plain":
            errors.append(f'glossary term "{term}": first use must be defined in bold (new term) or linked as [[{term}]] (term from an earlier lesson); "{occ[0].group(0)}" is plain')
        n_plain, n_link = sum(1 for k in kinds[1:] if k == "plain"), sum(1 for k in kinds[1:] if k == "gl")
        if n_plain and not n_link:
            warns.append(f'glossary term "{term}": used {n_plain} more time(s) after its definition but never linked as [[{term}]]')
    # Common mistakes: 2 or 3 items
    m = re.search(r"^## Common mistakes\s*$(.*?)(?=^## |^:::|\Z)", s["prose"] + "\n", re.M | re.S)
    cm_text = re.search(r"## Common mistakes(.*?)(?=\n## |\n:::details|\Z)", md, re.S)
    if cm_text:
        items = re.findall(r"^\s*(?:[-*]|\d+\.)\s+", cm_text.group(1), re.M)
        if not 2 <= len(items) <= 3:
            errors.append(f"Common mistakes has {len(items)} items (need 2 or 3)")
    # compile check
    compiled = None
    if compile_code:
        compiled = compile_blocks(s["blocks"], errors)
    standard = int(meta.get("standard", 1))
    return {"id": pdir.name, "standard": standard, "prose_words": prose_words, "deeper_words": deeper_words, "total_words": len(md.split()),
            "errors": errors, "warnings": warns, "long_sentences": long_n, "viz": len(interactive), "compiled": compiled}


def compile_blocks(blocks, errors) -> int | None:
    """Code blocks tagged `cuda compile` are compiled with nvcc; blocks tagged `python compile` (or `triton compile`) are loaded
    by the Triton environment's Python after the usual imports, so a syntax error or a bad @triton.jit definition is found."""
    todo = [b for b in blocks if b[0] in ("cuda", "cu") and "compile" in b[1].split()]
    todo_py = [b for b in blocks if b[0] in ("python", "py", "triton") and "compile" in b[1].split()]
    n = 0
    if todo:
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if not Path(nvcc).exists():
            errors.append("cannot check code: nvcc not found (run without --compile on a machine with CUDA)")
            return None
        with tempfile.TemporaryDirectory(prefix="pz_lint_") as td:
            for k, (_l, _a, text, _) in enumerate(todo):
                f = Path(td) / f"b{k}.cu"
                f.write_text("#include <cuda_runtime.h>\n#define TPB 8\n#define TILE 16\n#define MAX_CONV 8\n#define BLOCK_ROWS 8\n" + text + "\n")
                r = subprocess.run([nvcc, "-c", "-arch=native", "-o", str(Path(td) / f"b{k}.o"), str(f)], capture_output=True, text=True, timeout=120)
                if r.returncode:
                    errors.append(f"code block {k + 1} does not compile: " + (r.stderr.strip().splitlines() or ["?"])[0][:160])
                else:
                    n += 1
    if todo_py:
        import system
        env = system.Env()
        py = system.triton_python(env)
        if not Path(py).exists():
            errors.append("cannot check code: the Triton environment was not found (see python3 pz.py doctor)")
            return None
        with tempfile.TemporaryDirectory(prefix="pz_lint_") as td:
            for k, (_l, _a, text, _) in enumerate(todo_py):
                f = Path(td) / f"b{k}.py"
                f.write_text("import torch\nimport triton\nimport triton.language as tl\n\n" + text + "\n")
                r = subprocess.run([py, str(f)], capture_output=True, text=True, timeout=120, env=system.triton_child_env(env))
                if r.returncode:
                    errors.append(f"python code block {k + 1} does not run: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160])
                else:
                    n += 1
    return n


def run(list_puzzles, puzzles_dir, ids: list[str], compile_code: bool, out=print, color=None) -> int:
    glossary, viz_types = load_glossary(), known_viz_types()
    items = list_puzzles()
    if ids:
        items = [p for p in items if p["id"] in ids or any(p["id"].startswith(i) or (i.isdigit() and int(p["id"][1:3]) == int(i)) for i in ids)]
    failed = 0
    out(f"{'lesson':<24}{'standard':<9}{'prose':>6}{'deeper':>8}{'total':>7} {'visuals':>8}  result")
    for p in items:
        pdir = Path(puzzles_dir) / p["id"]
        r = lint_lesson(pdir, glossary, viz_types, compile_code and True)
        std2 = r["standard"] >= 2
        status = "FAIL" if (std2 and r["errors"]) else ("ok" if std2 else f"info ({len(r['errors'])} problems)")
        failed += status == "FAIL"
        out(f"{r['id']:<24}{r['standard']:<9}{r['prose_words']:>6}{r['deeper_words']:>8}{r['total_words']:>7} {r['viz']:>8}  {status}"
            + (f"  compiled {r['compiled']} block(s)" if r["compiled"] is not None and std2 else ""))
        if std2:
            for e in r["errors"]:
                out(f"    error: {e}")
            for w in r["warnings"][:8]:
                out(f"    warning: {w}")
            if len(r["warnings"]) > 8:
                out(f"    ... {len(r['warnings']) - 8} more warnings")
    out(f"\n{len(items)} lesson(s); {sum(1 for p in items if (json.loads((Path(puzzles_dir) / p['id'] / 'meta.json').read_text())).get('standard', 1) >= 2)} at standard 2; {failed} failing.")
    return 1 if failed else 0
