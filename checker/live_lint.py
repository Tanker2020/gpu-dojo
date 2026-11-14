"""Live editor checks for POST /api/lint (stdlib only).

The browser sends the current buffer; this module answers with diagnostics in
the user's own line numbers.  It reuses the judge's static rule functions:

  Triton  compile() syntax check, the puzzle/arena AST rules, and a simple
          undefined-name warning (symtable + builtins).
  CUDA    the puzzle/arena static rules on every request and, when requested,
          an nvcc compile check (same flags/includes as the judge, -ptx only:
          no link, no run, no GPU).  The nvcc job runs in build/live-lint/,
          is cached by a hash of the code and context, and is capped at 20 s.

No user code is imported or executed.  A judge run holds runner.GPU_LOCK; while
it is held the nvcc part is skipped and `compile_skipped: "busy"` is returned so
a timing run is not disturbed by a parallel compiler.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import re
import shutil
import subprocess
import symtable
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "checker") not in sys.path:
    sys.path.insert(0, str(ROOT / "checker"))

import runner  # noqa: E402
import tracks  # noqa: E402
import triton_rules  # noqa: E402
from arena_engine import spec  # noqa: E402
from arena_engine import languages  # noqa: E402

LINT_DIR = runner.BUILD / "live-lint"
COMPILE_TIMEOUT = 20
KEEP_DIRS = 64

_NVCC_LOCK = threading.Lock()
_SEQ_LOCK = threading.Lock()
_SEQ = 0

_DUNDERS = {"__name__", "__file__", "__doc__", "__package__", "__loader__", "__spec__",
            "__builtins__", "__annotations__", "__cached__"}


def _next_seq() -> int:
    global _SEQ
    with _SEQ_LOCK:
        _SEQ += 1
        return _SEQ


def _is_latest(seq: int) -> bool:
    with _SEQ_LOCK:
        return seq == _SEQ


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def _strip_comments_lines(src: str) -> str:
    """Comment/string removal that keeps the line count, for rule line mapping."""
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return re.sub(r'"(\\.|[^"\\])*"', '""', src)


def _diag(line, message, severity="error", source="rule", col=None, end_line=None, end_col=None) -> dict:
    d = {"line": max(1, int(line or 1)), "severity": severity, "message": str(message), "source": source}
    if col:
        d["col"] = int(col)
    if end_line:
        d["end_line"] = int(end_line)
    if end_col:
        d["end_col"] = int(end_col)
    return d


def _dedupe(diags: list[dict]) -> list[dict]:
    out, seen = [], set()
    for d in diags:
        key = (d.get("line"), d.get("col"), d.get("severity"), d.get("message"))
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    out.sort(key=lambda d: (d.get("line", 1), d.get("col") or 0, d.get("message", "")))
    return out


# ---------------------------------------------------------------------------
# Triton: syntax, judge rules, undefined names
# ---------------------------------------------------------------------------
def _python_syntax(code: str) -> dict | None:
    try:
        compile(code, "your_code.py", "exec")
    except SyntaxError as e:
        return _diag(e.lineno or 1, "SyntaxError: " + (e.msg or "invalid syntax"), source="python",
                     col=e.offset or None, end_line=getattr(e, "end_lineno", None),
                     end_col=getattr(e, "end_offset", None))
    except (ValueError, TypeError) as e:
        return _diag(1, "SyntaxError: " + str(e), source="python")
    return None


def _undefined_names(code: str) -> list[dict]:
    """A name referenced anywhere but never assigned/imported/parameter/builtin."""
    try:
        tree = ast.parse(code)
        table = symtable.symtable(code, "your_code.py", "exec")
    except (SyntaxError, ValueError):
        return []
    defined = set(dir(builtins)) | _DUNDERS

    def walk(t):
        for s in t.get_symbols():
            if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_namespace():
                defined.add(s.get_name())
        for child in t.get_children():
            walk(child)

    walk(table)
    first = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            first.setdefault(node.id, node.lineno)
    out = []
    for name, line in first.items():
        if name in defined:
            continue
        out.append(_diag(line, f"`{name}` is not assigned, imported, a parameter or a builtin in this file.",
                         severity="warning", source="undefined name"))
    return out


def _triton_rule_diags(results: list[dict], source: str) -> list[dict]:
    out = []
    for r in results:
        if r.get("ok"):
            continue
        out.append(_diag(r.get("line") or 1, r.get("message") or r.get("desc") or "rule violation",
                         source=source))
    return out


def _triton_diagnostics(kind: str, ident: str, track: str | None, lang: str, code: str) -> list[dict]:
    err = _python_syntax(code)
    if err:
        return [err]
    out = []
    if kind == "puzzle":
        meta = runner.get_puzzle(ident, track or "cuda")
        out += _triton_rule_diags(triton_rules.check_rules(meta, code), "puzzle rule")
    else:
        problem = spec.find_problem(ident)
        if lang in problem.languages():
            out += _triton_rule_diags(languages.triton_arena_rules(problem, code), "arena rule")
    out += _undefined_names(code)
    return _dedupe(out)


# ---------------------------------------------------------------------------
# CUDA static rules (same judge functions, mapped to source lines)
# ---------------------------------------------------------------------------
def _puzzle_cuda_diagnostics(meta: dict, code: str) -> list[dict]:
    clean = _strip_comments_lines(code)
    out = []
    for rule in meta.get("rules", []):
        try:
            m = re.search(rule["pattern"], clean, re.M)
        except re.error:
            continue
        require = rule.get("require", True)
        ok = bool(m) if require else not m
        if ok:
            continue
        line = _line_of(clean, m.start()) if m else 1
        msg = rule.get("desc", "rule violation")
        if not require:
            msg = "not allowed here: " + msg
        out.append(_diag(line, msg, source="puzzle rule"))
    return out


def _arena_cuda_diagnostics(problem, code: str) -> list[dict]:
    results = languages.cuda_rules(problem, code)
    if all(r.get("ok") for r in results):
        return []
    clean = languages._strip_comments_keep_strings(code)
    out = []
    for m in languages._FORBID_RE.finditer(clean):
        inc = m.group(1)
        out.append(_diag(_line_of(clean, m.start()),
                         f"Forbidden include <{inc}>: thrust, cub, cuBLAS, cuDNN, CUTLASS, cuFFT, cuRAND and "
                         f"libcu++ are not allowed. Write the kernels yourself.", source="arena rule"))
    if not out:
        out = [_diag(1, r.get("message") or r.get("desc") or "rule violation", source="arena rule")
               for r in results if not r.get("ok")]
    return out


# ---------------------------------------------------------------------------
# CUDA nvcc compile check
# ---------------------------------------------------------------------------
def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:20]


def _prune() -> None:
    try:
        dirs = [d for d in LINT_DIR.iterdir() if d.is_dir()]
        dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return
    for d in dirs[KEEP_DIRS:]:
        try:
            shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def _compile_diagnostics(log: str, rc: int) -> list[dict]:
    diags = [{"line": d["line"], "severity": d["severity"], "message": d["message"], "source": "nvcc"}
             for d in runner.parse_diagnostics(log)]
    if rc != 0 and not diags:
        lines = [ln.strip() for ln in log.splitlines() if "error" in ln.lower()]
        msg = lines[-1] if lines else "nvcc could not compile this file."
        diags = [_diag(1, msg, source="nvcc")]
    return _dedupe(diags)


def _nvcc_result(kind: str, ident: str, lang: str, code: str, meta, problem, seq: int):
    """-> (diagnostics | None, skipped | None). None diagnostics means superseded."""
    if kind == "puzzle":
        test_src = (meta["dir"] / "test.cu").read_text()
        extra = test_src + runner.ARCH + " ".join(meta.get("nvcc_flags", []))
    else:
        extra = problem.slug + runner.ARCH + " ".join(problem.meta.get("nvcc_flags", []))
    key = _hash(kind, ident, lang, code, extra, "live-lint-v1")
    d = LINT_DIR / key
    result_file = d / "result.json"
    if result_file.is_file():
        try:
            return json.loads(result_file.read_text()).get("diagnostics", []), None
        except (OSError, ValueError):
            pass
    if not _is_latest(seq):
        return None, None
    with _NVCC_LOCK:
        if not _is_latest(seq):
            return None, None
        if runner.GPU_LOCK.locked():
            return [], "busy"
        if result_file.is_file():
            try:
                return json.loads(result_file.read_text()).get("diagnostics", []), None
            except (OSError, ValueError):
                pass
        try:
            LINT_DIR.mkdir(parents=True, exist_ok=True)
            d.mkdir(parents=True, exist_ok=True)
            if kind == "puzzle":
                src = d / "user_kernel.cu"
                src.write_text(code)
                flags = ["-std=c++17", "-O2", f"-arch={runner.ARCH}", "-lineinfo"] + meta.get("nvcc_flags", [])
                cmd = [runner.NVCC, *flags, f"-I{runner.CHECKER}", f"-I{d}", "-ptx",
                       str(meta["dir"] / "test.cu"), "-o", str(d / "lint.ptx")]
            else:
                src = d / "your_code.cu"
                src.write_text(code)
                flags = ["-std=c++17", "-O2", f"-arch={runner.ARCH}", "-lineinfo"] + problem.meta.get("nvcc_flags", [])
                cmd = [runner.NVCC, *flags, f"-I{runner.CHECKER}", f"-I{problem.dir}",
                       f"-I{ROOT / 'arena' / 'common'}", "-ptx", str(src), "-o", str(d / "lint.ptx")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
            log = (p.stdout or "") + (p.stderr or "")
            log = log.replace(str(src), "your_code.cu").replace("user_kernel.cu", "your_code.cu")
            if kind == "puzzle":
                log = log.replace(str(meta["dir"] / "test.cu"), "test.cu")
            diags = _compile_diagnostics(log, p.returncode)
            tmp = result_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"diagnostics": diags, "rc": p.returncode, "time": time.time()}))
            tmp.replace(result_file)
            _prune()
            return diags, None
        except subprocess.TimeoutExpired:
            return [_diag(1, f"nvcc lint timed out after {COMPILE_TIMEOUT}s.", source="nvcc")], None
        except (OSError, ValueError) as e:
            return [_diag(1, f"nvcc lint could not run: {e}", source="nvcc")], None


# ---------------------------------------------------------------------------
# Entry point (server.py: POST /api/lint)
# ---------------------------------------------------------------------------
def lint(payload: dict) -> dict:
    kind = payload.get("kind")
    ident = str(payload.get("id") or "")
    code = payload.get("code")
    if kind not in ("puzzle", "arena"):
        raise ValueError("kind must be 'puzzle' or 'arena'")
    if not ident:
        raise ValueError("missing id")
    if not isinstance(code, str):
        raise ValueError("missing code")
    if len(code) > 1_000_000:
        raise ValueError("code too large")
    if kind == "puzzle":
        track = payload.get("track") or "cuda"
        if track not in tracks.TRACKS:
            raise ValueError(f"unknown track {track!r}")
        lang = track
        if lang == "metal":
            return {"diagnostics": []}
        meta = runner.get_puzzle(ident, track)
        if lang == "triton":
            return {"diagnostics": _triton_diagnostics("puzzle", ident, track, lang, code)}
        static = _puzzle_cuda_diagnostics(meta, code)
        problem = None
    else:
        problem = spec.find_problem(ident)
        lang = payload.get("lang") or "cuda"
        if lang not in languages.LANGUAGES:
            raise ValueError(f"unknown language {lang!r}")
        if lang == "metal":
            return {"diagnostics": []}
        if lang != "cuda" and problem.kind != "kernel":
            return {"diagnostics": []}
        if lang not in problem.languages():
            return {"diagnostics": []}
        if lang == "triton":
            return {"diagnostics": _triton_diagnostics("arena", ident, None, lang, code)}
        meta = None
        static = _arena_cuda_diagnostics(problem, code)

    if not payload.get("compile", True):
        return {"diagnostics": _dedupe(static)}
    seq = _next_seq()
    if runner.GPU_LOCK.locked():
        return {"diagnostics": _dedupe(static), "compile_skipped": "busy"}
    comp, skipped = _nvcc_result(kind, ident, lang, code, meta, problem, seq)
    if comp is None:
        return {"diagnostics": _dedupe(static)}
    out = {"diagnostics": _dedupe(static + comp)}
    if skipped:
        out["compile_skipped"] = skipped
    return out
