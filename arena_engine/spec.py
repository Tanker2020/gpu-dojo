"""Problem metadata (meta.json): loading, validation, safe expressions, test materialization.

meta.json is LANGUAGE-NEUTRAL: it describes parameters, data generators, checks and tests,
never CUDA/Triton specifics.  Field semantics (see docs/ARENA_PLAN.md section 3.2):

  kind        "kernel" (default) | "program" | "design".  Only "kernel" problems get a generated
              driver; the others ship a hand-written <lang>/test.cu (see judge.get_test_binary).
  type        float | double | int | unsigned int | int8_t | uint8_t | int64_t | half
  role        in | out | inout | scalar.  Pointer params: const T* for in, T* for out/inout.
  size/shape  arithmetic expression over scalar names: + - * // / % ( ) min max.
              In SIZE expressions "/" is INTEGER division (same as "//"), so "(N+1)/2" works.
              In BENCH expressions (bytes/flops) everything is evaluated in double and "/" is true division.
  derived     (scalar param flag) the value is set by a custom generator; tests need not provide it.
  gen         uniform{lo,hi} normal{mean,std} randint{lo,hi} (inclusive) arange{start,step}
              const{value} permutation sorted_uniform{lo,hi} choice{values} custom{name}.
              A test may override with "gen": {param: spec} or give literals in "data".
              custom{name} calls gen_<name>(Case&, std::mt19937&) from reference.h ONCE per test and
              is responsible for sizing every array it fills and for setting derived scalars.
  check       {"mode": close|exact|custom, atol, rtol}, or per output {"out": {...}, "*": {...}}.
              exact = equality of values (integers, or floats that must match exactly; -0 == +0).
              custom = check_<out>(const Case&, std::string& msg) from reference.h.
  expect      (examples) hand-written expected outputs; `verify` checks them against the CPU reference.
  oracle      per test "cpu" (default) | "gpu" (expected values come from cuda/solution.cu).
  bench       {"bytes": expr, "flops": expr}, only on heavy tests.  Name of the benchmark = test name.
  bench_inout_ok  true: do not restore inout buffers between benchmark launches.
  sanitizers  subset of ["memcheck", "racecheck"] (memcheck always runs).
  timeout_s   whole-run timeout (default 30).
  host_memory (program) "pageable" | "pinned": how the harness allocates the host buffers passed to solve().
  limits      (program/design) {resource: expression}; resource in device_bytes_peak, allocations, pinned_host_bytes,
              h2d_bytes, d2h_bytes, d2d_bytes, memcpy_calls (leaked_bytes is always 0: a leak is its own verdict).
              Expressions use KB/MB/GB plus names test.cu exposes with arena::var("name", v); a limit whose names a
              test does not expose does not apply to that test.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARENA = ROOT / "arena"
PROBLEMS = ARENA / "problems"

CTYPES = {"float": "float", "double": "double", "int": "int", "unsigned int": "unsigned int",
          "int8_t": "int8_t", "uint8_t": "uint8_t", "int64_t": "int64_t", "half": "__half"}
INT_TYPES = {"int", "unsigned int", "int8_t", "uint8_t", "int64_t"}
ROLES = {"in", "out", "inout", "scalar"}
DIFFICULTIES = ["Easy", "Medium", "Hard"]
KINDS = ["kernel", "program", "design"]
SANITIZERS = ["memcheck", "racecheck"]
MAX_CUSTOM_ELEMS = 1_000_000
MAX_CUSTOM_CASES = 12
GENS = {"uniform": {"lo", "hi"}, "normal": {"mean", "std"}, "randint": {"lo", "hi"}, "arange": {"start", "step"},
        "const": {"value"}, "permutation": set(), "sorted_uniform": {"lo", "hi"}, "choice": {"values"},
        "custom": {"name"}}


class SpecError(ValueError):
    pass


# ----------------------------------------------------------------------------
# Safe expressions
# ----------------------------------------------------------------------------
_BIN = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod)


def _parse(expr: str) -> ast.AST:
    try:
        tree = ast.parse(str(expr).strip(), mode="eval")
    except SyntaxError as e:
        raise SpecError(f"bad expression {expr!r}: {e.msg}")
    for n in ast.walk(tree):
        ok = isinstance(n, (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.UnaryOp, ast.USub, ast.UAdd,
                            ast.BinOp, ast.Call) + _BIN)
        if isinstance(n, ast.Constant) and (isinstance(n.value, bool) or not isinstance(n.value, (int, float))):
            ok = False
        if isinstance(n, ast.Call):
            ok = isinstance(n.func, ast.Name) and n.func.id in ("min", "max") and not n.keywords and len(n.args) >= 2
        if isinstance(n, ast.Name) and n.id in ("min", "max"):
            ok = True
        if not ok:
            raise SpecError(f"expression {expr!r}: only names, numbers, + - * // / %, parentheses, min, max allowed")
    return tree


def expr_names(expr: str) -> set[str]:
    return {n.id for n in ast.walk(_parse(expr)) if isinstance(n, ast.Name) and n.id not in ("min", "max")}


def eval_expr(expr, env: dict, real: bool = False):
    """Evaluate a size (integer arithmetic, "/" is floor division) or, with real=True, a bench expression."""
    if isinstance(expr, (int, float)):
        return float(expr) if real else int(expr)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value) if real else (int(n.value) if float(n.value) == int(n.value) else n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise SpecError(f"expression {expr!r}: unknown name {n.id!r}")
            return float(env[n.id]) if real else int(env[n.id])
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Mod): return a % b
            if isinstance(n.op, ast.FloorDiv): return a // b
            if isinstance(n.op, ast.Div): return (a / b) if real else (a // b)
        if isinstance(n, ast.Call):
            args = [ev(x) for x in n.args]
            return min(args) if n.func.id == "min" else max(args)
        raise SpecError(f"bad expression {expr!r}")
    try:
        return ev(_parse(expr))
    except ZeroDivisionError:
        raise SpecError(f"expression {expr!r}: division by zero")


def cpp_expr(expr, prefix: str = "c.", real: bool = False) -> str:
    """Translate a validated expression to C++ (long long arithmetic, or double with real=True)."""
    if isinstance(expr, (int, float)):
        expr = repr(expr)
    ty = "double" if real else "long long"

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return f"({float(n.value)!r})" if real else f"{int(n.value)}LL"
        if isinstance(n, ast.Name):
            return f"(({ty}){prefix}{n.id})"
        if isinstance(n, ast.UnaryOp):
            return f"({'-' if isinstance(n.op, ast.USub) else '+'}{ev(n.operand)})"
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Div) and real: return f"({a} / {b})"
            if isinstance(n.op, ast.FloorDiv) and real: return f"std::floor({a} / {b})"
            if isinstance(n.op, ast.Mod) and real: return f"std::fmod({a}, {b})"
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "/", ast.Mod: "%"}[type(n.op)]
            return f"({a} {op} {b})"
        if isinstance(n, ast.Call):
            fn = "std::min" if n.func.id == "min" else "std::max"
            out = ev(n.args[0])
            for x in n.args[1:]:
                out = f"{fn}<{ty}>({out}, {ev(x)})"
            return out
        raise SpecError(f"bad expression {expr!r}")
    return ev(_parse(expr))


# ----------------------------------------------------------------------------
# Problem loading
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, d: Path):
        self.dir = d
        self.dirname = d.name
        self.meta = json.loads((d / "meta.json").read_text())
        self.slug = self.meta.get("slug", d.name.split("-", 1)[-1])
        self.id = int(self.meta.get("id", 0))

    kind = property(lambda s: s.meta.get("kind", "kernel"))
    title = property(lambda s: s.meta.get("title", s.slug))
    difficulty = property(lambda s: s.meta.get("difficulty", "Easy"))
    params = property(lambda s: s.meta.get("params", []))
    tests = property(lambda s: s.meta.get("tests", []))
    perf = property(lambda s: bool(s.meta.get("perf", s.difficulty in ("Medium", "Hard"))))
    timeout_s = property(lambda s: float(s.meta.get("timeout_s", 30)))
    sanitizers = property(lambda s: s.meta.get("sanitizers", ["memcheck"]))

    def lang_dir(self, lang: str) -> Path:
        return self.dir / lang

    def language_status(self, lang: str) -> dict:
        """Triage/config for one language.  Absent meta means 'full' when files exist."""
        cfg = (self.meta.get("languages") or {}).get(lang)
        files = bool(list((self.dir / lang).glob("starter.*")))
        if cfg is None:
            return {"status": "full" if files else "none", "reason": "", "perf": None,
                    "masked_memory": False, "note": ""}
        return {"status": cfg.get("status", "full" if files else "none"),
                "reason": cfg.get("reason", ""), "perf": cfg.get("perf"),
                "masked_memory": bool(cfg.get("masked_memory", False)),
                "note": cfg.get("note", "")}

    def languages(self) -> list[str]:
        from . import languages
        out = []
        for lang, info in languages.LANGUAGES.items():
            if self.language_status(lang)["status"] == "none":
                continue
            if list((self.dir / lang).glob("starter.*")):
                out.append(lang)
        return out

    def perf_for(self, lang: str) -> bool:
        """Whether this language ranks performance.

        CUDA keeps its historical behaviour (rank whenever a bench ran); Triton
        uses the triage's explicit perf flag, or, if absent, the presence of a
        Triton naive.  This is what makes 'perf: false when no naive below gold'
        possible per language.
        """
        if lang == "cuda":
            return True
        st = self.language_status(lang)
        if st.get("perf") is not None:
            return bool(st["perf"])
        return (self.dir / lang / "naive.py").exists()

    def timeout_for(self, lang: str) -> float:
        return self.timeout_s + (20.0 if lang == "triton" else 0.0)

    def approaches(self, lang: str) -> list[str]:
        """Approach files in presentation order: naive, solution, alt_*."""
        d = self.dir / lang
        files = [p.name for p in d.iterdir()] if d.is_dir() else []
        order = []
        for stem in ("naive", "solution"):
            order += [f for f in files if f.rsplit(".", 1)[0] == stem]
        order += sorted(f for f in files if f.startswith("alt_"))
        return order

    @property
    def array_params(self):
        return [p for p in self.params if p["role"] != "scalar"]

    @property
    def scalar_params(self):
        return [p for p in self.params if p["role"] == "scalar"]

    def reference_h(self) -> str:
        f = self.dir / "reference.h"
        return f.read_text() if f.exists() else ""


def problem_dirs() -> list[Path]:
    if not PROBLEMS.is_dir():
        return []
    return sorted(d for d in PROBLEMS.iterdir() if d.is_dir() and (d / "meta.json").exists())


def list_problems() -> list[Problem]:
    return [Problem(d) for d in problem_dirs()]


def find_problem(key) -> Problem:
    """Accept a slug, a number (1 / "031") or a directory name."""
    key = str(key).strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", key):
        raise KeyError(key)
    for d in problem_dirs():
        slug = d.name.split("-", 1)[-1]
        if key == d.name or key == slug or (key.isdigit() and int(key) == int(d.name.split("-", 1)[0])):
            return Problem(d)
    raise KeyError(key)


def load_tags() -> dict:
    try:
        return json.loads((ARENA / "tags.json").read_text()).get("tags", {})
    except Exception:
        return {}


def load_lists() -> list[dict]:
    try:
        return json.loads((ARENA / "lists.json").read_text()).get("lists", [])
    except Exception:
        return []


# ----------------------------------------------------------------------------
# Test materialization (Python side)
# ----------------------------------------------------------------------------
def param_by_name(problem: Problem, name: str) -> dict:
    for p in problem.params:
        if p["name"] == name:
            return p
    raise SpecError(f"unknown parameter {name!r}")


def default_check(problem: Problem) -> dict:
    return {"mode": "close", "atol": 1e-5, "rtol": 1e-5}


def check_for(problem: Problem, out: str) -> dict:
    """Effective check spec for one output."""
    chk = problem.meta.get("check") or default_check(problem)
    if "mode" in chk:
        spec = dict(chk)
    else:
        spec = dict(chk.get(out) or chk.get("*") or default_check(problem))
    spec.setdefault("mode", "close")
    if spec["mode"] == "close":
        spec.setdefault("atol", 1e-5)
        spec.setdefault("rtol", 1e-5)
    return spec


def seed_for(problem: Problem, test_index: int, param_index: int) -> int:
    return (problem.id * 7919 + test_index * 104729 + param_index * 1299709 + 12345) % (2 ** 32)


def resolve_test(problem: Problem, index: int, t: dict) -> dict:
    """Effective test: scalars (all known ones), literal data, per-param generator, bench, oracle."""
    scal = {}
    for p in problem.scalar_params:
        n = p["name"]
        if n in t.get("scalars", {}):
            scal[n] = t["scalars"][n]
    gens = {}
    for p in problem.array_params:
        if p["role"] in ("in", "inout"):
            gens[p["name"]] = (t.get("gen") or {}).get(p["name"]) or p.get("gen")
    return {"index": index, "name": t.get("name", f"Test {index + 1}"), "example": bool(t.get("example")),
            "heavy": bool(t.get("heavy")), "oracle": t.get("oracle", "cpu"), "scalars": scal,
            "data": t.get("data", {}), "expect": t.get("expect", {}), "gens": gens, "bench": t.get("bench")}


def resolved_tests(problem: Problem) -> list[dict]:
    return [resolve_test(problem, i, t) for i, t in enumerate(problem.tests)]


def _check_numbers(vals, ptype: str, what: str):
    if not isinstance(vals, list):
        raise SpecError(f"{what}: must be a JSON array of numbers")
    isint = ptype in INT_TYPES
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SpecError(f"{what}: values must be numbers")
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            raise SpecError(f"{what}: values must be finite")
        if isint and float(v) != int(v):
            raise SpecError(f"{what}: {ptype} values must be integers")


def sizes_for(problem: Problem, scalars: dict) -> dict:
    """Array sizes for a fully-known scalar environment."""
    return {p["name"]: eval_expr(p["size"], scalars) for p in problem.array_params}


def custom_tests_to_tests(problem: Problem, raw) -> list[dict]:
    """Validate UI-supplied custom tests ({name?, scalars, data}); returns resolved tests (no expect)."""
    if not isinstance(raw, list) or not raw:
        raise SpecError("custom_tests must be a non-empty list")
    if len(raw) > MAX_CUSTOM_CASES:
        raise SpecError(f"at most {MAX_CUSTOM_CASES} custom cases")
    out, used = [], set()
    for i, t in enumerate(raw):
        if not isinstance(t, dict):
            raise SpecError(f"case {i + 1}: must be an object")
        base = str(t.get("name") or f"Case {i + 1}")[:80]
        name, n = base, 2
        while name in used:
            name = f"{base[:76]} #{n}"
            n += 1
        used.add(name)
        scal_in = t.get("scalars") or {}
        data = t.get("data") or {}
        scal = {}
        for p in problem.scalar_params:
            n = p["name"]
            if n not in scal_in:
                raise SpecError(f"{name}: missing scalar {n!r}")
            v = scal_in[n]
            _check_numbers([v], p["type"], f"{name}: scalar {n}")
            scal[n] = v
        extra = set(scal_in) - {p["name"] for p in problem.scalar_params}
        if extra:
            raise SpecError(f"{name}: unknown scalar(s) {sorted(extra)}")
        try:
            sizes = sizes_for(problem, {k: v for k, v in scal.items()})
        except SpecError as e:
            raise SpecError(f"{name}: {e}")
        for p in problem.array_params:
            n = p["name"]
            if sizes[n] < 0 or sizes[n] > MAX_CUSTOM_ELEMS:
                raise SpecError(f"{name}: array {n} would have {sizes[n]} elements (limit {MAX_CUSTOM_ELEMS})")
            if p["role"] in ("in", "inout"):
                if n not in data:
                    raise SpecError(f"{name}: missing array {n!r}")
                _check_numbers(data[n], p["type"], f"{name}: array {n}")
                if len(data[n]) != sizes[n]:
                    raise SpecError(f"{name}: array {n} has {len(data[n])} values but its size expression "
                                    f"{p['size']!r} gives {sizes[n]} for these scalars")
        out.append({"index": i, "name": name, "example": True, "heavy": False, "oracle": "cpu", "scalars": scal,
                    "data": {k: data[k] for k in data if k in sizes}, "expect": {}, "gens": {}, "bench": None})
    return out


# ----------------------------------------------------------------------------
# Validation (used by `pz.py arena verify`)
# ----------------------------------------------------------------------------
def validate(problem: Problem, tags: dict, puzzle_ids: set[str], all_slugs: set[str]) -> tuple[list[str], list[str]]:
    errs: list[str] = []
    warns: list[str] = []
    m = problem.meta
    E, W = errs.append, warns.append

    def need(cond, msg):
        if not cond:
            E(msg)

    need(isinstance(m.get("id"), int), "id must be an integer")
    exp_dir = f"{int(m.get('id', 0)):03d}-{m.get('slug')}"
    need(problem.dirname == exp_dir, f"directory {problem.dirname!r} must be {exp_dir!r}")
    need(bool(m.get("title")), "title missing")
    need(m.get("difficulty") in DIFFICULTIES, f"difficulty must be one of {DIFFICULTIES}")
    need(m.get("kind", "kernel") in KINDS, f"kind must be one of {KINDS}")
    for lang, cfg in (m.get("languages") or {}).items():
        need(lang in ("cuda", "triton", "metal"), f"languages: unknown language {lang!r}")
        need(isinstance(cfg, dict), f"languages.{lang}: must be an object")
        if isinstance(cfg, dict):
            need(cfg.get("status", "full") in ("full", "adapted", "none"),
                 f"languages.{lang}.status must be full|adapted|none")
            if cfg.get("status") in ("adapted", "none"):
                need(bool(cfg.get("reason")), f"languages.{lang}: adapted/none needs a reason")
            for k in ("perf", "masked_memory"):
                need(k not in cfg or isinstance(cfg[k], bool), f"languages.{lang}.{k} must be a bool")
    for t in m.get("tags", []):
        need(t in tags, f"tag {t!r} not in arena/tags.json")
    need(bool(m.get("tags")), "at least one tag required")
    for pz in m.get("learn", []):
        need(pz in puzzle_ids, f"learn: unknown puzzle {pz!r}")
    for s in m.get("similar", []):
        if s not in all_slugs:
            E(f"similar: {s!r} does not exist")
    need(2 <= len(m.get("hints", [])) <= 4, "hints: 2-4 required")
    need("perf" not in m or isinstance(m["perf"], bool), "perf must be a bool")
    for s in m.get("sanitizers", []):
        need(s in SANITIZERS, f"sanitizers: {s!r} not one of {SANITIZERS}")
    need(isinstance(m.get("timeout_s", 30), (int, float)), "timeout_s must be a number")

    if problem.kind != "kernel":
        # hand-written test.cu problems: only the generic fields + program/design fields are validated here
        need(problem.kind != "program" or m.get("host_memory") in ("pageable", "pinned"),
             "program problems need \"host_memory\": \"pageable\" | \"pinned\"")
        for k, ex_ in (m.get("limits") or {}).items():
            try:
                expr_names(ex_)
            except SpecError as e:
                E(f"limits.{k}: {e}")
        need(len([t for t in problem.tests if t.get("example")]) >= 2, "at least 2 example tests (names must match test.cu)")
        need((problem.dir / "cuda" / "test.cu").exists(), "cuda/test.cu missing")
        need((problem.dir / "reference.h").exists(), "reference.h missing")
        return errs, warns

    # ---- params
    names = set()
    for p in problem.params:
        n = p.get("name", "")
        need(re.fullmatch(r"[A-Za-z_]\w*", n) is not None, f"param name {n!r} invalid")
        need(n not in names, f"duplicate param {n!r}")
        names.add(n)
        need(p.get("type") in CTYPES, f"param {n}: type must be one of {sorted(CTYPES)}")
        need(p.get("role") in ROLES, f"param {n}: role must be one of {sorted(ROLES)}")
    scal_names = {p["name"] for p in problem.scalar_params if "name" in p}
    for p in problem.scalar_params:
        need(p.get("type") in ("float", "double", "int", "unsigned int", "int64_t"),
             f"scalar {p['name']}: type must be float/double/int/unsigned int/int64_t")
    need(any(p["role"] in ("out", "inout") for p in problem.params), "at least one out/inout param required")
    customs = set()
    for p in problem.array_params:
        n = p["name"]
        need("size" in p, f"param {n}: size missing")
        try:
            bad = expr_names(p["size"]) - scal_names
            need(not bad, f"param {n}: size uses unknown names {sorted(bad)}")
            for s in p.get("shape", []):
                bad = expr_names(s) - scal_names
                need(not bad, f"param {n}: shape uses unknown names {sorted(bad)}")
            need(len(p.get("shape", [1, 1])) in (1, 2), f"param {n}: shape has 1 or 2 entries")
        except SpecError as e:
            E(f"param {n}: {e}")
        g = p.get("gen")
        if g:
            need(g.get("kind") in GENS, f"param {n}: unknown gen kind {g.get('kind')!r}")
            if g.get("kind") in GENS:
                need(set(g) - {"kind"} == GENS[g["kind"]], f"param {n}: gen {g['kind']} needs keys {sorted(GENS[g['kind']])}")
            if g.get("kind") == "custom":
                customs.add(g["name"])
    ref = problem.reference_h()
    need((problem.dir / "reference.h").exists(), "reference.h missing")
    need(re.search(r"\binline\s+void\s+reference\s*\(", ref) is not None, "reference.h must define `inline void reference(...)`")
    for c in customs:
        need(re.search(rf"\bgen_{c}\s*\(", ref) is not None, f"reference.h must define gen_{c}(Case&, std::mt19937&)")

    # ---- check
    chk = m.get("check") or default_check(problem)
    outs = [p["name"] for p in problem.params if p["role"] in ("out", "inout")]
    specs = {}
    if "mode" in chk:
        specs = {o: chk for o in outs}
    else:
        for o in outs:
            s = chk.get(o) or chk.get("*")
            need(s is not None, f"check: no spec for output {o!r} (add it or \"*\")")
            if s:
                specs[o] = s
    for o, s in specs.items():
        need(s.get("mode") in ("close", "exact", "custom"), f"check[{o}]: mode must be close|exact|custom")
        if s.get("mode") == "custom":
            need(re.search(rf"\bcheck_{o}\s*\(", ref) is not None, f"reference.h must define check_{o}(const Case&, std::string&)")

    # ---- tests
    tests = problem.tests
    ex = [t for t in tests if t.get("example")]
    need(len(ex) >= 2, "at least 2 example tests required")
    small = [t for t in tests if not t.get("example") and not t.get("heavy")]
    need(len(small) >= 3, "at least 3 non-example, non-heavy (edge/small) tests required")
    heavy_bench = [t for t in tests if t.get("heavy") and t.get("bench")]
    need(len(heavy_bench) >= 1, "at least 1 heavy test with a bench is required")
    if problem.perf:
        need(len(heavy_bench) >= 1, "perf problems need a heavy bench test")
    seen_heavy = False
    seen_nonex = False
    order_bad = False
    for t in tests:
        if t.get("example") and seen_nonex:
            order_bad = True
        if not t.get("example"):
            seen_nonex = True
        if t.get("heavy"):
            seen_heavy = True
        elif seen_heavy:
            order_bad = True
    if order_bad:
        W("test order should be: examples, small/edge, heavy")
    sol_exists = (problem.dir / "cuda" / "solution.cu").exists()
    names_seen = set()
    for i, t in enumerate(tests):
        tn = t.get("name", f"#{i}")
        pre = f"test {tn!r}: "
        need(tn not in names_seen, pre + "duplicate test name")
        names_seen.add(tn)
        for k, v in (t.get("scalars") or {}).items():
            need(k in scal_names, pre + f"unknown scalar {k!r}")
            if k in scal_names:
                try:
                    _check_numbers([v], param_by_name(problem, k)["type"], pre + f"scalar {k}")
                except SpecError as e:
                    E(str(e))
        for p in problem.scalar_params:
            if p["name"] not in (t.get("scalars") or {}) and not p.get("derived"):
                E(pre + f"scalar {p['name']!r} missing (mark it \"derived\": true if a custom generator sets it)")
        for k in (t.get("data") or {}):
            need(k in names and param_by_name(problem, k)["role"] in ("in", "inout"), pre + f"data key {k!r} is not an in/inout array")
        for k in (t.get("expect") or {}):
            need(k in names and param_by_name(problem, k)["role"] in ("out", "inout"), pre + f"expect key {k!r} is not an out/inout array")
        for k in (t.get("gen") or {}):
            need(k in names, pre + f"gen override for unknown param {k!r}")
        need(t.get("oracle", "cpu") in ("cpu", "gpu"), pre + "oracle must be cpu|gpu")
        if t.get("oracle") == "gpu":
            need(sol_exists, pre + "gpu oracle needs cuda/solution.cu")
        if t.get("bench"):
            need(bool(t.get("heavy")), pre + "bench only allowed on heavy tests")
            for k in ("bytes", "flops"):
                try:
                    eval_expr(t["bench"].get(k, 0), {n: 1 for n in scal_names}, real=True)
                except SpecError as e:
                    E(pre + f"bench.{k}: {e}")
        for p in problem.array_params:
            n = p["name"]
            if p["role"] in ("in", "inout"):
                has = n in (t.get("data") or {}) or (t.get("gen") or {}).get(n) or p.get("gen")
                need(bool(has), pre + f"no data or generator for input {n!r}")
        if t.get("example"):
            for p in problem.array_params:
                if p["role"] in ("in", "inout"):
                    need(p["name"] in (t.get("data") or {}), pre + f"example needs literal data for {p['name']!r}")
                if p["role"] in ("out", "inout"):
                    need(p["name"] in (t.get("expect") or {}), pre + f"example needs expect for {p['name']!r}")
        # sizes of literals (when all scalars are known)
        sc = t.get("scalars") or {}
        if scal_names <= set(sc) | {p["name"] for p in problem.scalar_params if p.get("derived") and p["name"] in sc}:
            try:
                sizes = sizes_for(problem, sc)
                for src in ("data", "expect"):
                    for k, vals in (t.get(src) or {}).items():
                        if k in sizes:
                            _check_numbers(vals, param_by_name(problem, k)["type"], pre + f"{src}.{k}")
                            need(len(vals) == sizes[k], pre + f"{src}.{k} has {len(vals)} values, size {param_by_name(problem, k)['size']!r} = {sizes[k]}")
                if not t.get("example") and not t.get("heavy"):
                    for k, sz in sizes.items():
                        if sz > 2_000_000:
                            W(pre + f"non-heavy test with {sz} elements in {k} (sanitizers will be slow)")
                for p in problem.array_params:
                    if p.get("shape") and len(p["shape"]) == 2:
                        r, c = (eval_expr(s, sc) for s in p["shape"])
                        need(r * c == sizes[p["name"]], pre + f"shape of {p['name']} ({r}x{c}) != size {sizes[p['name']]}")
            except SpecError as e:
                E(pre + str(e))
    return errs, warns
