"""Generate the C++ test driver for a kernel-kind problem (CUDA and the Triton exporter).

The normal driver layout (see docs/ARENA_PLAN.md 3.4):

    harness + std headers
    struct Case                       one vector per array param, one field per scalar
    namespace arena_refh { reference.h }
    namespace ref { oracle.cu }       only when some test uses the gpu oracle
    arena_Ctx + accessors             device buffers; accessors keep user macros away from driver code
    arena_run(Case&, opts)            upload -> solve -> compare -> guards -> bench   (generated)
    one materialize function per test, main()
    #include "user_kernel.cu"         the user's code (LAST, so a user `#define N` cannot break the driver)
    arena_user_solve / arena_ref_solve   the only code that names `solve`

`generate(..., export=True)` emits the same driver with a different main and an
export branch in arena_run: it writes each test's inputs/expected values to a
cache directory (raw .bin + test.json + test.case) instead of running a user
solution.  The same generated arena_compare/check_<out> code is used by
`--check <test_dir>` to test a Python driver's output.  The normal
`generate(...)` output is byte-identical to the original generator.
"""
from __future__ import annotations

import re

from . import spec
from .spec import CTYPES, Problem, cpp_expr

DTYPES = {"float": "float32", "double": "float64", "int": "int32", "unsigned int": "uint32",
          "int8_t": "int8", "uint8_t": "uint8", "int64_t": "int64", "half": "float16"}
TOKENS = {"float": "f32", "double": "f64", "int": "i32", "unsigned int": "u32",
          "int8_t": "i8", "uint8_t": "u8", "int64_t": "i64", "half": "f16"}
GEN_IDS = {"uniform": 0, "normal": 1, "randint": 2, "arange": 3, "const": 4, "permutation": 5, "sorted_uniform": 6}


def _cstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _num_list(vals, ptype) -> str:
    if ptype in spec.INT_TYPES:
        return " ".join(str(int(v)) for v in vals)
    return " ".join(repr(float(v)) for v in vals)


def _lit(v, ptype) -> str:
    if ptype in spec.INT_TYPES:
        return f"{int(v)}" + ("LL" if ptype == "int64_t" else "")
    return f"{float(v)!r}"


def _ct(p) -> str:
    return CTYPES[p["type"]]


# ----------------------------------------------------------------------------
# Shared emission helpers.  The order and text of these lines is what the
# normal CUDA driver has always contained; compare_cuda.py checks it.
# ----------------------------------------------------------------------------
def _emit_includes(w, export: bool = False):
    w('#include "harness.cuh"')
    for h in ("cuda_fp16.h", "cuda_bf16.h", "mma.h", "cooperative_groups.h", "cstdint", "cstddef", "cfloat",
              "climits", "cmath", "cstdio", "string", "numeric", "map", "set", "unordered_map", "limits", "array",
              "memory", "iostream", "cassert", "utility"):
        w(f"#include <{h}>")
    if export:
        for h in ("fstream", "filesystem", "sstream", "iomanip"):
            w(f"#include <{h}>")


def _emit_case_struct(w, problem: Problem):
    P, scal, arrs = problem.params, problem.scalar_params, problem.array_params
    w("// ---- Case: one vector per array parameter, one field per scalar ------------------------------")
    w("struct Case {")
    for p in scal:
        w(f"    {_ct(p)} {p['name']} = 0;")
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] == "in":
            w(f"    std::vector<{t}> {n};")
        elif p["role"] == "out":
            w(f"    std::vector<{t}> {n}_exp, {n}_got;")
        else:
            w(f"    std::vector<{t}> {n}, {n}_exp, {n}_got;   // {n} = the input")
    w("};")


def _emit_refh_oracle(w, problem: Problem, has_oracle: bool):
    w("// ---- reference.h (CPU reference, optional custom checkers / generators) ------------------------")
    w("namespace arena_refh {")
    w('#include "reference.h"')
    w("}")
    w("")
    if has_oracle:
        w("// ---- GPU oracle: the official solution, compiled into its own namespace ----------------------")
        w("namespace ref {")
        w('#include "oracle.cu"')
        w("}")
        w("")


def _emit_helpers(w):
    w(r'''// ---- helpers --------------------------------------------------------------------------------
template <class T> static T arena_cast(double d) {
    if constexpr (std::is_same<T, __half>::value) return __float2half((float)d);
    else if constexpr (std::is_floating_point<T>::value) return (T)d;
    else return (T)llround(d);
}
template <class T> static std::vector<T> arena_parse(const char* s) {
    std::vector<T> v;
    char* e = nullptr;
    for (;;) {
        while (*s == ' ' || *s == '\n') ++s;
        if (!*s) break;
        if constexpr (std::is_integral<T>::value) v.push_back((T)strtoll(s, &e, 10));
        else v.push_back(arena_cast<T>(strtod(s, &e)));
        if (e == s) throw pz::Failure("internal: bad literal data", false);
        s = e;
    }
    return v;
}
static void arena_need(const char* what, size_t got, long long want) {
    if ((long long)got != want)
        throw pz::Failure(std::string("internal: array ") + what + " has " + std::to_string(got) +
                          " elements but its size expression gives " + std::to_string(want), false);
}
template <class T> static void arena_fill(std::vector<T>& v, int kind, unsigned seed, double a, double b) {
    std::mt19937 g(seed);
    size_t n = v.size();
    switch (kind) {
        case 0: { std::uniform_real_distribution<double> d(a, b); for (auto& x : v) x = arena_cast<T>(d(g)); break; }
        case 1: { std::normal_distribution<double> d(a, b); for (auto& x : v) x = arena_cast<T>(d(g)); break; }
        case 2: { std::uniform_int_distribution<long long> d((long long)a, (long long)b); for (auto& x : v) x = arena_cast<T>((double)d(g)); break; }
        case 3: { for (size_t i = 0; i < n; ++i) v[i] = arena_cast<T>(a + b * (double)i); break; }
        case 4: { for (auto& x : v) x = arena_cast<T>(a); break; }
        case 5: { for (size_t i = 0; i < n; ++i) v[i] = arena_cast<T>((double)i);
                  for (size_t i = n; i > 1; --i) { size_t j = g() % i; std::swap(v[i - 1], v[j]); } break; }
        case 6: { std::uniform_real_distribution<double> d(a, b); std::vector<double> t(n); for (auto& x : t) x = d(g);
                  std::sort(t.begin(), t.end()); for (size_t i = 0; i < n; ++i) v[i] = arena_cast<T>(t[i]); break; }
    }
}
template <class T> static void arena_choice(std::vector<T>& v, unsigned seed, const std::vector<double>& vals) {
    std::mt19937 g(seed);
    for (auto& x : v) x = arena_cast<T>(vals[g() % vals.size()]);
}
struct ArenaOpts {
    std::string name;
    bool oracle_gpu = false, bench = false;
    double bytes = 0, flops = 0;
    std::function<void()> set_expect;   // examples: install the hand-written expected outputs into *_got
};
''')


def _emit_ctx(w, problem: Problem, has_oracle: bool):
    P, arrs = problem.params, problem.array_params
    w("// ---- device buffers + accessors -------------------------------------------------------------")
    w("struct arena_Ctx {")
    w("    Case* c;")
    for p in arrs:
        w(f"    std::unique_ptr<pz::DBuf<{_ct(p)}>> d_{p['name']};")
    w("};")
    for p in P:
        n, t = p["name"], _ct(p)
        if p["role"] == "scalar":
            w(f"static {t} arena_s_{n}(arena_Ctx& x) {{ return x.c->{n}; }}")
        elif p["role"] == "in":
            w(f"static const {t}* arena_p_{n}(arena_Ctx& x) {{ return x.d_{n}->ptr(); }}")
        else:
            w(f"static {t}* arena_p_{n}(arena_Ctx& x) {{ return x.d_{n}->ptr(); }}")
    w("static void arena_user_solve(arena_Ctx& x);   // defined after the user's code")
    if has_oracle:
        w("static void arena_ref_solve(arena_Ctx& x);")
    w("")


def _emit_alloc(w, problem: Problem, ctxname: str, srcprefix: str = "c.", indent: str = "    "):
    for p in problem.array_params:
        n, t = p["name"], _ct(p)
        size = cpp_expr(p["size"], srcprefix)
        if p["role"] in ("in", "inout"):
            w(f"{indent}{ctxname}.d_{n}.reset(new pz::DBuf<{t}>({srcprefix}{n}));")
        else:
            w(f"{indent}{ctxname}.d_{n}.reset(new pz::DBuf<{t}>((size_t)({size})));")
            w(f"{indent}{ctxname}.d_{n}->fill_bytes(0x7F);   // 'uninitialized' output: huge, not nearly zero")


def _emit_compare(w, problem: Problem):
    def shape_rc(p, prefix="c."):
        sh = p.get("shape")
        if sh and len(sh) == 2:
            return cpp_expr(sh[0], prefix), cpp_expr(sh[1], prefix)
        return "1", "-1"

    w("static void arena_compare(Case& c, const std::string& pre) {")
    for p in problem.array_params:
        if p["role"] == "in":
            continue
        n = p["name"]
        chk = spec.check_for(problem, n)
        r, cc = shape_rc(p)
        if chk["mode"] == "close" or chk["mode"] == "exact":
            atol, rtol = (chk.get("atol", 1e-5), chk.get("rtol", 1e-5)) if chk["mode"] == "close" else (0.0, 0.0)
            w(f"    pz::expect_close(pre + \"{n}\", c.{n}_got, c.{n}_exp, (int)({r}), (int)({cc}), {float(atol)!r}, {float(rtol)!r});")
        else:
            w(f"    {{ std::string msg; bool ok = arena_refh::check_{n}(c, msg);")
            w(f"      pz::expect_custom(pre + \"{n}\", ok, msg, c.{n}_got, c.{n}_exp, (int)({r}), (int)({cc})); }}")
    w("}")
    w("")


def _emit_expected(w, problem: Problem, has_oracle: bool, indent: str = "    "):
    arrs = problem.array_params
    P = problem.params
    w(f"{indent}// 3. expected values")
    w(f"{indent}auto fill_cpu = [&](Case& k) {{")
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] == "out":
            w(f"{indent}    k.{n}_exp.assign((size_t)({cpp_expr(p['size'], 'k.')}), (({t})0));")
        elif p["role"] == "inout":
            w(f"{indent}    k.{n}_exp = k.{n};")
    ref_args = []
    for p in P:
        n = p["name"]
        if p["role"] == "scalar":
            ref_args.append(f"k.{n}")
        elif p["role"] == "in":
            ref_args.append(f"k.{n}.data()")
        else:
            ref_args.append(f"k.{n}_exp.data()")
    w(f"{indent}    arena_refh::reference({', '.join(ref_args)});")
    w(f"{indent}}};")
    if has_oracle:
        w(f"{indent}auto fill_gpu = [&](Case& k) {{")
        w(f"{indent}    arena_Ctx r; r.c = &k;")
        _emit_alloc(w, problem, "r", "k.", indent)
        w(f"{indent}    arena_ref_solve(r);")
        w(f"{indent}    pz::sync(\"the reference solution\");")
        for p in arrs:
            if p["role"] != "in":
                w(f"{indent}    k.{p['name']}_exp = r.d_{p['name']}->host();")
        w(f"{indent}}};")
        w(f"{indent}if (o.oracle_gpu) fill_gpu(c); else fill_cpu(c);")
    else:
        w(f"{indent}fill_cpu(c);")


def _emit_case_body(w, problem: Problem, t: dict):
    P, arrs = problem.params, problem.array_params
    for p in problem.scalar_params:
        n = p["name"]
        if n in t["scalars"]:
            w(f"    c.{n} = {_lit(t['scalars'][n], p['type'])};")
    called = set()
    for pi, p in enumerate(P):
        if p["role"] not in ("in", "inout"):
            continue
        n, tt = p["name"], _ct(p)
        if n in t["data"]:
            w(f"    c.{n} = arena_parse<{tt}>({_cstr(_num_list(t['data'][n], p['type']))});")
            continue
        g = t["gens"].get(n)
        if g is None:
            raise spec.SpecError(f"test {t['name']!r}: no data or generator for {n!r}")
        if g["kind"] == "custom":
            if g["name"] in called:
                continue
            users = [q["name"] for q in arrs if q["role"] in ("in", "inout") and (t["gens"].get(q["name"]) or {}).get("name") == g["name"]
                     and (t["gens"].get(q["name"]) or {}).get("kind") == "custom"]
            if all(u in t["data"] for u in users):
                called.add(g["name"])
                continue
            called.add(g["name"])
            w(f"    {{ std::mt19937 rng({spec.seed_for(problem, t['index'], pi)}u); arena_refh::gen_{g['name']}(c, rng); }}")
            continue
        w(f"    c.{n}.resize((size_t)({cpp_expr(p['size'])}));")
        seed = f"{spec.seed_for(problem, t['index'], pi)}u"
        if g["kind"] == "choice":
            vals = ", ".join(repr(float(v)) for v in g["values"])
            w(f"    arena_choice(c.{n}, {seed}, {{{vals}}});")
        else:
            a, b = {"uniform": ("lo", "hi"), "normal": ("mean", "std"), "randint": ("lo", "hi"),
                    "arange": ("start", "step"), "const": ("value", None), "permutation": (None, None),
                    "sorted_uniform": ("lo", "hi")}[g["kind"]]
            av = float(g[a]) if a else 0.0
            bv = float(g[b]) if b else 0.0
            w(f"    arena_fill(c.{n}, {GEN_IDS[g['kind']]}, {seed}, {av!r}, {bv!r});")


def _emit_stub_solve(w, problem: Problem):
    args = []
    for p in problem.params:
        t = _ct(p)
        if p["role"] == "in":
            args.append(f"const {t}* {p['name']}")
        elif p["role"] in ("out", "inout"):
            args.append(f"{t}* {p['name']}")
        else:
            args.append(f"{t} {p['name']}")
    w(f"void solve({', '.join(args)}) {{}}")
    w("")


def _emit_test_functions(w, problem: Problem, tests: list[dict], has_oracle: bool):
    for t in tests:
        w(f"// {t['name']}")
        w(f"static void arena_t{t['index']}() {{")
        w("    Case c;")
        _emit_case_body(w, problem, t)
        w("    ArenaOpts o;")
        w(f"    o.name = {_cstr(t['name'])};")
        if t["oracle"] == "gpu" and has_oracle:
            w("    o.oracle_gpu = true;")
        if t["bench"]:
            w("    o.bench = true;")
            if t["bench"].get("bytes") is not None:
                w(f"    o.bytes = {cpp_expr(t['bench']['bytes'], real=True)};")
            if t["bench"].get("flops") is not None:
                w(f"    o.flops = {cpp_expr(t['bench']['flops'], real=True)};")
        if t["expect"]:
            w("    o.set_expect = [&c] {")
            for p in problem.array_params:
                if p["name"] in t["expect"]:
                    w(f"        c.{p['name']}_got = arena_parse<{_ct(p)}>({_cstr(_num_list(t['expect'][p['name']], p['type']))});")
            w("    };")
        w("    arena_run(c, o);")
        w("}")
        w("")


# ----------------------------------------------------------------------------
# Normal CUDA driver
# ----------------------------------------------------------------------------
def generate(problem: Problem, tests: list[dict], has_oracle: bool, export: bool = False) -> str:
    if export:
        return _generate_export(problem, tests, has_oracle)

    P, arrs = problem.params, problem.array_params
    out: list[str] = []
    w = out.append

    w(f"// Generated by arena_engine.gen_cuda for problem {problem.id:03d} {problem.slug}. Do not edit.")
    _emit_includes(w)
    w("")
    _emit_case_struct(w, problem)
    w("")
    _emit_refh_oracle(w, problem, has_oracle)
    _emit_helpers(w)
    _emit_ctx(w, problem, has_oracle)

    args_user = ", ".join(f"arena_{'s' if p['role'] == 'scalar' else 'p'}_{p['name']}(x)" for p in P)
    w("// ---- one test: upload -> solve -> expected -> compare -> guards -> bench -----------------------")
    _emit_compare(w, problem)

    def shape_rc(p, prefix="c."):
        sh = p.get("shape")
        if sh and len(sh) == 2:
            return cpp_expr(sh[0], prefix), cpp_expr(sh[1], prefix)
        return "1", "-1"

    w("static void arena_run(Case& c, const ArenaOpts& o) {")
    w("    // 1. record parameters and show the (small) inputs")
    for p in problem.scalar_params:
        n = p["name"]
        if p["type"] in ("float", "double"):
            w(f"    pz::param(\"{n}\", pz::fmt_num((double)c.{n}));")
        else:
            w(f"    pz::param(\"{n}\", std::to_string((long long)c.{n}));")
    for p in arrs:
        if p["role"] in ("in", "inout"):
            r, cc = shape_rc(p)
            w(f"    arena_need(\"{p['name']}\", c.{p['name']}.size(), {cpp_expr(p['size'])});")
            w(f"    pz::show(\"{p['name']}\", c.{p['name']}, (int)({r}), (int)({cc}));")
    w("    // 2. upload and run the user's solve()")
    w("    arena_Ctx x; x.c = &c;")
    _emit_alloc(w, problem, "x")
    w("    arena_user_solve(x);")
    w("    pz::sync(\"solve()\");")
    _emit_expected(w, problem, has_oracle)
    w("    // 4. download the user's outputs and compare")
    for p in arrs:
        if p["role"] != "in":
            w(f"    c.{p['name']}_got = x.d_{p['name']}->host();")
    w("    arena_compare(c, \"\");")
    for p in arrs:
        if p["role"] != "in":
            w(f"    pz::check_guards(*x.d_{p['name']}, \"{p['name']}\");")
    w("    // 5. maintainer self-tests (pz.py arena verify)")
    w("    if (o.set_expect && pz::has_flag(\"--selftest\")) {")
    w("        Case saved = c;")
    w("        o.set_expect();")
    w("        arena_compare(c, \"reference self-test: \");")
    w("        c = saved;")
    w("    }")
    if has_oracle:
        w("    if (pz::has_flag(\"--cross-oracle\") && !o.oracle_gpu && !o.bench) {")
        w("        Case k = c;")
        w("        fill_gpu(k);")
        w("        // the GPU oracle plays the role of 'got', the CPU reference the expected values")
        for p in arrs:
            if p["role"] != "in":
                w(f"        k.{p['name']}_got = k.{p['name']}_exp; k.{p['name']}_exp = c.{p['name']}_exp;")
        w("        arena_compare(k, \"oracle agreement: \");")
        w("    }")
    w("    // 6. benchmark")
    w("    if (o.bench) {")
    inouts = [p for p in arrs if p["role"] == "inout"]
    if inouts and not problem.meta.get("bench_inout_ok"):
        for p in inouts:
            w(f"        pz::DBuf<{_ct(p)}> pristine_{p['name']}(c.{p['name']});")
        w("        std::function<void()> before = [&] {")
        for p in inouts:
            n = p["name"]
            w(f"            cudaMemcpy(x.d_{n}->ptr(), pristine_{n}.ptr(), c.{n}.size() * sizeof(c.{n}[0]), cudaMemcpyDeviceToDevice);")
        w("        };")
    else:
        w("        std::function<void()> before = nullptr;")
    w("        pz::bench(o.name, o.bytes, o.flops, [&] { arena_user_solve(x); }, -1, before);")
    w("    }")
    w("}")
    w("")

    w("// ---- tests: one function each ------------------------------------------------------------------")
    _emit_test_functions(w, problem, tests, has_oracle)

    w("int main(int argc, char** argv) {")
    for t in tests:
        w(f"    pz::add_test({_cstr(t['name'])}, 1, arena_t{t['index']}, {'true' if t['heavy'] else 'false'}, {'true' if t['example'] else 'false'});")
    w("    return pz::run_all(argc, argv);")
    w("}")
    w("")
    w("// ---- the user's code (last, so its macros cannot affect the driver) ---------------------------------")
    w('#include "user_kernel.cu"')
    w("")
    w("static void arena_user_solve(arena_Ctx& x) { solve(" + args_user + "); }")
    if has_oracle:
        w("static void arena_ref_solve(arena_Ctx& x) { ref::solve(" + args_user + "); }")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------
# Export driver: same Case/generators/reference/oracle/arena_compare, different
# arena_run branch and main.  It writes raw .bin + test.json + test.case and
# can check a Python driver's `*_got.bin` with the same C++ check code.
# ----------------------------------------------------------------------------
def _generate_export(problem: Problem, tests: list[dict], has_oracle: bool) -> str:
    P, scal, arrs = problem.params, problem.scalar_params, problem.array_params
    out: list[str] = []
    w = out.append

    w(f"// Generated by arena_engine.gen_cuda (export mode) for problem {problem.id:03d} {problem.slug}. Do not edit.")
    _emit_includes(w, export=True)
    w("")
    _emit_case_struct(w, problem)
    w("")
    _emit_refh_oracle(w, problem, has_oracle)
    _emit_helpers(w)
    _emit_ctx(w, problem, has_oracle)
    _emit_compare(w, problem)

    def shape_rc(p, prefix="c."):
        sh = p.get("shape")
        if sh and len(sh) == 2:
            return cpp_expr(sh[0], prefix), cpp_expr(sh[1], prefix)
        return "1", "-1"

    # ---- export globals and file helpers
    w("// ---- export state -------------------------------------------------------------------------")
    w("static std::string arena_export_dir;")
    w("static size_t arena_export_max_bytes = 256ull * 1024 * 1024;")
    w("static bool arena_export_force = false;")
    w("static int arena_export_index = 0;")
    w("static bool arena_export_example = false;")
    w("static bool arena_export_heavy = false;")
    w("")
    w(r'''template <class T> static const char* arena_dtype();
template <> const char* arena_dtype<float>() { return "float32"; }
template <> const char* arena_dtype<double>() { return "float64"; }
template <> const char* arena_dtype<int>() { return "int32"; }
template <> const char* arena_dtype<unsigned int>() { return "uint32"; }
template <> const char* arena_dtype<int8_t>() { return "int8"; }
template <> const char* arena_dtype<uint8_t>() { return "uint8"; }
template <> const char* arena_dtype<int64_t>() { return "int64"; }
template <> const char* arena_dtype<__half>() { return "float16"; }
template <class T> static const char* arena_token();
template <> const char* arena_token<float>() { return "f32"; }
template <> const char* arena_token<double>() { return "f64"; }
template <> const char* arena_token<int>() { return "i32"; }
template <> const char* arena_token<unsigned int>() { return "u32"; }
template <> const char* arena_token<int8_t>() { return "i8"; }
template <> const char* arena_token<uint8_t>() { return "u8"; }
template <> const char* arena_token<int64_t>() { return "i64"; }
template <> const char* arena_token<__half>() { return "f16"; }

template <class T>
static void arena_write_bin(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw pz::Failure("cannot write " + path, false);
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
    if (!f) throw pz::Failure("short write " + path, false);
}
template <class T>
static void arena_read_bin(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw pz::Failure("missing data file " + path, false);
    std::streamsize bytes = f.tellg();
    if (bytes != (std::streamsize)(v.size() * sizeof(T)))
        throw pz::Failure("wrong size for " + path + ": " + std::to_string((long long)bytes) + " bytes; expected " +
                          std::to_string((long long)(v.size() * sizeof(T))), false);
    f.seekg(0);
    if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()), bytes);
    if (!f) throw pz::Failure("short read " + path, false);
}
static std::string arena_join(const std::vector<std::string>& v, const char* sep = ",") {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += sep; s += v[i]; }
    return s;
}
''')

    # ---- expected-size helper
    w("// ---- expected sizes, used before deciding whether to write bins -------------------------------")
    w("static void arena_export_resize_expected(Case& c) {")
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] == "out":
            w(f"    c.{n}_exp.assign((size_t)({cpp_expr(p['size'], 'c.')}), (({t})0));")
        elif p["role"] == "inout":
            w(f"    c.{n}_exp = c.{n};")
    w("}")
    w("")
    w("static size_t arena_export_nbytes(const Case& c) {")
    w("    size_t n = 0;")
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] in ("in", "inout"):
            w(f"    n += c.{n}.size() * sizeof({t});")
        if p["role"] in ("out", "inout"):
            w(f"    n += c.{n}_exp.size() * sizeof({t});")
    w("    return n;")
    w("}")
    w("")

    # ---- header/case writer
    w("static void arena_export_write(Case& c, const ArenaOpts& o, size_t nbytes, bool cached) {")
    w("    std::filesystem::create_directories(arena_export_dir);")
    w("    if (cached) {")
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] == "in":
            w(f'        arena_write_bin(arena_export_dir + "/{n}.bin", c.{n});')
        elif p["role"] == "out":
            w(f'        arena_write_bin(arena_export_dir + "/{n}_exp.bin", c.{n}_exp);')
        else:
            w(f'        arena_write_bin(arena_export_dir + "/{n}_in.bin", c.{n});')
            w(f'        arena_write_bin(arena_export_dir + "/{n}_exp.bin", c.{n}_exp);')
    w("    }")
    # test.case
    w('    { std::ofstream f(arena_export_dir + "/test.case");')
    w('      if (!f) throw pz::Failure("cannot write test.case", false);')
    for p in scal:
        n, t = p["name"], p["type"]
        if t in ("float", "double"):
            w(f'      f << "scalar {n} {TOKENS[t]} " << std::setprecision({9 if t == "float" else 17}) << (double)c.{n} << "\\n";')
        elif t == "unsigned int":
            w(f'      f << "scalar {n} {TOKENS[t]} " << (unsigned long long)c.{n} << "\\n";')
        else:
            w(f'      f << "scalar {n} {TOKENS[t]} " << (long long)c.{n} << "\\n";')
    for p in arrs:
        n, t = p["name"], _ct(p)
        if p["role"] == "in":
            w(f'      f << "array {n} in {TOKENS[p["type"]]} " << c.{n}.size() << " {n}.bin - -\\n";')
        elif p["role"] == "out":
            w(f'      f << "array {n} out {TOKENS[p["type"]]} " << c.{n}_exp.size() << " - {n}_exp.bin {n}_got.bin\\n";')
        else:
            w(f'      f << "array {n} inout {TOKENS[p["type"]]} " << c.{n}.size() << " {n}_in.bin {n}_exp.bin {n}_got.bin\\n";')
    w("    }")
    # test.json
    w('    { std::ofstream f(arena_export_dir + "/test.json");')
    w('      if (!f) throw pz::Failure("cannot write test.json", false);')
    w('      f << "{\\n  \\"schema\\": 1,\\n";')
    w(f'      f << "  \\"index\\": " << arena_export_index << ",\\n";')
    w(f'      f << "  \\"name\\": " << pz::jstr(o.name) << ",\\n";')
    w(f'      f << "  \\"example\\": " << (arena_export_example ? "true" : "false") << ",\\n";')
    w(f'      f << "  \\"heavy\\": " << (arena_export_heavy ? "true" : "false") << ",\\n";')
    w(f'      f << "  \\"oracle\\": " << (o.oracle_gpu ? "\\"gpu\\"" : "\\"cpu\\"") << ",\\n";')
    w('      f << "  \\"bench\\": ";')
    w('      if (o.bench) f << "{\\"bytes\\": " << std::setprecision(17) << o.bytes << ", \\"flops\\": " << o.flops << "},\\n";')
    w('      else f << "null,\\n";')
    w('      f << "  \\"scalars\\": {";')
    sep = ""
    for p in scal:
        n, t = p["name"], p["type"]
        w(f'      f << "{sep}\\"{n}\\": ";')
        if t in ("float", "double"):
            w(f'      f << std::setprecision({9 if t == "float" else 17}) << (double)c.{n};')
        elif t == "unsigned int":
            w(f'      f << (unsigned long long)c.{n};')
        else:
            w(f'      f << (long long)c.{n};')
        sep = ", "
    w('      f << "},\\n";')
    w('      f << "  \\"arrays\\": {";')
    for i, p in enumerate(arrs):
        n, t = p["name"], _ct(p)
        pre = "" if i == 0 else ", "
        role = p["role"]
        if role == "in":
            w(f'      f << "{pre}\\"{n}\\": {{\\"role\\": \\"in\\", \\"dtype\\": \\"{DTYPES[p["type"]]}\\", \\"nbytes\\": " << c.{n}.size() * sizeof({t}) << ", \\"input\\": \\"{n}.bin\\"}}";')
        elif role == "out":
            w(f'      f << "{pre}\\"{n}\\": {{\\"role\\": \\"out\\", \\"dtype\\": \\"{DTYPES[p["type"]]}\\", \\"nbytes\\": " << c.{n}_exp.size() * sizeof({t}) << ", \\"expected\\": \\"{n}_exp.bin\\"}}";')
        else:
            w(f'      f << "{pre}\\"{n}\\": {{\\"role\\": \\"inout\\", \\"dtype\\": \\"{DTYPES[p["type"]]}\\", \\"nbytes\\": " << c.{n}.size() * sizeof({t}) << ", \\"input\\": \\"{n}_in.bin\\", \\"expected\\": \\"{n}_exp.bin\\"}}";')
    w('      f << "},\\n";')
    w('      f << "  \\"shapes\\": {";')
    for i, p in enumerate(arrs):
        n = p["name"]
        r, cc = shape_rc(p)
        pre = "" if i == 0 else ", "
        vec = f"c.{n}" if p["role"] == "in" else f"c.{n}_exp"
        w(f'      f << "{pre}\\"{n}\\": [" << (int)({r}) << ", " << ((int)({cc}) < 0 ? (long long){vec}.size() : (long long)({cc})) << "]";')
    w('      f << "},\\n";')
    w('      pz::Current cur; pz::cur() = &cur;')
    for p in scal:
        n = p["name"]
        if p["type"] in ("float", "double"):
            w(f'      pz::param("{n}", pz::fmt_num((double)c.{n}));')
        else:
            w(f'      pz::param("{n}", std::to_string((long long)c.{n}));')
    for p in arrs:
        if p["role"] in ("in", "inout"):
            r, cc = shape_rc(p)
            w(f'      pz::show("{p["name"]}", c.{p["name"]}, (int)({r}), (int)({cc}));')
    w('      f << "  \\"params\\": [" << arena_join(cur.params) << "],\\n";')
    w('      f << "  \\"shows\\": [" << arena_join(cur.shows) << "],\\n";')
    w('      pz::cur() = nullptr;')
    w('      f << "  \\"nbytes\\": " << nbytes << ",\\n";')
    w('      f << "  \\"cached\\": " << (cached ? "true" : "false") << "\\n}\\n";')
    w("    }")
    w(f'    std::cout << "test " << arena_export_index << " " << pz::jstr(o.name) << " " << nbytes << (cached ? " cached" : " runtime") << std::endl;')
    w("}")
    w("")

    # ---- export run (fill expected, decide cache, write)
    w("static void arena_export_run(Case& c, const ArenaOpts& o) {")
    w("    arena_export_resize_expected(c);")
    w("    size_t nbytes = arena_export_nbytes(c);")
    w("    bool cached = nbytes <= arena_export_max_bytes || arena_export_force;")
    w("    if (cached) {")
    _emit_expected(w, problem, has_oracle, "        ")
    w("    }")
    w("    arena_export_write(c, o, nbytes, cached);")
    w("}")
    w("")

    # ---- check mode
    w("// ---- check mode: load a Case from test.case and run the SAME C++ checks -----------------------")
    w("static int arena_check_main(const std::string& dir) {")
    w("    try {")
    w("        Case c;")
    w('        std::ifstream f(dir + "/test.case");')
    w('        if (!f) throw pz::Failure("missing " + dir + "/test.case", false);')
    w("        std::string tag;")
    w('        while (f >> tag) {')
    w('            if (tag == "scalar") {')
    w("                std::string name, tok, value; f >> name >> tok >> value;")
    for p in scal:
        n, t = p["name"], p["type"]
        parse = "std::stod(value)" if t in ("float", "double") else ("std::stoull(value)" if t == "unsigned int" else "std::stoll(value)")
        w(f'                if (name == "{n}") c.{n} = ({_ct(p)}){parse};')
        if t != "float" and t != "double" and t != "unsigned int":
            w(f'                else if (name == "{n}") c.{n} = (long long){parse};')
    w("            } else if (tag == \"array\") {")
    w("                std::string name, role, tok, inf, expf, gotf; size_t count = 0;")
    w("                f >> name >> role >> tok >> count >> inf >> expf >> gotf;")
    for p in arrs:
        n, t = p["name"], _ct(p)
        w(f'                if (name == "{n}") {{')
        if p["role"] == "in":
            w(f"                    c.{n}.resize(count);")
            w(f'                    if (inf != "-") arena_read_bin(dir + "/" + inf, c.{n});')
        elif p["role"] == "out":
            w(f"                    c.{n}_exp.resize(count); c.{n}_got.resize(count);")
            w(f'                    if (expf != "-") arena_read_bin(dir + "/" + expf, c.{n}_exp);')
            w(f'                    if (gotf != "-") arena_read_bin(dir + "/" + gotf, c.{n}_got);')
        else:
            w(f"                    c.{n}.resize(count); c.{n}_exp.resize(count); c.{n}_got.resize(count);")
            w(f'                    if (inf != "-") arena_read_bin(dir + "/" + inf, c.{n});')
            w(f'                    if (expf != "-") arena_read_bin(dir + "/" + expf, c.{n}_exp);')
            w(f'                    if (gotf != "-") arena_read_bin(dir + "/" + gotf, c.{n}_got);')
        w("                }")
    w("            }")
    w("        }")
    w("        pz::Current cur; pz::cur() = &cur;")
    w('        arena_compare(c, "");')
    w("        pz::cur() = nullptr;")
    w('        std::cout << "@@CHECK {\\"checks\\":[" << arena_join(cur.checks) << "]}" << std::endl;')
    w("        return cur.passed ? 0 : 1;")
    w("    } catch (const std::exception& e) {")
    w('        std::cout << "@@CHECK {\\"error\\":" << pz::jstr(e.what()) << "}" << std::endl;')
    w("        return 2;")
    w("    }")
    w("}")
    w("")

    # ---- arena_run with export branch
    args_user = ", ".join(f"arena_{'s' if p['role'] == 'scalar' else 'p'}_{p['name']}(x)" for p in P)
    w("static void arena_run(Case& c, const ArenaOpts& o) {")
    w("    // 1. record parameters and show the (small) inputs")
    for p in problem.scalar_params:
        n = p["name"]
        if p["type"] in ("float", "double"):
            w(f"    pz::param(\"{n}\", pz::fmt_num((double)c.{n}));")
        else:
            w(f"    pz::param(\"{n}\", std::to_string((long long)c.{n}));")
    for p in arrs:
        if p["role"] in ("in", "inout"):
            r, cc = shape_rc(p)
            w(f"    arena_need(\"{p['name']}\", c.{p['name']}.size(), {cpp_expr(p['size'])});")
            w(f"    pz::show(\"{p['name']}\", c.{p['name']}, (int)({r}), (int)({cc}));")
    w("    if (!arena_export_dir.empty()) { arena_export_run(c, o); return; }")
    w("    // 2. upload and run the user's solve()")
    w("    arena_Ctx x; x.c = &c;")
    _emit_alloc(w, problem, "x")
    w("    arena_user_solve(x);")
    w("    pz::sync(\"solve()\");")
    _emit_expected(w, problem, has_oracle)
    w("    // 4. download the user's outputs and compare")
    for p in arrs:
        if p["role"] != "in":
            w(f"    c.{p['name']}_got = x.d_{p['name']}->host();")
    w("    arena_compare(c, \"\");")
    for p in arrs:
        if p["role"] != "in":
            w(f"    pz::check_guards(*x.d_{p['name']}, \"{p['name']}\");")
    w("}")
    w("")

    _emit_stub_solve(w, problem)
    _emit_test_functions(w, problem, tests, has_oracle)

    # ---- main
    w("int main(int argc, char** argv) {")
    w("    std::string out, only, check;")
    w("    bool examples = false;")
    w("    for (int i = 1; i < argc; ++i) {")
    w("        std::string a = argv[i];")
    w('        if (a == "--out" && i + 1 < argc) out = argv[++i];')
    w('        else if (a == "--only" && i + 1 < argc) only = argv[++i];')
    w('        else if (a == "--check" && i + 1 < argc) check = argv[++i];')
    w('        else if (a == "--max-bytes" && i + 1 < argc) arena_export_max_bytes = (size_t)std::stoull(argv[++i]);')
    w('        else if (a == "--force") arena_export_force = true;')
    w('        else if (a == "--examples") examples = true;')
    w("    }")
    w("    if (!check.empty()) return arena_check_main(check);")
    w("    if (out.empty()) { std::cerr << \"usage: export --out DIR [--max-bytes N] [--force] [--examples] [--only NAME] | --check TEST_DIR\\n\"; return 2; }")
    w("    try {")
    for t in tests:
        cond = []
        if not t["example"]:
            cond.append("!examples")
        cond.append(f'only.empty() || only == {_cstr(t["name"])}')
        idx = t["index"]
        w(f'        if ({" && ".join(cond)}) {{')
        w(f'            const std::string final_dir = out + "/tests/{idx:03d}";')
        w(f'            const std::string tmp_dir = final_dir + ".tmp";')
        w('            std::filesystem::remove_all(tmp_dir);')
        w('            arena_export_dir = tmp_dir;')
        w(f'            arena_export_index = {idx}; arena_export_example = {"true" if t["example"] else "false"}; arena_export_heavy = {"true" if t["heavy"] else "false"};')
        w(f'            arena_t{idx}();')
        w('            std::filesystem::remove_all(final_dir);')
        w('            std::filesystem::rename(tmp_dir, final_dir);')
        w('        }')
    w("    } catch (const std::exception& e) { if (!arena_export_dir.empty()) std::filesystem::remove_all(arena_export_dir); std::cerr << \"export failed: \" << e.what() << \"\\n\"; return 2; }")
    w("    return 0;")
    w("}")
    w("")
    w("static void arena_user_solve(arena_Ctx& x) { solve(" + args_user + "); }")
    if has_oracle:
        w("static void arena_ref_solve(arena_Ctx& x) { ref::solve(" + args_user + "); }")
    return "\n".join(out) + "\n"
