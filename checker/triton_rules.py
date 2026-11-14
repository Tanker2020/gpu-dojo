"""Static rules for Triton submissions, written with Python's `ast` (never regexes on the text).

A puzzle's meta.json lists rules, each `{"kind": ..., "desc": "...", ...}`; `check_rules(meta, code)` returns
`[{"desc", "ok", "message"?, "line"?}]` like the CUDA rules. A violated rule halves the score and the puzzle is not
solved, as for CUDA. These rules stop the shortcuts that would make a puzzle pointless (computing the answer with a torch
operation instead of a kernel). They are a guard rail, not a sandbox: the code runs with your permissions.

Kinds:
  jit_kernel      at least one function is decorated with @triton.jit; "names" lists functions that must be.
  forbid_calls    "calls": dotted names (glob, e.g. "torch.*") and ".method" names, looked for in `scope`
                  ("host" = code outside @triton.jit functions, the default; "jit"; "any"). "@tensor_methods" stands for the
                  usual torch tensor math methods (add, mul, sum, copy_, fill_ ...). "except": dotted names (glob) that stay
                  allowed although a pattern matches, e.g. ["torch.empty", "torch.zeros"] to allow scratch buffers.
  host_tensor_math  in host code, no arithmetic on the tensor parameters named in "tensors", and no assignment into them.
  masked_memory   every tl.load / tl.store inside a jit function passes a `mask=` that is not a constant. It is syntactic:
                  a mask that is always true (e.g. `x >= 0`) passes, so it is a reminder, not a bounds proof.
  autotuned_kernel  the function "name" carries @triton.autotune(configs=..., key=[...]) and @triton.jit; configs (a literal list
                  or a name bound to one) has at least "min_configs" entries, and key names every argument in "key".
  dot_ieee        every tl.dot inside a jit function passes input_precision="ieee" (no TF32 or tf32x3 path).
  load_other      every masked tl.load inside a jit function also passes `other=` (the value masked lanes get). Used where
                  the masked lanes take part in the result (sums, scans), since Triton leaves them undefined otherwise.
  atomic_writes_only  every tl.store / tl.atomic_* whose pointer derives from a parameter in "ptrs" is one of "allow"
                  (default ["tl.atomic_add"]); pointers are followed through assignments and into jit helpers. Syntactic.
  requires_calls  each name in "calls" (dotted, e.g. "tl.program_id") is called somewhere in `scope` (default "jit").
  forbid_imports  imports are limited to "allow" (top-level module names).

Arena-only rule kinds (the puzzle rule sets do not use them):
  host_methods     in host code, a call `x.m(...)` where x is not a module name is allowed only when m is in "allow"
                   (pure shape queries / scratch allocations).  Kernel launches `k[grid](...)` are not method calls.
  host_no_dunder   no dunder attribute (`x.__add__`, `x.__dict__`, ...) anywhere in host code.
  torch_cuda_calls only the dotted `torch.cuda.*` queries/synchronizers in "allow" may be called.
  host_tensor_taint  expression-level taint.  A tensor expression is an expression containing a name tainted from the
                   "tensors" parameters, except inside a safe metadata/scalar query (`X.shape`, `X.shape[i]`, `X.ndim`,
                   `X.dtype`, `X.device`, `X.size()`, `X.stride()`, `X.numel()`, `X.dim()`, `X.element_size()`,
                   `X.is_contiguous()`, `X.data_ptr()`).  Names are tainted by assignment (including tuple unpacking and
                   walrus), loop/comprehension targets, with-as, function/lambda defaults, and host parameters at a call
                   site that passes a tensor expression; a host function object used other than as a direct call or
                   `k[grid]` taints all of its parameters.  A call to an in-file host function/lambda is itself a tensor
                   expression when a returned or yielded value is one (followed to a fixed point; aliases count).
                   In host code a BinOp/UnaryOp/BoolOp/Compare/Subscript/
                   AugAssign on a tensor expression, iterating over one, or passing one to a call other than a kernel
                   launch, an in-file host helper, an allowed allocation/query, len or isinstance is a violation.
                   Scalar arithmetic on Python ints (N, M, BLOCK) stays allowed.
"""
from __future__ import annotations

import ast
import fnmatch

HOST_MODULES = {"triton", "tl", "torch", "math"}
HOST_METHODS = ["size", "stride", "numel", "dim", "element_size", "is_contiguous", "data_ptr",
                "new_empty", "new_zeros"]
TORCH_CUDA_CALLS = ["synchronize", "current_device", "device_count", "is_available",
                    "get_device_properties", "current_stream"]
FORBIDDEN_TENSOR_ATTRS = {"data", "T", "mT", "real", "imag"}
SAFE_TENSOR_ATTRS = {"shape", "device", "dtype", "ndim", "layout", "is_cuda", "requires_grad", "grad_fn", "names"}

TENSOR_METHODS = [
    "add", "add_", "sub", "sub_", "mul", "mul_", "div", "div_", "true_divide", "floor_divide", "addcmul", "addcdiv", "addmm",
    "copy_", "fill_", "zero_", "clone", "neg", "abs", "exp", "log", "sqrt", "rsqrt", "pow", "sum", "mean", "prod", "max", "min", "cumsum",
    "matmul", "mm", "bmm", "dot", "softmax", "relu", "clamp", "where", "masked_fill", "index_add_", "scatter_add_", "put_",
    "apply_", "map_", "tolist", "numpy", "cpu", "item", "new_empty", "new_zeros", "new_ones", "new_full", "new_tensor",
]
ESCAPES = ["exec", "eval", "compile", "__import__", "importlib.*", "ctypes.*", "subprocess.*", "os.system", "os.popen", "builtins.*",
           "getattr", "setattr", "delattr", "vars", "globals", "locals", "operator.*", ".__getattribute__", ".__getitem__", ".__setitem__"]


def _canon(dotted: str) -> str:
    if dotted == "triton.language" or dotted.startswith("triton.language."):
        return "tl" + dotted[len("triton.language"):]
    return dotted


class _Names:
    """Import aliases of a file: local name -> dotted module path."""

    def __init__(self, tree: ast.AST):
        self.alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.alias[a.asname] = a.name
                    else:
                        self.alias[a.name.split(".")[0]] = a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for a in node.names:
                    self.alias[a.asname or a.name] = node.module + "." + a.name
        # Plain re-bindings such as `mm = torch.matmul` or `f = getattr`: the local name stands for the dotted one.
        # Two passes let a re-binding of a re-binding resolve. Names bound to anything else are left alone.
        modules = {v.split(".")[0] for v in self.alias.values()} | {"getattr", "setattr", "delattr", "vars", "globals", "locals", "exec", "eval", "compile", "__import__"}
        for _ in range(2):
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, (ast.Attribute, ast.Name)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    d = self.dotted(node.value)
                    if d and d.split(".")[0] in modules | {"tl"}:
                        for t in targets:
                            if isinstance(t, ast.Name) and t.id != d:
                                self.alias[t.id] = d

    def dotted(self, node: ast.AST) -> str | None:
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            head = self.alias.get(node.id, node.id)
            return _canon(".".join([head] + parts[::-1]))
        return None


def _is_jit_decorator(names: _Names, dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return names.dotted(target) == "triton.jit"


class _Scopes:
    """Splits the tree into jit functions and host code."""

    def __init__(self, tree: ast.Module, names: _Names):
        self.names = names
        self.jit: list[ast.FunctionDef] = []
        self.host_nodes: list[ast.AST] = []        # top-level statements and non-jit functions, jit bodies cut out
        self.all_funcs: list[ast.FunctionDef] = []
        self._split(tree)

    def _split(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.all_funcs.append(node)
                if any(_is_jit_decorator(self.names, d) for d in node.decorator_list):
                    self.jit.append(node)
        jit_ids = {id(f) for f in self.jit}

        def collect(node):
            for ch in ast.iter_child_nodes(node):
                if id(ch) in jit_ids:
                    continue
                self.host_nodes.append(ch)
                collect(ch)
        collect(tree)

    def host_walk(self):
        yield from self.host_nodes

    def jit_walk(self):
        for f in self.jit:
            yield from ast.walk(f)


def _expand(calls: list[str]) -> list[str]:
    out = []
    for c in calls:
        out += ["." + m for m in TENSOR_METHODS] if c == "@tensor_methods" else ESCAPES if c == "@escapes" else [c]
    return out


def _call_matches(names: _Names, call: ast.Call, patterns: list[str]) -> str | None:
    f = call.func
    d = names.dotted(f)
    if d:
        for p in patterns:
            if not p.startswith(".") and fnmatch.fnmatchcase(d, p):
                return d
    if isinstance(f, ast.Attribute):
        for p in patterns:
            if p.startswith(".") and f.attr == p[1:]:
                return "." + f.attr + "()"
    return None


def _rule_jit_kernel(rule, tree, names, sc):
    if not sc.jit:
        return False, "No function is decorated with @triton.jit. The kernel must be a @triton.jit function.", None
    want = rule.get("names") or []
    have = {f.name for f in sc.jit}
    for n in want:
        if n not in have:
            return False, f"`{n}` must be a function decorated with @triton.jit.", None
    return True, "", None


def _rule_forbid_calls(rule, tree, names, sc):
    pats = _expand(rule.get("calls", []))
    allowed = rule.get("except", [])
    scope = rule.get("scope", "host")
    nodes = sc.host_walk() if scope == "host" else sc.jit_walk() if scope == "jit" else list(sc.host_walk()) + list(sc.jit_walk())
    for n in nodes:
        if isinstance(n, ast.Call):
            m = _call_matches(names, n, pats)
            if m and not any(fnmatch.fnmatchcase(m, e) for e in allowed):
                return False, f"line {n.lineno}: {m} is not allowed here.", n.lineno
    return True, "", None


def _is_tensor_expr(node: ast.AST, tensors: set[str]) -> bool:
    while isinstance(node, ast.Subscript):
        node = node.value
    return isinstance(node, ast.Name) and node.id in tensors


def _rule_host_tensor_math(rule, tree, names, sc):
    tensors = set(rule.get("tensors", []))
    for n in sc.host_walk():
        if isinstance(n, ast.BinOp) and (_is_tensor_expr(n.left, tensors) or _is_tensor_expr(n.right, tensors)):
            return False, f"line {n.lineno}: arithmetic on a tensor in Python. The kernel must do the arithmetic.", n.lineno
        if isinstance(n, ast.UnaryOp) and not isinstance(n.op, ast.Not) and _is_tensor_expr(n.operand, tensors):
            return False, f"line {n.lineno}: arithmetic on a tensor in Python. The kernel must do the arithmetic.", n.lineno
        if isinstance(n, ast.AugAssign) and _is_tensor_expr(n.target, tensors):
            return False, f"line {n.lineno}: Python changes a tensor. Only the kernel may write the output.", n.lineno
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Subscript) and _is_tensor_expr(t, tensors):
                    return False, f"line {n.lineno}: Python writes into a tensor. Only the kernel may write the output.", n.lineno
    return True, "", None


def _is_module_base(node: ast.AST, names: _Names) -> bool:
    d = names.dotted(node)
    if not d:
        return False
    head = d.split(".")[0]
    return head in HOST_MODULES or names.alias.get(head, "").split(".")[0] in HOST_MODULES


def _rule_host_methods(rule, tree, names, sc):
    allow = set(rule.get("allow", HOST_METHODS))
    for n in sc.host_walk():
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        if _is_module_base(n.func.value, names):
            continue
        m = n.func.attr
        if m not in allow:
            return False, (f"line {n.lineno}: `.{m}()` is not allowed in Python host code; only pure shape queries "
                           f"and scratch allocations may be called on a tensor."), n.lineno
    return True, "", None


def _rule_host_no_dunder(rule, tree, names, sc):
    for n in sc.host_walk():
        if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            return False, f"line {n.lineno}: dunder attribute `{n.attr}` is not allowed in host code.", n.lineno
    return True, "", None


def _rule_torch_cuda_calls(rule, tree, names, sc):
    allow = set(rule.get("allow", TORCH_CUDA_CALLS))
    for n in sc.host_walk():
        if not isinstance(n, ast.Call):
            continue
        d = names.dotted(n.func) or ""
        if d.startswith("torch.cuda."):
            tail = d[len("torch.cuda."):]
            if tail not in allow:
                return False, (f"line {n.lineno}: `{d}` is not one of the allowed torch.cuda queries/synchronizers "
                               f"({', '.join(sorted(allow))})."), n.lineno
    return True, "", None


SAFE_QUERY_ATTRS = {"shape", "ndim", "dtype", "device"}
SAFE_QUERY_METHODS = {"size", "stride", "numel", "dim", "element_size", "is_contiguous", "data_ptr"}
SAFE_QUERY_CALLS = {"torch.numel", "len", "isinstance"}
ALLOW_TENSOR_CALLS = {
    "torch.empty", "torch.zeros", "torch.ones", "torch.full",
    "torch.empty_like", "torch.zeros_like", "torch.ones_like", "torch.full_like",
    "torch.arange", "torch.tensor", "torch.device", "torch.finfo", "torch.iinfo", "torch.numel",
    "len", "isinstance",
}
ALLOW_TENSOR_METHODS = {"new_empty", "new_zeros"}


def _safe_query(node: ast.AST, names: _Names) -> bool:
    """Metadata/scalar queries: their result is untainted even though X is a tensor."""
    if isinstance(node, ast.Attribute):
        if node.attr in SAFE_QUERY_ATTRS:
            return True
        return _safe_query(node.value, names)
    if isinstance(node, ast.Subscript):
        return _safe_query(node.value, names)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in SAFE_QUERY_METHODS:
            return True
        return (names.dotted(node.func) or "") in SAFE_QUERY_CALLS
    return False


def _tensor_expr(node: ast.AST | None, tainted: set[str], names: _Names,
                 returning: set[str] = frozenset()) -> bool:
    """An expression containing a tainted name or a call to an in-file host function that returns/yields
    one, except inside a safe query subtree."""
    if node is None or _safe_query(node, names):
        return False
    if isinstance(node, ast.Name):
        return node.id in tainted
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in returning:
        return True
    return any(_tensor_expr(ch, tainted, names, returning) for ch in ast.iter_child_nodes(node))


def _own_walk(fn: ast.AST):
    """Nodes of a function's own body (nested functions, lambdas and classes are separate)."""
    stack = [fn]
    while stack:
        n = stack.pop()
        yield n
        for ch in ast.iter_child_nodes(n):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            stack.append(ch)


def _return_exprs(fn):
    """Values a host function or lambda returns/yields."""
    if isinstance(fn, ast.Lambda):
        yield fn.body
        return
    for n in _own_walk(fn):
        if isinstance(n, ast.Return) and n.value is not None:
            yield n.value
        elif isinstance(n, (ast.Yield, ast.YieldFrom)) and n.value is not None:
            yield n.value


def _fn_params(fn):
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    return (pos, a.vararg.arg if a.vararg else None,
            [x.arg for x in a.kwonlyargs], a.kwarg.arg if a.kwarg else None)


def _fn_defaults(fn):
    a = fn.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    start = len(pos) - len(a.defaults)
    for i, d in enumerate(a.defaults):
        if d is not None:
            yield pos[start + i], d
    for name, d in zip([x.arg for x in a.kwonlyargs], a.kw_defaults):
        if d is not None:
            yield name, d


def _rule_host_tensor_taint(rule, tree, names, sc):
    tainted = set(rule.get("tensors", []))
    returning: set[str] = set()
    host_funcs: dict[str, list] = {}
    for n in sc.host_walk():
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            host_funcs.setdefault(n.name, []).append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and isinstance(n.value, ast.Lambda):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                for x in _binding_names(t):
                    host_funcs.setdefault(x, []).append(n.value)

    # `h = fa` makes h another name for the same in-file function.
    alias_changed = True
    while alias_changed:
        alias_changed = False
        for n in sc.host_walk():
            if not isinstance(n, (ast.Assign, ast.AnnAssign)):
                continue
            if not isinstance(n.value, ast.Name) or n.value.id not in host_funcs:
                continue
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id not in host_funcs:
                    host_funcs[t.id] = list(host_funcs[n.value.id])
                    alias_changed = True
    host_names = set(host_funcs)

    def texpr(node):
        return _tensor_expr(node, tainted, names, returning)

    def add(src):
        changed = False
        for x in src:
            if x and x not in tainted:
                tainted.add(x)
                changed = True
        return changed

    def all_params(fn):
        pos, vararg, kwonly, kwarg = _fn_params(fn)
        return pos + kwonly + [x for x in (vararg, kwarg) if x]

    def target_add(target):
        return add(_binding_names(target))

    def taint_call(call: ast.Call, fn) -> bool:
        pos, vararg, kwonly, kwarg = _fn_params(fn)
        every = all_params(fn)
        changed = False
        for i, arg in enumerate(call.args):
            expr = arg.value if isinstance(arg, ast.Starred) else arg
            if not texpr(expr):
                continue
            if isinstance(arg, ast.Starred):
                changed |= add(every)
            elif i < len(pos):
                changed |= add([pos[i]])
            elif vararg:
                changed |= add([vararg])
            else:
                changed |= add(every)
        for kw in call.keywords:
            if not texpr(kw.value):
                continue
            if kw.arg is None:
                changed |= add(every)
            elif kw.arg in pos or kw.arg in kwonly:
                changed |= add([kw.arg])
            elif kwarg:
                changed |= add([kwarg])
            else:
                changed |= add(every)
        return changed

    # Name loads of host function objects that are not a direct call and not a
    # kernel-launch grid are conservative: taint every parameter.
    direct, grid = set(), set()
    for n in sc.host_walk():
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Name) and n.func.id in host_names:
            direct.add(id(n.func))
        elif isinstance(n.func, ast.Subscript):
            for x in ast.walk(n.func.slice):
                if isinstance(x, ast.Name) and x.id in host_names:
                    grid.add(id(x))

    changed = True
    while changed:
        changed = False
        # A host function whose return/yield is a tensor expression makes its calls tensor expressions.
        for name, fns in host_funcs.items():
            if name in returning:
                continue
            if any(texpr(v) for fn in fns for v in _return_exprs(fn)):
                returning.add(name)
                changed = True
        # defaults
        for fns in host_funcs.values():
            for fn in fns:
                for pname, d in _fn_defaults(fn):
                    if texpr(d):
                        changed |= add([pname])
        # conservative function-object use
        for n in sc.host_walk():
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in host_names:
                if id(n) not in direct and id(n) not in grid:
                    for fn in host_funcs[n.id]:
                        changed |= add(all_params(fn))
        # bindings
        for n in sc.host_walk():
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                if texpr(n.value):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    for t in targets:
                        changed |= target_add(t)
            elif isinstance(n, ast.NamedExpr):
                if texpr(n.value):
                    changed |= target_add(n.target)
            elif isinstance(n, ast.AugAssign):
                if texpr(n.value) or texpr(n.target):
                    changed |= target_add(n.target)
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                if texpr(n.iter):
                    changed |= target_add(n.target)
            elif isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                for gen in n.generators:
                    if texpr(gen.iter):
                        changed |= target_add(gen.target)
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for item in n.items:
                    if item.optional_vars is not None and texpr(item.context_expr):
                        changed |= target_add(item.optional_vars)
        # call sites to host functions
        for n in sc.host_walk():
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in host_names:
                for fn in host_funcs[n.func.id]:
                    changed |= taint_call(n, fn)

    jit_names = {f.name for f in sc.jit}

    def call_allowed(call: ast.Call) -> bool:
        func = call.func
        if isinstance(func, ast.Subscript):
            base = func.value
            if isinstance(base, ast.Name) and base.id in jit_names:
                return True
            if isinstance(base, ast.Attribute) and base.attr in jit_names:
                return True
            return False
        if isinstance(func, ast.Name) and func.id in host_names:
            return True
        d = names.dotted(func) or ""
        if d in ALLOW_TENSOR_CALLS:
            return True
        return isinstance(func, ast.Attribute) and func.attr in ALLOW_TENSOR_METHODS

    for n in sc.host_walk():
        if isinstance(n, ast.BinOp):
            if texpr(n.left) or texpr(n.right):
                return False, f"line {n.lineno}: Python may not compute with a problem tensor (aliases count). The kernel must do the arithmetic.", n.lineno
        elif isinstance(n, ast.UnaryOp):
            if texpr(n.operand):
                return False, f"line {n.lineno}: Python may not apply a unary operation to a problem tensor.", n.lineno
        elif isinstance(n, ast.BoolOp):
            if any(texpr(x) for x in n.values):
                return False, f"line {n.lineno}: Python may not combine a problem tensor in a boolean expression.", n.lineno
        elif isinstance(n, ast.Compare):
            if texpr(n.left) or any(texpr(x) for x in n.comparators):
                return False, f"line {n.lineno}: Python may not compare a problem tensor (aliases count).", n.lineno
        elif isinstance(n, ast.Subscript):
            if _safe_query(n, names):
                continue
            if texpr(n.value) or texpr(n.slice):
                return False, f"line {n.lineno}: Python may not index a problem tensor or a container holding one.", n.lineno
        elif isinstance(n, ast.AugAssign):
            if texpr(n.target) or texpr(n.value):
                return False, f"line {n.lineno}: Python may not update a problem tensor; only the kernel may write it.", n.lineno
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            if texpr(n.iter):
                return False, f"line {n.lineno}: Python may not iterate over a problem tensor.", n.lineno
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if any(texpr(g.iter) for g in n.generators):
                return False, f"line {n.lineno}: Python may not iterate over a problem tensor in a comprehension.", n.lineno
        elif isinstance(n, ast.Call):
            exprs = [a.value if isinstance(a, ast.Starred) else a for a in n.args]
            exprs += [k.value for k in n.keywords]
            if any(texpr(x) for x in exprs) and not call_allowed(n):
                f = names.dotted(n.func) or getattr(n.func, "id", None) or "this call"
                return False, (f"line {n.lineno}: Python may not pass a problem tensor to `{f}`; "
                               f"only a kernel launch, a host helper, an allowed allocation, len or isinstance is allowed."), n.lineno
        if isinstance(n, ast.Attribute) and texpr(n.value) \
                and n.attr not in SAFE_TENSOR_ATTRS and n.attr not in HOST_METHODS:
            return False, f"line {n.lineno}: `.{n.attr}` is not an allowed tensor query in Python host code.", n.lineno
    return True, "", None


def _rule_masked_memory(rule, tree, names, sc):
    for n in sc.jit_walk():
        if not isinstance(n, ast.Call):
            continue
        d = names.dotted(n.func)
        if d not in ("tl.load", "tl.store"):
            continue
        mask_pos = 1 if d == "tl.load" else 2
        mask = next((k.value for k in n.keywords if k.arg == "mask"), None)
        if mask is None and len(n.args) > mask_pos:
            mask = n.args[mask_pos]
        if mask is None:
            return False, f"line {n.lineno}: {d} has no mask.", n.lineno
        if isinstance(mask, ast.Constant):
            return False, f"line {n.lineno}: the mask of {d} is the constant {mask.value!r}, so it masks nothing.", n.lineno
    return True, "", None


def _rule_load_other(rule, tree, names, sc):
    for n in sc.jit_walk():
        if not isinstance(n, ast.Call) or names.dotted(n.func) != "tl.load":
            continue
        has_mask = any(k.arg == "mask" for k in n.keywords) or len(n.args) > 1
        has_other = any(k.arg == "other" for k in n.keywords) or len(n.args) > 2
        if has_mask and not has_other:
            return False, f"line {n.lineno}: this masked tl.load has no other=, so its masked lanes hold undefined values.", n.lineno
    return True, "", None


def _module_list(tree: ast.Module, node: ast.AST):
    """A literal list, or a module-level name bound to one; None when it cannot be counted (e.g. a comprehension)."""
    if isinstance(node, (ast.List, ast.Tuple)):
        return node.elts
    if isinstance(node, ast.Name):
        for st in tree.body:
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == node.id for t in st.targets):
                return _module_list(tree, st.value) if isinstance(st.value, (ast.List, ast.Tuple)) else None
    return None


def _rule_autotuned_kernel(rule, tree, names, sc):
    name = rule["name"]
    fn = next((f for f in sc.all_funcs if f.name == name), None)
    if fn is None:
        return False, f"There is no function `{name}`.", None
    if not any(_is_jit_decorator(names, d) for d in fn.decorator_list):
        return False, f"`{name}` must be decorated with @triton.jit.", fn.lineno
    at = next((d for d in fn.decorator_list if isinstance(d, ast.Call) and names.dotted(d.func) == "triton.autotune"), None)
    if at is None:
        return False, f"`{name}` must be decorated with @triton.autotune(configs=..., key=[...]).", fn.lineno
    kw = {k.arg: k.value for k in at.keywords}
    configs = kw.get("configs", at.args[0] if at.args else None)
    key = kw.get("key", at.args[1] if len(at.args) > 1 else None)
    elts = _module_list(tree, configs) if configs is not None else None
    want = rule.get("min_configs", 2)
    if configs is None or (elts is not None and len(elts) < want):
        return False, f"line {at.lineno}: autotune needs at least {want} triton.Config entries to choose from.", at.lineno
    if not isinstance(key, (ast.List, ast.Tuple)):
        return False, f"line {at.lineno}: autotune needs key=[...] as a list of argument names.", at.lineno
    got = {e.value for e in key.elts if isinstance(e, ast.Constant)}
    missing = [k for k in rule.get("key", []) if k not in got]
    if missing:
        return False, f"line {at.lineno}: the autotune key must name {', '.join(missing)}, so a new size is tuned again.", at.lineno
    return True, "", None


def _rule_dot_ieee(rule, tree, names, sc):
    for n in sc.jit_walk():
        if isinstance(n, ast.Call) and names.dotted(n.func) == "tl.dot":
            v = next((k.value for k in n.keywords if k.arg == "input_precision"), None)
            if not (isinstance(v, ast.Constant) and v.value == "ieee"):
                return False, f'line {n.lineno}: tl.dot must pass input_precision="ieee"; the default TF32 path (and tf32x3) is not float32.', n.lineno
    return True, "", None


def _mentions(node: ast.AST, tainted: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in tainted for n in ast.walk(node))


def _target_names(t: ast.AST) -> list[str]:
    return [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]


def _binding_names(t: ast.AST) -> list[str]:
    """Names bound by an assignment target: destructuring binds every element, a subscript/attribute
    binds its base container (not the index expression)."""
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Starred):
        return _binding_names(t.value)
    if isinstance(t, (ast.Tuple, ast.List)):
        return [x for e in t.elts for x in _binding_names(e)]
    if isinstance(t, (ast.Subscript, ast.Attribute)):
        return _binding_names(t.value)
    return []


def _rule_atomic_writes_only(rule, tree, names, sc):
    """Every write whose pointer comes from one of the "ptrs" parameters is a tl.atomic_add (no tl.store, atomic_xchg,
    atomic_cas, ...). Pointers are followed through assignments and into jit helper functions by argument position."""
    allowed = set(rule.get("allow", ["tl.atomic_add"]))
    jit_by_name = {f.name: f for f in sc.jit}
    tainted = {f.name: {a.arg for a in f.args.args if a.arg in rule.get("ptrs", [])} for f in sc.jit}
    changed = True
    while changed:
        changed = False
        for f in sc.jit:
            t = tainted[f.name]
            for n in ast.walk(f):
                new = []
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and n.value is not None \
                        and _mentions(n.value, t):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    new = [x for tg in targets for x in _target_names(tg)]
                elif isinstance(n, ast.For) and _mentions(n.iter, t):
                    new = _target_names(n.target)
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in jit_by_name:
                    callee = jit_by_name[n.func.id]
                    params = [a.arg for a in callee.args.args]
                    for i, a in enumerate(n.args):
                        if i < len(params) and _mentions(a, t) and params[i] not in tainted[callee.name]:
                            tainted[callee.name].add(params[i])
                            changed = True
                    for k in n.keywords:
                        if k.arg in params and _mentions(k.value, t) and k.arg not in tainted[callee.name]:
                            tainted[callee.name].add(k.arg)
                            changed = True
                for x in new:
                    if x not in t:
                        t.add(x)
                        changed = True
    for f in sc.jit:
        t = tainted[f.name]
        for n in ast.walk(f):
            if not isinstance(n, ast.Call):
                continue
            d = names.dotted(n.func) or ""
            if d == "tl.store" or d.startswith("tl.atomic_"):
                ptr = n.args[0] if n.args else next((k.value for k in n.keywords if k.arg in ("pointer", "ptr")), None)
                if ptr is not None and _mentions(ptr, t) and d not in allowed:
                    return False, (f"line {n.lineno}: `{d}` writes to {', '.join(rule.get('ptrs', []))}; "
                                   f"every write there must be {' or '.join(sorted(allowed))}."), n.lineno
    return True, "", None


def _rule_requires_calls(rule, tree, names, sc):
    scope = rule.get("scope", "jit")
    nodes = sc.jit_walk() if scope == "jit" else sc.host_walk() if scope == "host" else list(sc.host_walk()) + list(sc.jit_walk())
    found = {names.dotted(n.func) for n in nodes if isinstance(n, ast.Call)}
    for c in rule.get("calls", []):
        if c not in found:
            return False, f"`{c}` is never called.", None
    return True, "", None


def _rule_forbid_imports(rule, tree, names, sc):
    allow = set(rule.get("allow", []))
    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods = [n.module or ""] if not n.level else ["."]
        for m in mods:
            if m.split(".")[0] not in allow:
                return False, f"line {n.lineno}: `import {m}` is not allowed in this puzzle.", n.lineno
    return True, "", None


KINDS = {"jit_kernel": _rule_jit_kernel, "forbid_calls": _rule_forbid_calls, "host_tensor_math": _rule_host_tensor_math,
         "host_methods": _rule_host_methods, "host_no_dunder": _rule_host_no_dunder,
         "torch_cuda_calls": _rule_torch_cuda_calls, "host_tensor_taint": _rule_host_tensor_taint,
         "masked_memory": _rule_masked_memory, "load_other": _rule_load_other, "autotuned_kernel": _rule_autotuned_kernel, "dot_ieee": _rule_dot_ieee, "atomic_writes_only": _rule_atomic_writes_only, "requires_calls": _rule_requires_calls, "forbid_imports": _rule_forbid_imports}


def check_rules(meta: dict, code: str) -> list[dict]:
    """The rules of meta["rules"] applied to `code`. A file that does not parse fails every rule (the runner reports the
    syntax error as a compile error before it gets here)."""
    rules = meta.get("rules", [])
    try:
        tree = ast.parse(code, filename="your_code.py")
    except SyntaxError:
        return [{"desc": r["desc"], "ok": False, "message": "the file has a syntax error"} for r in rules]
    names = _Names(tree)
    sc = _Scopes(tree, names)
    out = []
    for r in rules:
        fn = KINDS.get(r.get("kind"))
        if fn is None:
            out.append({"desc": r["desc"], "ok": False, "message": f"unknown rule kind {r.get('kind')!r}"})
            continue
        ok, msg, line = fn(r, tree, names, sc)
        item = {"desc": r["desc"], "ok": ok}
        if not ok:
            item["message"] = msg
            if line:
                item["line"] = line
        out.append(item)
    return out
