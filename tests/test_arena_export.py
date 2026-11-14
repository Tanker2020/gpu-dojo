"""A1.1 unit tests: export format, cache key, C++ check mode, Triton rules, none-status.

CPU-only where possible; the export-binary tests need nvcc but no GPU (the
fixtures use the CPU oracle).  Run with PZ_WORKSPACE set, as the suite does.
"""
from __future__ import annotations

import array
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checker"))
from arena_engine import cache, gen_cuda, languages, spec  # noqa: E402
import runner  # noqa: E402


class FakeProblem:
    def __init__(self, ref: str):
        self.dir = ROOT / "arena" / "problems" / "001-vector-add"
        self.slug = "fake"
        self.id = 999
        self.meta = {"id": 999, "slug": "fake", "params": []}
        self._ref = ref

    def reference_h(self):
        return self._ref


def export_binary(problem, tmp: Path, oracle: str | None = None) -> Path:
    tests = spec.resolved_tests(problem)
    src = gen_cuda.generate(problem, tests, oracle is not None, export=True)
    b = languages.build_cuda(problem, "// export test", "driver.cu", src, oracle, build_root=tmp)
    if not b["ok"]:
        raise AssertionError("export build failed:\n" + b["log"][:3000])
    return b["artifact"]["binary"]


def run_export(binary: Path, out: Path, max_bytes: int = 1_000_000):
    p = subprocess.run([str(binary), "--out", str(out), "--max-bytes", str(max_bytes)],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise AssertionError("export failed:\n" + (p.stdout + p.stderr)[:3000])


def run_check(binary: Path, td: Path):
    p = subprocess.run([str(binary), "--check", str(td)], capture_output=True, text=True, timeout=180)
    lines = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("@@CHECK ")]
    return p.returncode, json.loads(lines[-1][8:]) if lines else None


class KeyAndFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_cache = cache.ARENA_CACHE
        cls.cache_tmp = Path(tempfile.mkdtemp(prefix="pz_a11_cacheroot_"))
        cache.ARENA_CACHE = cls.cache_tmp

    @classmethod
    def tearDownClass(cls):
        cache.ARENA_CACHE = cls._old_cache
        shutil.rmtree(cls.cache_tmp, ignore_errors=True)

    def test_dtype_mapping_covers_every_spec_type(self):
        want = {"float": "float32", "double": "float64", "int": "int32", "unsigned int": "uint32",
                "int8_t": "int8", "uint8_t": "uint8", "int64_t": "int64", "half": "float16"}
        self.assertEqual({t: cache.dtype_for(t) for t in want}, want)

    def test_key_changes_when_reference_changes(self):
        a = cache.export_key(FakeProblem("one"), None, False)
        b = cache.export_key(FakeProblem("two"), None, False)
        self.assertNotEqual(a, b)
        self.assertEqual(a, cache.export_key(FakeProblem("one"), None, False))

    def test_key_includes_threshold(self):
        a = cache.export_key(FakeProblem("one"), None, False, max_bytes=1_000_000)
        b = cache.export_key(FakeProblem("one"), None, False, max_bytes=1_000_001)
        self.assertNotEqual(a, b)
        self.assertEqual(a, cache.export_key(FakeProblem("one"), None, False, max_bytes=1_000_000))

    def test_manifest_dtype_sources_and_runtime_cache_hit(self):
        p = spec.find_problem(1)
        tmp = Path(tempfile.mkdtemp(prefix="pz_a11_build_"))
        try:
            binary = export_binary(p, tmp)
            key = f"testkey-{time.time_ns()}"
            manifest, cached = cache.ensure_manifest(p, binary, key, None, False, max_bytes=20_000_000)
            self.assertFalse(cached)
            self.assertEqual(manifest["tests"][0]["name"], "Example 1")
            self.assertEqual(manifest["params"][0]["dtype"], "float32")
            self.assertEqual(manifest["checks"]["C"]["mode"], "close")
            d = cache.cache_dir(p, key)
            h = json.loads((d / "tests" / "000" / "test.json").read_text())
            self.assertEqual(h["scalars"], {"N": 4})
            self.assertEqual(h["arrays"]["A"]["dtype"], "float32")
            self.assertEqual(h["arrays"]["C"]["role"], "out")
            self.assertTrue(all(t["source"] == "cache" for t in manifest["tests"] if not t["heavy"]))
            removed = cache.cleanup_runtime(d, manifest)
            for t in manifest["tests"]:
                td = d / "tests" / f"{t['index']:03d}"
                self.assertTrue((td / "test.json").exists())
                if t["source"] == "runtime":
                    self.assertFalse(any(td.glob("*.bin")))
            self.assertEqual(len(removed), sum(1 for t in manifest["tests"] if t["source"] == "runtime"))
            # Headers survive cleanup, so the key is still a cache hit.
            manifest2, cached2 = cache.ensure_manifest(p, binary, key, None, False, max_bytes=20_000_000)
            self.assertTrue(cached2)
            self.assertEqual(manifest2["key"], key)
            # The manifest's actual max-bytes threshold is checked.
            manifest3, cached3 = cache.ensure_manifest(p, binary, key, None, False, max_bytes=20_000_001)
            self.assertFalse(cached3)
            self.assertEqual(manifest3["max_bytes"], 20_000_001)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class CheckMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="pz_a11_check_build_"))
        cls.outs = {}
        cls.bins = {}
        for key in (1, 31):
            p = spec.find_problem(key)
            cls.bins[key] = export_binary(p, cls.tmp)
            cls.outs[key] = Path(tempfile.mkdtemp(prefix=f"pz_a11_check_cache_{key}_"))
            run_export(cls.bins[key], cls.outs[key], max_bytes=1_000_000)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        for d in cls.outs.values():
            shutil.rmtree(d, ignore_errors=True)

    def _td(self, key):
        return self.outs[key] / "tests" / "000"

    def test_close_check_passes_on_expected_and_fails_on_mutation(self):
        td = self._td(1)
        shutil.copyfile(td / "C_exp.bin", td / "C_got.bin")
        rc, res = run_check(self.bins[1], td)
        self.assertEqual(rc, 0)
        self.assertTrue(res["checks"][0]["passed"])
        a = array.array("f")
        a.frombytes((td / "C_got.bin").read_bytes())
        a[0] += 1.0
        (td / "C_got.bin").write_bytes(a.tobytes())
        rc, res = run_check(self.bins[1], td)
        self.assertEqual(rc, 1)
        self.assertFalse(res["checks"][0]["passed"])
        self.assertEqual(res["checks"][0]["label"], "C")

    def test_tampered_case_descriptor_is_rejected_and_reexported(self):
        old = cache.ARENA_CACHE
        root = Path(tempfile.mkdtemp(prefix="pz_a11_tamper_"))
        cache.ARENA_CACHE = root
        try:
            p = spec.find_problem(1)
            key = f"tamper-{time.time_ns()}"
            m, cached = cache.ensure_manifest(p, self.bins[1], key, None, False, max_bytes=1_000_000)
            self.assertFalse(cached)
            td = cache.cache_dir(p, key) / "tests" / "003"
            original = (td / "test.case").read_text()
            lines = [("scalar N i32 1" if ln.startswith("scalar N ") else ln)
                     for ln in original.splitlines()]
            (td / "test.case").write_text("\n".join(lines) + "\n")
            m2, cached2 = cache.ensure_manifest(p, self.bins[1], key, None, False, max_bytes=1_000_000)
            self.assertFalse(cached2, "a tampered scalar value was accepted as a cache hit")
            self.assertEqual((td / "test.case").read_text(), original)
            lines = [ln[:-len("C_got.bin")] + "C_exp.bin" if ln.startswith("array C out ") else ln
                     for ln in original.splitlines()]
            (td / "test.case").write_text("\n".join(lines) + "\n")
            m3, cached3 = cache.ensure_manifest(p, self.bins[1], key, None, False, max_bytes=1_000_000)
            self.assertFalse(cached3, "a tampered got/expected file name was accepted as a cache hit")
            self.assertEqual((td / "test.case").read_text(), original)
        finally:
            cache.ARENA_CACHE = old
            shutil.rmtree(root, ignore_errors=True)

    def test_concurrent_double_export_is_one_valid_cache(self):
        root = Path(tempfile.mkdtemp(prefix="pz_a11_concurrent_"))
        key = f"concurrent-{time.time_ns()}"
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from arena_engine import cache, spec\n"
            "cache.ARENA_CACHE = Path(sys.argv[1])\n"
            "p = spec.find_problem(1)\n"
            "m, c = cache.ensure_manifest(p, Path(sys.argv[2]), sys.argv[3], None, False, max_bytes=1000000)\n"
            "print('CACHED', c)\n"
        )
        try:
            ps = [subprocess.Popen([sys.executable, "-c", code, str(root), str(self.bins[1]), key],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                  for _ in range(2)]
            outs = [p.communicate(timeout=300) for p in ps]
            self.assertEqual([p.returncode for p in ps], [0, 0], outs)
            self.assertEqual(sum("CACHED True" in o[0] for o in outs), 1, outs)
            dirs = [d for d in (root / "vector-add").iterdir() if d.is_dir() and d.name == key]
            self.assertEqual(len(dirs), 1)
            m = cache.load_manifest(dirs[0])
            self.assertEqual(m["key"], key)
            self.assertTrue((dirs[0] / "tests" / "000" / "test.json").exists())
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_custom_check_passes_on_expected_and_fails_on_mutation(self):
        td = self._td(31)
        shutil.copyfile(td / "output_exp.bin", td / "output_got.bin")
        rc, res = run_check(self.bins[31], td)
        self.assertEqual(rc, 0)
        self.assertTrue(res["checks"][0]["passed"])
        self.assertEqual(res["checks"][0]["label"], "output")
        a = array.array("f")
        a.frombytes((td / "output_got.bin").read_bytes())
        a[0] += 1.0
        (td / "output_got.bin").write_bytes(a.tobytes())
        rc, res = run_check(self.bins[31], td)
        self.assertEqual(rc, 1)
        self.assertIn("exact sum", res["checks"][0]["message"])


class EventParsing(unittest.TestCase):
    def test_malformed_events_do_not_crash(self):
        for raw in ('@@PZ []\n', '@@PZ {"type":"plan"}\n', '@@PZ {"type":"perf","name":"x"}\n',
                    '@@PZ {"type":"test","name":"x","checks":[1]}\n'):
            res = runner.parse_harness_output(raw)
            self.assertTrue(res["malformed"], raw)
            self.assertEqual(res["perf"], [])
            self.assertEqual(res["tests"], [])

    def test_child_output_is_capped(self):
        old = runner.MAX_RAW_OUTPUT
        try:
            runner.MAX_RAW_OUTPUT = 1024
            out, rc, to = runner._run([sys.executable, "-c", "print('x' * 200_000)"], 20)
        finally:
            runner.MAX_RAW_OUTPUT = old
        self.assertLessEqual(len(out), 1200)
        self.assertIn("output truncated", out)
        self.assertFalse(to)

    def test_good_events_still_parse(self):
        raw = ('@@PZ {"type":"plan","tests":[{"name":"t","points":1,"heavy":false,"example":true}]}\n'
               '@@PZ {"type":"test","name":"t","points":1,"passed":true,"checks":[{"label":"C","passed":true,"message":"ok"}]}\n'
               '@@PZ {"type":"perf","name":"t","ms":1.5}\n'
               '@@PZ {"type":"done"}\n')
        res = runner.parse_harness_output(raw)
        self.assertFalse(res["malformed"])
        self.assertTrue(res["done"])
        self.assertEqual(res["perf"][0]["ms"], 1.5)


class Rules(unittest.TestCase):
    def _rules(self, body):
        p = spec.find_problem(1)
        code = ("import torch\nimport triton\nimport triton.language as tl\n\n"
                "@triton.jit\ndef k(x):\n    pass\n\n"
                "def solve(A, B, C, N):\n" + body)
        return languages.triton_arena_rules(p, code)

    def _ok(self, body):
        return all(r["ok"] for r in self._rules(body))

    def test_host_method_allowlist_and_taint(self):
        good = [
            "    n = A.size(0)\n    m = n * 2\n    dev = A.device\n    tmp = torch.empty((m,), device=dev)\n    torch.cuda.synchronize()\n    k[(1,)](A)\n",
            "    x = A.shape[0] * 2\n    y = A.size(0) * 2\n    z = N * 2 + 1\n",
            "    dev = torch.device('cuda', A.device.index)\n    tmp = A.new_empty((2,), device=dev)\n    q = torch.numel(A)\n",
        ]
        for body in good:
            self.assertTrue(self._ok(body), body)
        bad = [
            "    A.topk(3)\n",
            "    A.view(2, 3)\n",
            "    f = C.copy_\n",
            "    A.__add__(B)\n",
            "    torch.cuda.comm.reduce_add([A, B])\n",
            "    a = A\n    s = a + B\n",
            "    a, b = A, B\n    s = a * b\n",
            "    A[0]\n",
            "    C[0] = 1\n",
            "    A == B\n",
            "    x = A.data\n",
            "    x = A.T\n",
            "    torch.from_numpy(A)\n",
        ]
        for body in bad:
            self.assertFalse(self._ok(body), body)

    def test_taint_allows_queries_scalars_and_launches(self):
        good = [
            # Must stay allowed: grid lambda, tuple of tensors, kernel launch with *args.
            "    grid = lambda meta: (triton.cdiv(N, meta['BLOCK']),)\n"
            "    args = (A, B, C, N)\n"
            "    k[grid](*args)\n",
            # Scalar queries and int arithmetic on their results.
            "    M, K = A.shape\n"
            "    n = M * K + N * 3 - A.numel() // 2\n"
            "    b = (n > 3) and (A.ndim < 4)\n"
            "    k[(1,)](A, B, C, n)\n",
            "    x = A.size(0) + A.stride(0) + A.dim() + A.element_size()\n"
            "    y = int(A.is_contiguous()) + A.shape[0] * A.dtype.itemsize\n"
            "    z = A.data_ptr() * 0\n"
            "    k[(1,)](A, B, C, x + y + z)\n",
            # Metadata feeds allocations, and empty_like(A) may go into a kernel.
            "    sh, dev, dt = A.shape, A.device, A.dtype\n"
            "    q = torch.empty(sh, device=dev, dtype=dt)\n"
            "    w = torch.empty_like(A)\n"
            "    r = A.new_empty((N,), device=torch.device('cuda', A.device.index))\n"
            "    s = A.new_zeros((N,))\n"
            "    k[(1,)](q, w, r, s, A)\n",
            # Summary builtins that do not compute tensor data.
            "    n = len(A)\n"
            "    b = isinstance(A, torch.Tensor)\n"
            "    q = torch.numel(A)\n"
            "    f = torch.finfo(A.dtype)\n"
            "    i = torch.iinfo(torch.int32)\n"
            "    k[(1,)](A, B, C, n + q)\n",
            # Host helpers may receive tensors and only launch kernels with them.
            "    def _launch(x, y):\n"
            "        k[(1,)](x, y, C, N)\n"
            "    _launch(A, B)\n",
            # Scalar loops stay allowed.
            "    for i in range(N):\n"
            "        for j in range(0, N, 32):\n"
            "            pass\n"
            "    k[(1,)](A, B, C, N)\n",
            # Host functions returning only scalars/metadata/allocations stay usable.
            "    def _grid(n):\n"
            "        return (triton.cdiv(n, 1024),)\n"
            "    k[_grid(N)](A, B, C, N)\n",
            "    def _n(x):\n"
            "        return x.numel()\n"
            "    m = _n(A)\n"
            "    k[(1,)](A, B, C, m)\n",
            "    def _shape(x):\n"
            "        return x.shape\n"
            "    sh = _shape(A)\n"
            "    q = torch.empty(sh, device=A.device)\n"
            "    k[(1,)](q, A, B, N)\n",
            "    def _n2(n):\n"
            "        return n * 2 + 1\n"
            "    m = _n2(N)\n"
            "    k[(1,)](A, B, C, m)\n",
            "    def _buf(x):\n"
            "        return torch.empty_like(x)\n"
            "    out = _buf(A)\n"
            "    k[(1,)](out)\n",
            "    def g():\n"
            "        yield N\n"
            "    for i in g():\n"
            "        pass\n"
            "    k[(1,)](A, B, C, N)\n",
        ]
        for body in good:
            self.assertTrue(self._ok(body), body)

    def test_taint_rejects_containers_defaults_helpers_and_builtins(self):
        bad = [
            # Container aliases, read and store.
            "    d = {'a': A, 'b': B, 'c': C}\n"
            "    d['c'][:] = d['a'] + d['b']\n",
            "    q = [A, B]\n    q[0][:] = q[1]\n",
            "    q = {'x': A}\n    y = q['x']\n",
            # Function/lambda defaults and parameter taint at call sites.
            "    def g(a=A, b=B, c=C):\n        c[:] = a + b\n    g()\n",
            "    def _w(x, y, z):\n        z[:] = x + y\n    _w(A, B, C)\n",
            "    def _w(x, y, z):\n        z[:] = x + y\n    _w(A, B, z=C)\n",
            "    def _w(**kw):\n        y = kw['a'] + B\n    _w(a=A)\n",
            "    def _w(*xs):\n        y = xs[0] + B\n    _w(A)\n",
            # A host function object used other than as a direct call/grid taints its params.
            "    def _f(x):\n        return x + 1\n    g = _f\n    y = g(B)\n",
            # Builtins that would do the arithmetic.
            "    t = (A, B)\n    tmp = sum(t)\n",
            "    tmp = sum((A, B))\n",
            "    tmp = list(map(sum, zip([A], [B])))[0]\n",
            "    tmp = triton.cdiv(A, 4)\n",
            "    tmp = abs(A)\n",
            "    tmp = int(A)\n",
            "    tmp = sorted(A)\n",
            "    tmp = tuple(A)\n",
            # Iterating over a tensor expression.
            "    for x in (A,):\n        pass\n",
            "    ys = [x for x in (A, B)]\n",
            # with-as and walrus aliases feed the same checks.
            "    with A as x:\n        y = x + B\n",
            "    if (x := A) is not None:\n        y = x + B\n",
            # An alias still counts.
            "    a = A\n    s = a + B\n",
        ]
        for body in bad:
            self.assertFalse(self._ok(body), body)

    def test_taint_rejects_returned_and_yielded_tensors(self):
        bad = [
            # Returned tensor expressions make a call a tensor expression.
            "    def fa():\n        return A\n"
            "    def fb():\n        return B\n"
            "    tmp = sum((fa(), fb()))\n",
            "    def g():\n        yield A\n        yield B\n"
            "    tmp = sum(g())\n",
            "    def g():\n        yield from (A, B)\n"
            "    tmp = sum(g())\n",
            # A tainted parameter returned from the helper still counts.
            "    def _id(x):\n        return x\n"
            "    tmp = sum((_id(A),))\n",
            # Returned calls are followed to a fixed point.
            "    def _a():\n        return A\n"
            "    def _b():\n        return _a()\n"
            "    tmp = sum((_b(),))\n",
            # Function aliases carry the same result taint.
            "    def fa():\n        return A\n"
            "    h = fa\n"
            "    tmp = sum((h(),))\n",
            "    def f():\n        return (A, B)\n"
            "    tmp = sum(f())\n",
        ]
        for body in bad:
            self.assertFalse(self._ok(body), body)

    def test_taint_global_and_nonlocal_names(self):
        for body in [
            "    G = None\n"
            "    def _set():\n"
            "        global G\n"
            "        G = A\n"
            "    _set()\n"
            "    tmp = G + B\n",
            "    G = None\n"
            "    def _set():\n"
            "        nonlocal G\n"
            "        G = A\n"
            "    _set()\n"
            "    tmp = G + B\n",
        ]:
            self.assertFalse(self._ok(body), body)

    def test_taint_messages_name_the_line(self):
        rules = self._rules("    t = (A, B)\n    s = sum(t)\n")
        bad = [r for r in rules if not r["ok"]]
        self.assertEqual(len(bad), 1)
        self.assertIn("line 11", bad[0]["message"])
        self.assertIn("sum", bad[0]["message"])

    def test_default_triton_rules(self):
        p = spec.find_problem(1)
        good = (p.dir / "triton" / "solution.py").read_text()
        self.assertTrue(all(r["ok"] for r in languages.triton_arena_rules(p, good)))
        bad = ("import torch\n"
               "def solve(A, B, C, N):\n"
               "    return torch.add(A, B)\n")
        self.assertFalse(all(r["ok"] for r in languages.triton_arena_rules(p, bad)))
        imports = ("import os\n"
                   "import triton\nimport triton.language as tl\n"
                   "@triton.jit\ndef k(x):\n    pass\n")
        self.assertFalse(all(r["ok"] for r in languages.triton_arena_rules(p, imports)))

    def test_none_status_hides_language(self):
        d = Path(tempfile.mkdtemp(prefix="pz_a11_none_"))
        try:
            (d / "meta.json").write_text(json.dumps({
                "id": 778, "slug": "none-demo", "title": "None", "difficulty": "Easy",
                "kind": "kernel", "tags": ["elementwise"], "hints": ["a", "b"],
                "params": [{"name": "out", "type": "float", "role": "out", "size": "1"},
                           {"name": "N", "type": "int", "role": "scalar"}],
                "tests": [], "languages": {"triton": {"status": "none", "reason": "warp-only"}},
            }))
            (d / "triton").mkdir()
            (d / "triton" / "starter.py").write_text("# stale\n")
            p = spec.Problem(d)
            self.assertEqual(p.language_status("triton")["status"], "none")
            self.assertNotIn("triton", p.languages())
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
