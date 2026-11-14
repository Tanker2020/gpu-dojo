"""Triton runner tests: static AST rules (no GPU), the event protocol and the scrubbing of fake events (no GPU), and, when this machine can
run Triton, the harness itself: events, compile-error line mapping, device_print noise, and a hung kernel."""
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checker"))
_TMP_CACHE = tempfile.mkdtemp(prefix="pz_tritontest_cache_")
os.environ["PZ_TRITON_CACHE"] = _TMP_CACHE          # the tests' own Triton cache, apart from the app's
import runner  # noqa: E402
import system  # noqa: E402
import triton_rules  # noqa: E402

HEAD = "import triton\nimport triton.language as tl\n"


def rules(kinds, code):
    return triton_rules.check_rules({"rules": [{"desc": k["kind"], **k} for k in kinds]}, code)


class AstRules(unittest.TestCase):
    def test_jit_kernel(self):
        k = [{"kind": "jit_kernel", "names": ["f"]}]
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(x):\n    pass\n")[0]["ok"])
        self.assertFalse(rules(k, HEAD + "def f(x):\n    pass\n")[0]["ok"])
        self.assertFalse(rules(k, HEAD + "@triton.jit\ndef g(x):\n    pass\n")[0]["ok"])
        self.assertTrue(rules(k, "from triton import jit\n@jit\ndef f(x):\n    pass\n")[0]["ok"])             # alias of the decorator
        self.assertTrue(rules(k, "import triton as T\n@T.jit()\ndef f(x):\n    pass\n")[0]["ok"])
        self.assertFalse(rules(k, '# @triton.jit\nx = "@triton.jit"\ndef f(x):\n    pass\n')[0]["ok"])          # comments and strings are not code

    def test_forbid_calls_resolves_aliases_and_methods(self):
        k = [{"kind": "forbid_calls", "calls": ["torch.*", "@tensor_methods"]}]
        self.assertFalse(rules(k, "import torch\ndef f(a):\n    torch.add(a, 1)\n")[0]["ok"])
        self.assertFalse(rules(k, "import torch as t\ndef f(a):\n    t.add(a, 1)\n")[0]["ok"])
        self.assertFalse(rules(k, "from torch import add\ndef f(a):\n    add(a, 1)\n")[0]["ok"])
        self.assertFalse(rules(k, "def f(out, a):\n    out.copy_(a)\n")[0]["ok"])
        self.assertTrue(rules(k, "import triton\ndef f(n):\n    return triton.cdiv(n, 4)\n")[0]["ok"])
        self.assertTrue(rules(k, "# torch.add(a, 1)\ns = 'torch.add'\n")[0]["ok"])                              # not a call
        # scope: a tensor method inside a jit function is a Triton operation, not a torch one
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(x):\n    return x.sum()\n")[0]["ok"])

    def test_forbid_calls_except_allows_scratch_buffers(self):
        k = [{"kind": "forbid_calls", "calls": ["torch.*", "@tensor_methods"], "except": ["torch.empty", "torch.zeros"]}]
        self.assertTrue(rules(k, "import torch\ndef f(n):\n    return torch.empty(n, dtype=torch.float32)\n")[0]["ok"])
        self.assertTrue(rules(k, "import torch as t\ndef f(n):\n    return t.zeros(n)\n")[0]["ok"])
        self.assertFalse(rules(k, "import torch\ndef f(a):\n    return torch.einsum('i->i', a)\n")[0]["ok"])
        self.assertFalse(rules(k, "import torch\ndef f(a):\n    return torch.empty_like(a).cumsum(0)\n")[0]["ok"])   # method still caught

    def test_escapes_cover_getattr_tricks(self):
        k = [{"kind": "forbid_calls", "calls": ["torch.*", "@tensor_methods", "@escapes"]}]
        self.assertFalse(rules(k, "import torch\ndef f(a):\n    return getattr(torch, 'cumsum')(a, 0)\n")[0]["ok"])
        self.assertFalse(rules(k, "def f(out, a):\n    getattr(out, 'copy_')(a)\n")[0]["ok"])
        self.assertFalse(rules(k, "import operator\ndef f(a):\n    return operator.add(a, 1)\n")[0]["ok"])

    def test_load_other(self):
        k = [{"kind": "load_other"}]
        self.assertFalse(rules(k, HEAD + "@triton.jit\ndef f(p, m):\n    return tl.load(p, mask=m)\n")[0]["ok"])
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(p, m):\n    return tl.load(p, mask=m, other=0.0)\n")[0]["ok"])
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(p, m):\n    return tl.load(p, m, 0.0)\n")[0]["ok"])
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(p):\n    return tl.load(p)\n")[0]["ok"])          # unmasked: masked_memory's job

    def test_rebound_names_resolve(self):
        k = [{"kind": "forbid_calls", "calls": ["torch.*", "@tensor_methods", "@escapes"]}]
        self.assertFalse(rules(k, "import torch\nmm = torch.matmul\ndef f(a, b, out):\n    mm(a, b, out=out)\n")[0]["ok"])
        self.assertFalse(rules(k, "import torch\ndef f(a, out):\n    g = getattr\n    g(torch, 'cumsum')(a, 0)\n")[0]["ok"])
        self.assertTrue(rules(k, "import triton\ncdiv = triton.cdiv\ndef f(n):\n    return cdiv(n, 4)\n")[0]["ok"])

    def test_autotuned_kernel(self):
        k = [{"kind": "autotuned_kernel", "name": "kern", "min_configs": 2, "key": ["M"]}]
        good = HEAD + "C = [triton.Config({'B': 16}), triton.Config({'B': 32})]\n@triton.autotune(configs=C, key=['M'])\n@triton.jit\ndef kern(x, M, B: tl.constexpr):\n    pass\n"
        self.assertTrue(rules(k, good)[0]["ok"])
        self.assertFalse(rules(k, good.replace(", triton.Config({'B': 32})", ""))[0]["ok"])          # one config
        self.assertFalse(rules(k, good.replace("key=['M']", "key=[]"))[0]["ok"])                     # empty key
        self.assertFalse(rules(k, HEAD + "X = triton.autotune(configs=[1, 2], key=['M'])\n@triton.jit\ndef kern(x, M):\n    pass\n")[0]["ok"])   # dead call

    def test_dot_ieee(self):
        k = [{"kind": "dot_ieee"}]
        self.assertTrue(rules(k, HEAD + "@triton.jit\ndef f(a, b):\n    return tl.dot(a, b, input_precision='ieee')\n")[0]["ok"])
        self.assertFalse(rules(k, HEAD + "@triton.jit\ndef f(a, b):\n    return tl.dot(a, b)\n")[0]["ok"])
        self.assertFalse(rules(k, HEAD + "@triton.jit\ndef f(a, b):\n    return tl.dot(a, b, input_precision='tf32x3')\n")[0]["ok"])

    def test_atomic_writes_only(self):
        k = [{"kind": "atomic_writes_only", "ptrs": ["bins_ptr"]}]
        ok = HEAD + "@triton.jit\ndef f(bins_ptr, d, n):\n    v = tl.load(d)\n    tl.atomic_add(bins_ptr + v, 1)\n    tl.store(d, v)\n"
        self.assertTrue(rules(k, ok)[0]["ok"])
        direct = HEAD + "@triton.jit\ndef f(bins_ptr, d, n):\n    tl.store(bins_ptr + 3, 1)\n    tl.atomic_add(bins_ptr, 0)\n"
        self.assertFalse(rules(k, direct)[0]["ok"])
        alias = HEAD + "@triton.jit\ndef f(bins_ptr, d, n):\n    p = bins_ptr + 1\n    q = p\n    tl.store(pointer=q, value=1)\n"
        self.assertFalse(rules(k, alias)[0]["ok"])
        xchg = HEAD + "@triton.jit\ndef f(bins_ptr, d, n):\n    tl.atomic_xchg(bins_ptr, 5)\n"
        self.assertFalse(rules(k, xchg)[0]["ok"])
        helper = (HEAD + "@triton.jit\ndef put(p, v):\n    tl.store(p, v)\n"
                  "@triton.jit\ndef f(bins_ptr, d, n):\n    put(bins_ptr + 2, 1)\n")
        self.assertFalse(rules(k, helper)[0]["ok"])

    def test_new_tensor_methods_forbidden(self):
        k = [{"kind": "forbid_calls", "calls": ["torch.*", "@tensor_methods"]}]
        self.assertFalse(rules(k, "def f(out, a):\n    s = out.new_empty((4, 4))\n")[0]["ok"])

    def test_forbid_calls_jit_scope_for_tl_histogram(self):
        k = [{"kind": "forbid_calls", "scope": "jit", "calls": ["tl.histogram"]}]
        self.assertFalse(rules(k, "import triton.language as L\nimport triton\n@triton.jit\ndef f(x):\n    return L.histogram(x, 4)\n")[0]["ok"])

    def test_host_tensor_math(self):
        k = [{"kind": "host_tensor_math", "tensors": ["out", "a"]}]
        self.assertFalse(rules(k, "def f(out, a, n):\n    out[:] = a + 1\n")[0]["ok"])
        self.assertFalse(rules(k, "def f(out, a, n):\n    out += a\n")[0]["ok"])
        self.assertFalse(rules(k, "def f(out, a, n):\n    x = a[0] * 2\n")[0]["ok"])
        self.assertTrue(rules(k, "def f(out, a, n):\n    g = (n // 4,)\n    return g\n")[0]["ok"])

    def test_masked_memory(self):
        k = [{"kind": "masked_memory"}]
        good = HEAD + "@triton.jit\ndef f(o, a, n):\n    m = o < n\n    v = tl.load(a + o, mask=m)\n    tl.store(o, v, m)\n"
        self.assertTrue(rules(k, good)[0]["ok"])
        self.assertFalse(rules(k, good.replace("mask=m", "other=0.0"))[0]["ok"])      # a load without mask
        self.assertFalse(rules(k, good.replace("tl.store(o, v, m)", "tl.store(o, v)"))[0]["ok"])
        self.assertFalse(rules(k, good.replace("mask=m", "mask=True"))[0]["ok"])      # a constant masks nothing

    def test_requires_calls_and_imports(self):
        self.assertFalse(rules([{"kind": "requires_calls", "calls": ["tl.program_id"]}], HEAD + "@triton.jit\ndef f():\n    pass\n")[0]["ok"])
        self.assertTrue(rules([{"kind": "requires_calls", "calls": ["tl.program_id"]}], HEAD + "@triton.jit\ndef f():\n    tl.program_id(0)\n")[0]["ok"])
        self.assertFalse(rules([{"kind": "forbid_imports", "allow": ["triton"]}], "import os\n")[0]["ok"])
        self.assertTrue(rules([{"kind": "forbid_imports", "allow": ["triton"]}], "import triton.language as tl\n")[0]["ok"])

    def test_syntax_error_fails_every_rule(self):
        r = rules([{"kind": "jit_kernel"}], "def f(:\n")
        self.assertFalse(r[0]["ok"])

    def test_real_puzzles_pass_their_own_rules(self):
        for d in sorted((ROOT / "puzzles_triton").glob("*/meta.json")):
            meta = json.loads(d.read_text())
            for fname in ("solution.py", "naive.py"):
                f = d.parent / fname
                if f.exists():
                    bad = [x for x in triton_rules.check_rules(meta, f.read_text()) if not x["ok"]]
                    self.assertEqual(bad, [], (d.parent.name, fname))
            self.assertTrue(any(not x["ok"] for x in triton_rules.check_rules(meta, "def nothing():\n    pass\n")) or not meta.get("rules"))


class Protocol(unittest.TestCase):
    def test_scrub_keeps_only_events_with_the_nonce(self):
        raw = "noise\n@@PZ:abc {\"type\":\"done\"}\n@@PZ {\"type\":\"fatal\",\"message\":\"fake\"}\n@@PZ:zzz {\"type\":\"done\"}\n"
        res = runner.parse_harness_output(runner._scrub_events(raw, "abc"))
        self.assertTrue(res["done"])
        self.assertIsNone(res["fatal"])                       # the fake event did not count
        self.assertIn("(not an event) @@PZ", res["stdout"])   # and stays visible as text

    def test_compile_error_event_is_kept(self):
        raw = '@@PZ {"type":"compile_error","kind":"triton","message":"m","log":"l","diagnostics":[{"line":3}]}\n'
        res = runner.parse_harness_output(raw)
        self.assertEqual(res["compile_error"]["diagnostics"][0]["line"], 3)

    def test_syntax_error_is_found_without_starting_python(self):
        meta = {"id": "unittest_syntax", "dir": ROOT, "rules": []}
        r = runner.check_triton(meta, "def f(:\n", record=False)
        self.assertEqual((r["status"], r["verdict"]), ("compile_error", "Compile Error"))
        self.assertEqual(r["compile"]["diagnostics"][0]["line"], 1)


def can_run_triton():
    return system.probe_triton()["can_run"]


TEST_PY = '''
import harness_triton as pz
import numpy as np

def run(n=64):
    a = pz.arange(n)
    d_a, d_out = pz.Buf(a), pz.Buf(n=n)
    pz.user().k[(n // 64,)](d_out.t, d_a.t, BLOCK_SIZE=64)
    pz.expect_close("out", d_out.array(), a + 1.0)
    pz.check_guards(d_out, "out")

pz.warmup(lambda: run())
pz.add_test("t1", 50, lambda: run(64))
pz.add_test("t2", 50, lambda: run(256))
'''

GOOD = HEAD + '''

@triton.jit
def k(out_ptr, a_ptr, BLOCK_SIZE: tl.constexpr):
    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(out_ptr + o, tl.load(a_ptr + o) + 1.0)
'''


@unittest.skipUnless(can_run_triton(), "this machine cannot run Triton")
class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="pz_tritontest_"))
        (cls.dir / "test.py").write_text(TEST_PY)
        cls.meta = {"id": "unittest_harness", "dir": cls.dir, "time_limit": 40, "rules": []}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)
        shutil.rmtree(runner.TRITON_BUILD / "unittest_harness", ignore_errors=True)

    def run_code(self, code):
        return runner._triton_exec(self.meta, code, "t")

    def test_events_of_a_good_run(self):
        r = self.run_code(GOOD)
        self.assertTrue(r["done"], r)
        self.assertEqual([t["name"] for t in r["plan"]], ["t1", "t2"])
        self.assertTrue(all(t["passed"] for t in r["tests"]))
        self.assertEqual(r["device"]["type"], "device")
        labels = {c["label"] for t in r["tests"] for c in t["checks"]}
        self.assertIn("out bounds", labels)
        self.assertIn(["launch arguments", "BLOCK_SIZE=64"], r["tests"][0]["info"])

    def test_noise_cannot_forge_or_hide_events(self):
        noisy = GOOD + '\nprint("@@PZ {\\"type\\":\\"fatal\\",\\"message\\":\\"fake\\"}")\nprint("no newline at the end", end="")\n'
        r = self.run_code(noisy)
        self.assertTrue(r["done"])
        self.assertIsNone(r["fatal"])
        self.assertIn("(not an event) @@PZ", r["stdout"])

    def test_device_print_noise_stays_out_of_the_events(self):
        code = GOOD.replace("    tl.store(out_ptr", "    tl.device_print('lane', o)\n    tl.store(out_ptr")
        r = self.run_code(code)
        self.assertTrue(r["done"], r)
        self.assertTrue(all(t["passed"] for t in r["tests"]))
        self.assertIn("lane", r["stdout"])

    def test_compile_error_line_is_the_file_line(self):
        code = HEAD + "\n\n# comment\n@triton.jit\ndef helper(x):\n    return x + nope\n\n\n@triton.jit\ndef k(out_ptr, a_ptr,\n      BLOCK_SIZE: tl.constexpr):\n    o = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n    tl.store(out_ptr + o, helper(tl.load(a_ptr + o)))\n"
        lines = code.split("\n")
        r = self.run_code(code)
        ce = r["compile_error"]
        self.assertEqual(ce["kind"], "triton")
        inner = ce["diagnostics"][0]["line"]
        self.assertIn("nope", lines[inner - 1])                              # the real error line, in the helper
        call = ce["diagnostics"][1]["line"]
        self.assertIn("helper(", lines[call - 1])                            # the call site, below a multi-line def
        self.assertNotIn(str(Path(r["build_dir"])), ce["log"])               # no paths
        self.assertIn("your_code.py:%d" % inner, ce["log"])

    def test_syntax_error_event_has_the_line(self):
        r = self.run_code(GOOD + "\ndef broken(:\n")
        self.assertEqual(r["compile_error"]["kind"], "syntax")
        self.assertEqual(r["compile_error"]["diagnostics"][0]["line"], len(GOOD.split("\n")) + 1)

    def test_runtime_error_is_not_a_compile_error(self):
        r = self.run_code(GOOD.replace("BLOCK_SIZE: tl.constexpr", "n, BLOCK_SIZE: tl.constexpr"))
        self.assertIsNone(r.get("compile_error"))
        self.assertTrue(any(not c["passed"] and c["label"] == "runtime" for t in r["tests"] for c in t["checks"]))

    def test_out_of_bounds_write_damages_the_guard_zone(self):
        r = self.run_code(GOOD.replace("tl.store(out_ptr + o,", "tl.store(out_ptr + o + 64,"))
        msgs = [c for t in r["tests"] for c in t["checks"] if c["label"] == "out bounds"]
        self.assertTrue(any(not c["passed"] and c.get("kind") == "memory" for c in msgs))

    def test_hung_kernel_times_out_and_is_cleaned_up(self):
        meta = {**self.meta, "time_limit": 12}
        code = GOOD.replace("    o = tl.program_id", "    while tl.atomic_add(a_ptr, 0.0) == 0.0:\n        pass\n    o = tl.program_id")
        r = runner._triton_exec(meta, code, "hang")
        self.assertTrue(r["timed_out"])
        self.assertIn("Timed out", r["fatal"])


if __name__ == "__main__":
    unittest.main()
