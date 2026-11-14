"""Live editor lint API (POST /api/lint): Triton syntax/rules/undefined names, CUDA static rules and
the nvcc compile check, the busy skip, and a false-positive sweep over every reference solution.

The HTTP tests run an in-process server so the busy path can hold the same runner.GPU_LOCK the route sees.
Run with PZ_WORKSPACE set, as the suite does.
"""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checker"))
import live_lint  # noqa: E402
import runner  # noqa: E402
import server as app  # noqa: E402


def _post(base, body):
    req = urllib.request.Request(base + "/api/lint", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class LintApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(5)

    def lint(self, body):
        status, data = _post(self.base, body)
        self.assertEqual(status, 200, data)
        self.assertIn("diagnostics", data)
        return data

    def test_triton_syntax_error_line_and_col(self):
        d = self.lint({"kind": "puzzle", "id": "t01_map", "track": "triton",
                       "code": "def solve(:\n    pass\n"})
        self.assertEqual(len(d["diagnostics"]), 1)
        x = d["diagnostics"][0]
        self.assertEqual((x["line"], x["severity"]), (1, "error"))
        self.assertTrue(x.get("col"), x)

    def test_arena_triton_rule_at_the_right_line(self):
        src = (ROOT / "arena/problems/001-vector-add/triton/solution.py").read_text()
        marker = "    vector_add_kernel[grid](A, B, C, N, BLOCK=BLOCK)"
        code = src.replace(marker, marker + "\n    tmp = sum((A, B))")
        line = code[:code.index("tmp = sum")].count("\n") + 1
        d = self.lint({"kind": "arena", "id": "vector-add", "lang": "triton", "code": code})
        hit = [x for x in d["diagnostics"] if "sum" in x["message"]]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], line)

    def test_puzzle_triton_rule_at_the_right_line(self):
        src = (ROOT / "puzzles_triton/t01_map/solution.py").read_text().rstrip("\n")
        code = src + "\n\ndef bad(A, B):\n    return torch.add(A, B)\n"
        line = code[:code.index("torch.add")].count("\n") + 1
        d = self.lint({"kind": "puzzle", "id": "t01_map", "track": "triton", "code": code})
        hit = [x for x in d["diagnostics"] if "torch.add" in x["message"]]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], line)

    def test_undefined_name_is_a_warning(self):
        d = self.lint({"kind": "arena", "id": "vector-add", "lang": "triton",
                       "code": "import triton\nimport triton.language as tl\n\n@triton.jit\ndef k(x):\n    pass\n\n"
                               "def solve(A, B, C, N):\n    missing_name = nope + 1\n    k[(1,)](A)\n"})
        hit = [x for x in d["diagnostics"] if "nope" in x["message"]]
        self.assertTrue(hit, d)
        self.assertEqual((hit[0]["severity"], hit[0]["line"]), ("warning", 9))

    def test_cuda_puzzle_nvcc_error_line(self):
        src = (ROOT / "puzzles/p01_map/solution.cu").read_text()
        code = src.replace("int i = threadIdx.x;", "int i = no_such_name;")
        line = code[:code.index("no_such_name")].count("\n") + 1
        d = self.lint({"kind": "puzzle", "id": "p01_map", "track": "cuda", "code": code})
        hit = [x for x in d["diagnostics"] if x.get("source") == "nvcc"]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], line)
        self.assertIn("no_such_name", hit[0]["message"])

    def test_cuda_arena_nvcc_error_line(self):
        code = ("#include <cuda_runtime.h>\n\n"
                "__global__ void k(float* c) {\n"
                "    no_such_name(c);\n"
                "}\n")
        d = self.lint({"kind": "arena", "id": "vector-add", "lang": "cuda", "code": code})
        hit = [x for x in d["diagnostics"] if x.get("source") == "nvcc"]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], 4)

    def test_cuda_static_rules(self):
        arena = ("#include <cuda_runtime.h>\n"
                 "#include <cub/cub.cuh>\n"
                 "__global__ void k() {}\n")
        d = self.lint({"kind": "arena", "id": "vector-add", "lang": "cuda", "code": arena})
        hit = [x for x in d["diagnostics"] if x.get("source") == "arena rule"]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], 2)
        src = (ROOT / "puzzles/p17_warp_sum/solution.cu").read_text().rstrip("\n")
        code = src + "\n__shared__ float forbidden_tile[1];\n"
        line = code[:code.index("forbidden_tile")].count("\n") + 1
        d = self.lint({"kind": "puzzle", "id": "p17_warp_sum", "track": "cuda",
                       "code": code, "compile": False})
        hit = [x for x in d["diagnostics"] if x.get("source") == "puzzle rule"]
        self.assertTrue(hit, d)
        self.assertEqual(hit[0]["line"], line)

    def test_busy_path_skips_nvcc(self):
        code = (ROOT / "arena/problems/001-vector-add/cuda/starter.cu").read_text() + "\n// busy probe\n"
        with runner.GPU_LOCK:
            d = self.lint({"kind": "arena", "id": "vector-add", "lang": "cuda", "code": code})
        self.assertEqual(d.get("compile_skipped"), "busy", d)
        self.assertTrue(all(x.get("source") != "nvcc" for x in d["diagnostics"]), d)

    def test_metal_live_lint_is_not_available(self):
        d = self.lint({"kind": "puzzle", "id": "m01_map", "track": "metal", "code": "not code"})
        self.assertEqual(d["diagnostics"], [])

    def test_bad_requests(self):
        status, data = _post(self.base, {"kind": "nope", "id": "x", "code": ""})
        self.assertEqual(status, 400)
        self.assertIn("error", data)
        status, _ = _post(self.base, {"kind": "arena", "id": "no-such-problem", "code": ""})
        self.assertEqual(status, 404)


class FalsePositiveSweep(unittest.TestCase):
    """Every reference solution must give zero error diagnostics (a warning is not an error)."""

    @unittest.skipUnless(Path(runner.NVCC).exists(), "nvcc is not installed")
    def test_all_reference_solutions_are_error_free(self):
        puzzle_cuda = sorted(p.parent / "solution.cu" for p in (ROOT / "puzzles").glob("*/meta.json"))
        puzzle_triton = sorted(p.parent / "solution.py" for p in (ROOT / "puzzles_triton").glob("*/meta.json"))
        arena_cuda = sorted(p.parent / "cuda" / "solution.cu" for p in (ROOT / "arena/problems").glob("*/meta.json"))
        arena_triton = sorted(p.parent / "triton" / "solution.py" for p in (ROOT / "arena/problems").glob("*/meta.json")
                              if (p.parent / "triton" / "solution.py").is_file())
        self.assertEqual((len(puzzle_cuda), len(puzzle_triton), len(arena_cuda), len(arena_triton)),
                         (23, 16, 120, 97))
        bad, warnings = [], []
        for f in puzzle_cuda:
            r = live_lint.lint({"kind": "puzzle", "id": f.parent.name, "track": "cuda", "code": f.read_text()})
            errs = [d for d in r["diagnostics"] if d["severity"] == "error"]
            warnings += [(f, d) for d in r["diagnostics"] if d["severity"] != "error"]
            if errs:
                bad.append((str(f), errs))
        for f in puzzle_triton:
            r = live_lint.lint({"kind": "puzzle", "id": f.parent.name, "track": "triton", "code": f.read_text()})
            errs = [d for d in r["diagnostics"] if d["severity"] == "error"]
            warnings += [(f, d) for d in r["diagnostics"] if d["severity"] != "error"]
            if errs:
                bad.append((str(f), errs))
        for f in arena_cuda:
            slug = f.parent.parent.name.split("-", 1)[1]
            r = live_lint.lint({"kind": "arena", "id": slug, "lang": "cuda", "code": f.read_text()})
            errs = [d for d in r["diagnostics"] if d["severity"] == "error"]
            warnings += [(f, d) for d in r["diagnostics"] if d["severity"] != "error"]
            if errs:
                bad.append((str(f), errs))
        for f in arena_triton:
            slug = f.parent.parent.name.split("-", 1)[1]
            r = live_lint.lint({"kind": "arena", "id": slug, "lang": "triton", "code": f.read_text()})
            errs = [d for d in r["diagnostics"] if d["severity"] == "error"]
            warnings += [(f, d) for d in r["diagnostics"] if d["severity"] != "error"]
            if errs:
                bad.append((str(f), errs))
        self.assertEqual(bad, [], bad[:3])
        # nvcc may warn about a deliberately unused variable in one reference solution; that is not an error.
        self.assertTrue(all(w[1]["severity"] == "warning" for w in warnings), warnings)

    def test_clean_starters_are_error_free(self):
        cases = [
            ("puzzle", "p01_map", "cuda", ROOT / "puzzles/p01_map/starter.cu"),
            ("arena", "vector-add", "cuda", ROOT / "arena/problems/001-vector-add/cuda/starter.cu"),
            ("arena", "vector-add", "triton", ROOT / "arena/problems/001-vector-add/triton/starter.py"),
        ]
        for kind, ident, lang, f in cases:
            body = {"kind": kind, "id": ident, "lang": lang, "code": f.read_text()}
            if kind == "puzzle":
                body["track"] = lang
            r = live_lint.lint(body)
            self.assertEqual([d for d in r["diagnostics"] if d["severity"] == "error"], [], f)
