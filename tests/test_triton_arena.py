"""A1.2 end-to-end tests for the Triton arena track (GPU + Triton venv)."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checker"))
from arena_engine import cache, judge, languages, spec  # noqa: E402
import system  # noqa: E402

BROKEN_001 = '''
import triton
import triton.language as tl
@triton.jit
def k(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, a + b + 1.0, mask=mask)
def solve(A, B, C, N):
    k[(triton.cdiv(N, 1024),)](A, B, C, N, BLOCK=1024)
'''


def can_run():
    return system.probe_triton()["can_run"] and system.find_nvcc(system.Env()) is not None


@unittest.skipUnless(can_run(), "this machine cannot run arena Triton (venv or nvcc missing)")
class TritonArena(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="pz_a12_arena_"))
        cls.saved = (cache.ARENA_CACHE, cache.ARENA_TRITON_BUILD, languages.ARENA_TRITON_BUILD, judge.PERF_FILE)
        cache.ARENA_CACHE = cls.tmp / "arena-cache"
        cache.ARENA_TRITON_BUILD = cls.tmp / "arena-triton"
        languages.ARENA_TRITON_BUILD = cache.ARENA_TRITON_BUILD
        judge.PERF_FILE = cls.tmp / "arena_perf.json"

    @classmethod
    def tearDownClass(cls):
        cache.ARENA_CACHE, cache.ARENA_TRITON_BUILD, languages.ARENA_TRITON_BUILD, judge.PERF_FILE = cls.saved
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_vector_add_solution_and_starter(self):
        p = spec.find_problem(1)
        sol = judge.submit_problem(p, "triton", (p.dir / "triton" / "solution.py").read_text(), record=False)
        self.assertEqual(sol["verdict"], "Accepted", sol["message"])
        self.assertEqual((sol["passed"], sol["total"]), (6, 6))
        self.assertEqual(sol["sanitizer"], [])
        self.assertTrue(sol["memory"]["clean"])
        bad = judge.submit_problem(p, "triton", BROKEN_001, record=False)
        self.assertEqual(bad["verdict"], "Wrong Answer", bad["message"])
        starter = judge.submit_problem(p, "triton", (p.dir / "triton" / "starter.py").read_text(), record=False)
        self.assertNotEqual(starter["verdict"], "Accepted")

    def test_runtime_test_headers_survive_and_cache_hits(self):
        p = spec.find_problem(1)
        code = (p.dir / "triton" / "solution.py").read_text()
        first = judge.submit_problem(p, "triton", code, record=False)
        self.assertEqual(first["verdict"], "Accepted", first["message"])
        self.assertFalse(first["compile"]["cached"])
        key = cache.export_key(p, spec.resolved_tests(p), False)
        td = cache.cache_dir(p, key) / "tests" / "005"
        self.assertTrue((td / "test.json").exists())
        self.assertFalse(any(td.glob("*.bin")))
        second = judge.submit_problem(p, "triton", code, record=False)
        self.assertEqual(second["verdict"], "Accepted", second["message"])
        self.assertTrue(second["compile"]["cached"])

    def test_reduction_sum_solution_naive_starter(self):
        p = spec.find_problem(31)
        sol = judge.submit_problem(p, "triton", (p.dir / "triton" / "solution.py").read_text(), record=False)
        self.assertEqual(sol["verdict"], "Accepted", sol["message"])
        self.assertEqual(sol["tier"], "gold")
        self.assertTrue(sol["perf"])
        naive = judge.submit_problem(p, "triton", (p.dir / "triton" / "naive.py").read_text(), record=False)
        self.assertEqual(naive["verdict"], "Accepted", naive["message"])
        self.assertIn(naive["tier"], ("slow", "very slow"))
        starter = judge.submit_problem(p, "triton", (p.dir / "triton" / "starter.py").read_text(), record=False)
        self.assertNotEqual(starter["verdict"], "Accepted")


if __name__ == "__main__":
    unittest.main()
