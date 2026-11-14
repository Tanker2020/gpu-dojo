"""A1.3 verify classification: SKIP for `none`, MISSING for full/adapted without files, --strict."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checker"))
from arena_engine import spec  # noqa: E402
import pz  # noqa: E402

PILOTS = {"vector-add", "matrix-addition", "reduction-sum", "segmented-prefix-sum", "histogram", "gemm",
          "top-k", "embedding-lookup", "stream-compaction", "quantize-int8", "scatter-add", "spmv-csr"}
BATCH1 = {"saxpy", "relu", "leaky-relu", "sigmoid", "gelu", "silu", "value-clipping",
          "reverse-array", "matrix-copy", "matrix-transpose", "rgb-to-grayscale", "color-inversion",
          "interleave", "image-flip", "swiglu", "geglu", "rainbow-table", "one-hot", "gather",
          "outer-product", "polynomial-eval", "mandelbrot", "threshold", "count-equal"}
BATCH2 = {"matrix-vector", "conv1d-valid", "linear-relu", "pairwise-distance-aos", "dot-product",
          "argmax", "row-argmax", "softmax", "log-softmax-rows", "layer-norm", "rms-norm",
          "batch-norm", "prefix-sum", "mean-squared-error", "cross-entropy", "kl-divergence"}


class TritonVerifyTriage(unittest.TestCase):
    def test_none_is_skip_with_a_reason(self):
        p = spec.find_problem(91)
        action, why = pz._triton_triage(p)
        self.assertEqual(action, "skip")
        self.assertIn("CUDA only", why)

    def test_full_without_files_is_missing(self):
        p = spec.find_problem(73)          # moe-topk-gating: full in triage, still no Triton files
        self.assertNotIn(p.slug, PILOTS | BATCH1 | BATCH2)
        self.assertEqual(pz._triton_triage(p), ("missing", "no triton files yet (A2)"))

    def test_pilot_with_files_verifies(self):
        p = spec.find_problem(1)
        self.assertEqual(pz._triton_triage(p), ("verify", ""))

    def test_every_problem_has_one_action_and_exact_counts(self):
        actions = {}
        for p in spec.list_problems():
            if p.kind != "kernel":
                self.assertNotIn("languages", p.meta)
                continue
            actions[p.slug] = pz._triton_triage(p)[0]
            self.assertIn(actions[p.slug], ("skip", "missing", "verify"))
        self.assertEqual(sum(a == "skip" for a in actions.values()), 3)
        self.assertEqual(sum(a == "verify" for a in actions.values()), len(PILOTS | BATCH1 | BATCH2))
        self.assertEqual({s for s, a in actions.items() if a == "verify"}, PILOTS | BATCH1 | BATCH2)
        self.assertEqual(sum(a == "missing" for a in actions.values()), 100 - 3 - len(PILOTS | BATCH1 | BATCH2))

    def test_summary_prints_all_four_counts(self):
        line = pz._verify_summary({"OK": 12, "BAD": 0, "SKIP": 3, "MISSING": 85})
        for part in ("OK 12", "BAD 0", "SKIP 3", "MISSING 85"):
            self.assertIn(part, line)

    def test_every_kernel_has_the_triage_block(self):
        for p in spec.list_problems():
            if p.kind != "kernel":
                continue
            langs = p.meta.get("languages")
            self.assertIsInstance(langs, dict, p.slug)
            self.assertEqual(langs.get("cuda"), {"status": "full"}, p.slug)
            tr = langs.get("triton")
            self.assertIsInstance(tr, dict, p.slug)
            self.assertIn(tr.get("status"), ("full", "adapted", "none"), p.slug)
            if tr["status"] in ("adapted", "none"):
                self.assertTrue(tr.get("reason"), p.slug)
            self.assertNotIn("masked_memory", tr, p.slug)
            self.assertIsInstance(tr.get("reason", ""), str, p.slug)
            if p.slug in PILOTS | BATCH1 | BATCH2:
                self.assertIn("perf", tr, p.slug)
                self.assertIsInstance(tr["perf"], bool, p.slug)
            else:
                self.assertNotIn("perf", tr, p.slug)
            if p.slug in ("matrix-transpose", "conv1d-valid", "linear-relu"):
                self.assertEqual(tr["status"], "adapted")
                self.assertTrue(tr.get("learner_note"))

    def test_cli_missing_is_not_a_failure_but_strict_is(self):
        tmp = tempfile.mkdtemp(prefix="pz_a13_verify_")
        env = {**os.environ, "PZ_WORKSPACE": tmp,
               "PZ_TRITON_CACHE": os.path.join(tmp, "tcache")}
        try:
            cmd = [sys.executable, str(ROOT / "pz.py"), "arena", "verify", "--lang", "triton", "73"]
            r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("MISSING 1", r.stdout)
            r = subprocess.run(cmd + ["--strict"], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("MISSING 1", r.stdout)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
