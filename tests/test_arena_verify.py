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
BATCH3 = {"batched-matmul", "matmul-fp16", "conv2d", "gaussian-blur", "max-pool-2d", "jacobi-2d",
          "integral-image", "rope", "range-sum-queries", "n-body-forces", "nearest-neighbor",
          "merge-sorted", "adamw-step", "dequantize-int4", "nchw-to-nhwc", "hadamard-transform",
          "linear-recurrence", "causal-depthwise-conv1d", "group-norm", "fused-residual-rmsnorm"}
BATCH4 = {"moe-topk-gating", "sliding-window-max", "prime-sieve", "softmax-attention",
          "causal-attention", "multi-head-attention", "flash-attention", "grouped-query-attention",
          "sliding-window-attention", "linear-attention", "paged-attention-decode", "radix-sort",
          "sort-floats", "kmeans", "fft-1d", "bfs", "floyd-warshall", "connected-components"}
BATCH5 = {"fused-linear-cross-entropy", "layernorm-backward", "attention-backward", "top-p-sampling",
          "non-max-suppression", "selective-scan", "transformer-block"}


class TritonVerifyTriage(unittest.TestCase):
    def test_none_is_skip_with_a_reason(self):
        p = spec.find_problem(91)
        action, why = pz._triton_triage(p)
        self.assertEqual(action, "skip")
        self.assertIn("CUDA only", why)

    def test_full_without_files_is_missing(self):
        # No real problem is missing any more (batch 5 is the last one), so use
        # a temporary copy of a real meta.json without its triton/ directory.
        import shutil
        import tempfile
        src = ROOT / "arena" / "problems" / "094-layernorm-backward"
        tmp = Path(tempfile.mkdtemp(prefix="pz_missing_"))
        try:
            shutil.copy(src / "meta.json", tmp / "meta.json")
            import json
            meta = json.loads((tmp / "meta.json").read_text())
            meta["slug"] = "fake-missing"
            (tmp / "meta.json").write_text(json.dumps(meta))
            p = spec.Problem(tmp)
            self.assertNotIn(p.slug, PILOTS | BATCH1 | BATCH2 | BATCH3 | BATCH4 | BATCH5)
            self.assertEqual(pz._triton_triage(p), ("missing", "no triton files yet (A2)"))
            (tmp / "triton").mkdir()
            (tmp / "triton" / "starter.py").write_text("# stub\n")
            p = spec.Problem(tmp)
            self.assertEqual(pz._triton_triage(p), ("verify", ""))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
        self.assertEqual(sum(a == "verify" for a in actions.values()), len(PILOTS | BATCH1 | BATCH2 | BATCH3 | BATCH4 | BATCH5))
        self.assertEqual({s for s, a in actions.items() if a == "verify"}, PILOTS | BATCH1 | BATCH2 | BATCH3 | BATCH4 | BATCH5)
        self.assertEqual(sum(a == "missing" for a in actions.values()), 100 - 3 - len(PILOTS | BATCH1 | BATCH2 | BATCH3 | BATCH4 | BATCH5))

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
            if p.slug in PILOTS | BATCH1 | BATCH2 | BATCH3 | BATCH4 | BATCH5:
                self.assertIn("perf", tr, p.slug)
                self.assertIsInstance(tr["perf"], bool, p.slug)
            else:
                self.assertNotIn("perf", tr, p.slug)
            if p.slug in ("matrix-transpose", "conv1d-valid", "linear-relu", "batched-matmul", "matmul-fp16", "conv2d", "gaussian-blur", "max-pool-2d", "jacobi-2d", "n-body-forces", "nearest-neighbor", "merge-sorted", "nchw-to-nhwc", "hadamard-transform", "causal-depthwise-conv1d",
                          "sliding-window-max", "radix-sort", "sort-floats", "fft-1d", "bfs", "floyd-warshall", "connected-components",
                          "top-p-sampling", "non-max-suppression"):
                self.assertEqual(tr["status"], "adapted")
                self.assertTrue(tr.get("learner_note"))

    def test_cli_missing_is_not_a_failure_but_strict_is(self):
        # There is no real missing problem any more, so drive cmd_arena_verify
        # with a temporary Problem (meta only, no triton/ directory) and a
        # monkeypatched lookup. This keeps the MISSING/--strict exit coverage.
        import contextlib
        import io
        import shutil
        import tempfile
        from arena_engine import spec as spec_mod
        src = ROOT / "arena" / "problems" / "094-layernorm-backward"
        tmp = Path(tempfile.mkdtemp(prefix="pz_a13_verify_"))
        try:
            shutil.copy(src / "meta.json", tmp / "meta.json")
            fake = spec_mod.Problem(tmp)
            class Args:
                lang = "triton"
                problems = [fake.slug]
                strict = False
                verbose = False
            old_find = spec_mod.find_problem
            old_req = pz.system.require_arena
            spec_mod.find_problem = lambda key: fake
            pz.system.require_arena = lambda lang: None
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    with self.assertRaises(SystemExit) as cm:
                        pz.cmd_arena_verify(Args(), pz.C)
                self.assertEqual(cm.exception.code, 0, buf.getvalue())
                self.assertIn("MISSING 1", buf.getvalue())
                Args.strict = True
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    with self.assertRaises(SystemExit) as cm:
                        pz.cmd_arena_verify(Args(), pz.C)
                self.assertEqual(cm.exception.code, 1, buf.getvalue())
                self.assertIn("MISSING 1", buf.getvalue())
            finally:
                spec_mod.find_problem = old_find
                pz.system.require_arena = old_req
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
