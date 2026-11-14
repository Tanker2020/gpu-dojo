"""API tests: old CUDA paths are aliases of /api/track/cuda/..., saved files and progress keys, empty tracks,
and Run being refused (with the reason) when the language cannot run.

Servers run as subprocesses with their own PZ_WORKSPACE (never the real workspace/) and a scratch Triton catalogue.
Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD_PROGRESS = {"p01_map": {"best": 100, "solved": True, "attempts": 3, "last": 100, "last_time": 1700000000.0},
                "p02_zip": {"best": 40, "solved": False, "attempts": 1, "last": 40, "last_time": 1700000100.0}}
SAVED_P01 = "// my saved p01 attempt\n__global__ void k() {}\n"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(env_extra, tmp):
    port = free_port()
    env = {**os.environ, **env_extra}
    p = subprocess.Popen([sys.executable, str(ROOT / "pz.py"), "serve", "--port", str(port)], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(tmp))
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tracks", timeout=1).read()
            return p, f"http://127.0.0.1:{port}"
        except Exception:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("server did not start")


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="pz_api_"))
        cls.ws = cls.tmp / "ws"
        cls.ws.mkdir()
        (cls.ws / "progress.json").write_text(json.dumps(OLD_PROGRESS))
        (cls.ws / "p01_map.cu").write_text(SAVED_P01)
        tri = cls.tmp / "triton_puzzles" / "t01_demo"
        tri.mkdir(parents=True)
        (tri / "meta.json").write_text(json.dumps({"title": "Demo", "number": 1, "chapter": "Start", "summary": "s", "concepts": []}))
        (tri / "lesson.md").write_text("# Demo\n")
        (tri / "starter.py").write_text("# starter\n")
        (tri / "solution.py").write_text("# solution\n")
        metal = cls.tmp / "metal_puzzles" / "m01_demo"
        metal.mkdir(parents=True)
        (metal / "meta.json").write_text(json.dumps({"title": "Demo", "number": 1, "chapter": "Start", "summary": "s",
                                                     "concepts": [], "standard": 2}))
        (metal / "lesson.md").write_text("# Demo\n")
        (metal / "starter.metal").write_text("// starter\n")
        (metal / "solution.metal").write_text("// solution\n")
        base_env = {"PZ_WORKSPACE": str(cls.ws), "PZ_PUZZLES_TRITON": str(cls.tmp / "triton_puzzles"),
                    "PZ_PUZZLES_METAL": str(cls.tmp / "metal_puzzles")}
        cls.p1, cls.url = start(base_env, cls.tmp)
        # A machine with no nvcc, no nvidia-smi and no GPU: PATH holds nothing useful.
        bare = cls.tmp / "bare"
        bare.mkdir()
        cls.ws2 = cls.tmp / "ws2"
        cls.ws2.mkdir()
        cls.p2, cls.bare = start({**base_env, "PZ_WORKSPACE": str(cls.ws2), "PATH": str(bare), "CUDA_HOME": str(bare / "none"),
                                  "PZ_TRITON_PYTHON": str(bare / "no-venv")}, cls.tmp)

    @classmethod
    def tearDownClass(cls):
        for p in (cls.p1, cls.p2):
            p.terminate()
            p.wait(10)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- aliases
    def test_old_paths_equal_cuda_track_paths(self):
        for old, new in [("/api/puzzles", "/api/track/cuda/puzzles"),
                         ("/api/puzzle/p01_map", "/api/track/cuda/puzzle/p01_map"),
                         ("/api/puzzle/p02_zip/solution", "/api/track/cuda/puzzle/p02_zip/solution")]:
            c1, a = call(self.url, old)
            c2, b = call(self.url, new)
            self.assertEqual((c1, c2), (200, 200), old)
            self.assertEqual(a, b, old)

    def test_old_response_shape(self):
        _, d = call(self.url, "/api/puzzles")
        self.assertEqual(list(d), ["puzzles"])
        self.assertEqual(len(d["puzzles"]), 23)
        self.assertTrue({"id", "title", "number", "chapter", "summary", "concepts", "scoring", "progress", "practice"} <= set(d["puzzles"][0]))
        _, p = call(self.url, "/api/puzzle/p01_map")
        self.assertTrue({"id", "title", "lesson", "starter", "code", "progress", "workspace_file"} <= set(p))

    def test_old_workspace_and_progress_still_load(self):
        _, p = call(self.url, "/api/puzzle/p01_map")
        self.assertEqual(p["code"], SAVED_P01)
        self.assertEqual(p["progress"], OLD_PROGRESS["p01_map"])
        self.assertTrue(p["workspace_file"].endswith("p01_map.cu"))
        _, d = call(self.url, "/api/puzzles")
        prog = {x["id"]: x["progress"] for x in d["puzzles"]}
        self.assertEqual(prog["p02_zip"], OLD_PROGRESS["p02_zip"])
        self.assertIsNone(prog["p03_guards"])
        # an unsaved puzzle falls back to its starter
        _, q = call(self.url, "/api/puzzle/p03_guards")
        self.assertEqual(q["code"], q["starter"])

    def test_save_keeps_cuda_paths(self):
        s, _ = call(self.url, "/api/puzzle/p02_zip/save", {"code": "// zip\n"})
        self.assertEqual(s, 200)
        self.assertEqual((self.ws / "p02_zip.cu").read_text(), "// zip\n")
        s, _ = call(self.url, "/api/track/cuda/puzzle/p02_zip/save", {"code": "// zip2\n"})
        self.assertEqual((self.ws / "p02_zip.cu").read_text(), "// zip2\n")
        self.assertEqual(json.loads((self.ws / "progress.json").read_text())["p01_map"], OLD_PROGRESS["p01_map"])

    # ---- arena: per-language API
    def test_arena_saves_cuda_and_triton_code_separately(self):
        cuda = "// cuda saved\n__global__ void k() {}\n"
        tri = "# triton saved\n"
        self.assertEqual(call(self.url, "/api/arena/problem/vector-add/save", {"lang": "cuda", "code": cuda})[0], 200)
        self.assertEqual(call(self.url, "/api/arena/problem/vector-add/save", {"lang": "triton", "code": tri})[0], 200)
        self.assertEqual((self.ws / "arena" / "vector-add" / "cuda.cu").read_text(), cuda)
        self.assertEqual((self.ws / "arena" / "vector-add" / "triton.py").read_text(), tri)
        _, p = call(self.url, "/api/arena/problem/vector-add")
        self.assertEqual(p["code"]["cuda"], cuda)
        self.assertEqual(p["code"]["triton"], tri)
        self.assertNotEqual(p["starters"]["cuda"], p["starters"]["triton"])

    def test_arena_summary_and_payload_progress_per_language(self):
        arena_ws = self.ws / "arena"
        arena_ws.mkdir(exist_ok=True)
        old = (arena_ws / "progress.json").read_text() if (arena_ws / "progress.json").exists() else None
        prog = {"vector-add": {"status": "solved", "attempts": 3, "best_ms": 0.5, "best_tier": "gold",
                               "languages": {"cuda": {"status": "solved", "attempts": 2, "best_ms": 0.5, "best_tier": "gold"},
                                             "triton": {"status": "attempted", "attempts": 1, "best_ms": 0.7, "best_tier": "silver"}}}}
        try:
            (arena_ws / "progress.json").write_text(json.dumps(prog))
            _, d = call(self.url, "/api/arena/problems")
            p = next(x for x in d["problems"] if x["slug"] == "vector-add")
            self.assertEqual(p["language_status"], {"cuda": "full", "triton": "full"})
            self.assertEqual(p["solved_languages"], ["cuda"])
            self.assertEqual(p["language_progress"], {"cuda": "solved", "triton": "attempted"})
            self.assertEqual(p["best_by_language"]["cuda"], {"ms": 0.5, "tier": "gold"})
            self.assertEqual(p["best_by_language"]["triton"], {"ms": 0.7, "tier": "silver"})
            _, pay = call(self.url, "/api/arena/problem/vector-add")
            self.assertEqual(pay["progress_languages"]["triton"]["status"], "attempted")
            self.assertEqual(pay["languages"][0]["solved"], True)
            self.assertEqual(pay["languages"][1]["solved"], False)
            self.assertTrue(pay["languages"][1]["available"])
            self.assertIn("language_notes", pay)
        finally:
            if old is None:
                (arena_ws / "progress.json").unlink(missing_ok=True)
            else:
                (arena_ws / "progress.json").write_text(old)

    def test_arena_editorial_honours_lang(self):
        _, tri = call(self.url, "/api/arena/problem/vector-add/editorial?lang=triton")
        self.assertEqual(tri["language"], "triton")
        self.assertIn("solution.py", tri["approaches"])
        self.assertIsInstance(tri["language_note"], str)
        self.assertIn("reason", tri["triton_notes"])
        self.assertIn("note", tri["triton_notes"])
        _, cuda = call(self.url, "/api/arena/problem/vector-add/editorial?lang=cuda")
        self.assertEqual(cuda["language"], "cuda")
        self.assertIn("solution.cu", cuda["approaches"])
        self.assertIsNone(cuda["triton_notes"])
        _, hist = call(self.url, "/api/arena/problem/histogram/editorial?lang=triton")
        self.assertTrue(hist["language_note"])
        self.assertTrue(hist["triton_notes"]["note"])

    def test_arena_requirements_and_learner_note(self):
        pilots = ("vector-add", "matrix-addition", "reduction-sum", "segmented-prefix-sum", "histogram",
                  "gemm", "top-k", "embedding-lookup", "stream-compaction", "quantize-int8", "scatter-add", "spmv-csr")
        for slug in pilots:
            _, p = call(self.url, "/api/arena/problem/" + slug)
            req = p["requirements"]["triton"]
            self.assertIn("Write `solve(...)` in Python", req, slug)
            self.assertIn("Exactly what Python may call", req, slug)
            self.assertIn("torch.empty", req, slug)
            self.assertIn("new_empty", req, slug)
            self.assertNotIn("torch.from_numpy", req, slug)
            self.assertNotIn("C++ linkage", req, slug)
            self.assertEqual(req.count("Write `solve(...)` in Python"), 1, slug)
            self.assertTrue(req.find("Write `solve(...)` in Python") > 0, slug)   # problem bullets come first
        _, vec = call(self.url, "/api/arena/problem/vector-add")
        tri = next(l for l in vec["languages"] if l["id"] == "triton")
        self.assertEqual(tri["learner_note"], "")           # full: no note line
        _, gemm = call(self.url, "/api/arena/problem/gemm")
        tri = next(l for l in gemm["languages"] if l["id"] == "triton")
        self.assertIn("task is the same", tri["learner_note"])   # adapted: generic learner note
        _, saxpy = call(self.url, "/api/arena/problem/saxpy")
        self.assertIn("Write `solve(...)` in Python", saxpy["requirements"]["triton"])
        _, none = call(self.url, "/api/arena/problem/int8-gemm")
        self.assertNotIn("triton", none["requirements"])

    def test_triton_allowlist_text_is_generated_from_the_rules(self):
        import arena_api
        from arena_engine import languages
        text = arena_api.triton_generic_requirements()
        for name in languages.TRITON_TENSOR_METHODS:
            self.assertIn("`" + name + "`", text)
        for name in languages.TRITON_CUDA_CALLS:
            self.assertIn("`torch.cuda." + name + "`", text)
        for name in ("torch.empty", "torch.zeros", "torch.empty_like", "torch.arange", "torch.tensor",
                     "torch.numel", "len(", "isinstance("):
            self.assertIn("`" + name, text)

    def test_arena_none_and_program_reject_triton_with_400(self):
        s, e = call(self.url, "/api/arena/problem/int8-gemm/run", {"lang": "triton", "code": "x = 1"})
        self.assertEqual(s, 400, e)
        self.assertIn("CUDA only", e["error"])
        s, e = call(self.url, "/api/arena/problem/e2e-vector-add/run", {"lang": "triton", "code": "x = 1"})
        self.assertEqual(s, 400, e)
        self.assertIn("CUDA only", e["error"])
        s, e = call(self.url, "/api/arena/problem/int8-gemm/submit", {"lang": "triton", "code": "x = 1"})
        self.assertEqual(s, 400, e)

    def test_arena_missing_triton_files_are_coming_soon(self):
        # Batch 5 filled the last real missing problem. Exercise the same API
        # path with a temporary Problem that has a meta.json but no triton/
        # directory, so `available` is false and the editorial is refused.
        import arena_api
        from arena_engine import spec as spec_mod
        src = ROOT / "arena" / "problems" / "094-layernorm-backward"
        tmp = Path(tempfile.mkdtemp(prefix="pz_api_missing_"))
        shutil.copy(src / "meta.json", tmp / "meta.json")
        shutil.copy(src / "description.md", tmp / "description.md")
        fake = spec_mod.Problem(tmp)
        old = arena_api.spec.find_problem
        arena_api.spec.find_problem = lambda slug: fake
        try:
            payload = arena_api.problem_payload(fake.slug)
            tri = next(l for l in payload["languages"] if l["id"] == "triton")
            self.assertEqual(tri["status"], "full")
            self.assertFalse(tri["available"])
            with self.assertRaises(arena_api.ApiError) as cm:
                arena_api.editorial(fake.slug, "triton")
            self.assertIn("not available", str(cm.exception))
        finally:
            arena_api.spec.find_problem = old
            shutil.rmtree(tmp, ignore_errors=True)

    def test_arena_summary_fields_are_present(self):
        _, d = call(self.url, "/api/arena/problems")
        for p in d["problems"]:
            self.assertTrue({"language_status", "solved_languages", "best_by_language"} <= set(p), p["slug"])

    # ---- tracks
    def test_tracks_listing(self):
        _, t = call(self.url, "/api/tracks")
        by = {x["id"]: x for x in t["tracks"]}
        self.assertEqual(list(by), ["cuda", "triton", "metal"])
        self.assertEqual(by["cuda"]["count"], 23)
        self.assertEqual(by["cuda"]["route"], "#/puzzles")
        self.assertEqual(by["metal"]["count"], 1)
        self.assertTrue(by["metal"]["has_runner"])
        self.assertEqual(by["triton"]["editor_mode"], "python")
        self.assertEqual([p["id"] for p in call(self.url, "/api/track/metal/puzzles")[1]["puzzles"]], ["m01_demo"])

    def test_real_track_directories_exist(self):
        for d in ("puzzles_triton", "puzzles_metal"):
            self.assertTrue((ROOT / d).is_dir())
            self.assertTrue(any((ROOT / d).glob("*/meta.json")))

    def test_unknown_track_and_puzzle(self):
        self.assertEqual(call(self.url, "/api/track/nope/puzzles")[0], 404)
        self.assertEqual(call(self.url, "/api/track/metal/puzzle/x")[0], 404)
        self.assertEqual(call(self.url, "/api/puzzle/nope")[0], 404)

    def test_new_track_saves_under_track_directory_and_progress_prefix(self):
        _, d = call(self.url, "/api/track/triton/puzzles")
        self.assertEqual([x["id"] for x in d["puzzles"]], ["t01_demo"])
        self.assertEqual(d["puzzles"][0]["practice"], [])
        _, p = call(self.url, "/api/track/triton/puzzle/t01_demo")
        self.assertEqual((p["track"], p["language"], p["ext"], p["editor_mode"]), ("triton", "triton", "py", "python"))
        self.assertEqual(p["code"], "# starter\n")
        call(self.url, "/api/track/triton/puzzle/t01_demo/save", {"code": "# mine\n"})
        self.assertEqual((self.ws / "triton" / "t01_demo.py").read_text(), "# mine\n")
        self.assertFalse((self.ws / "t01_demo.py").exists())
        self.assertEqual(call(self.url, "/api/track/triton/puzzle/t01_demo")[1]["code"], "# mine\n")
        _, r = call(self.url, "/api/track/triton/puzzle/t01_demo/reset", {})
        self.assertEqual(r["code"], "# starter\n")
        self.assertEqual(call(self.url, "/api/track/triton/puzzle/t01_demo/solution")[1], {"solution": "# solution\n"})
        # the same id is not visible on the CUDA track
        self.assertEqual(call(self.url, "/api/puzzle/t01_demo")[0], 404)

    def test_metal_track_payload_save_and_blocked_run(self):
        _, p = call(self.url, "/api/track/metal/puzzle/m01_demo")
        self.assertEqual((p["track"], p["language"], p["ext"], p["editor_mode"]), ("metal", "metal", "metal", "text/x-c++src"))
        self.assertEqual(p["code"], "// starter\n")
        call(self.url, "/api/track/metal/puzzle/m01_demo/save", {"code": "// mine\n"})
        self.assertEqual((self.ws / "metal" / "m01_demo.metal").read_text(), "// mine\n")
        self.assertFalse((self.ws / "m01_demo.metal").exists())
        _, r = call(self.url, "/api/track/metal/puzzle/m01_demo/reset", {})
        self.assertEqual(r["code"], "// starter\n")
        self.assertEqual(call(self.url, "/api/track/metal/puzzle/m01_demo/solution")[1], {"solution": "// solution\n"})
        s, e = call(self.url, "/api/track/metal/puzzle/m01_demo/run", {"code": "// mine\n"})
        self.assertEqual(s, 409, e)
        self.assertIn("Metal", e["error"])
        self.assertFalse(e["can_run"])

    def test_progress_keys_of_other_tracks_do_not_leak_into_cuda(self):
        sys.path.insert(0, str(ROOT / "checker"))
        # exercise runner directly against a scratch progress file
        import runner
        saved = runner.PROGRESS, runner.WORKSPACE
        try:
            runner.WORKSPACE = self.tmp / "ws3"
            runner.PROGRESS = runner.WORKSPACE / "progress.json"
            runner.record_progress("p01_map", {"score": {"total": 50}, "solved": False})
            runner.record_progress("t01_demo", {"score": {"total": 100}, "solved": True}, "triton")
            raw = json.loads(runner.PROGRESS.read_text())
            self.assertEqual(sorted(raw), ["p01_map", "triton/t01_demo"])
            self.assertEqual(sorted(runner.load_progress()), ["p01_map"])
            self.assertEqual(sorted(runner.load_progress("triton")), ["t01_demo"])
        finally:
            runner.PROGRESS, runner.WORKSPACE = saved

    # ---- system
    def test_system_endpoint(self):
        for _ in range(100):
            _, s = call(self.url, "/api/system")
            if not s["checking"]:
                break
            time.sleep(0.2)
        self.assertEqual(set(s["languages"]), {"cuda", "triton", "metal"})
        for r in s["languages"].values():
            self.assertIn(r["can_run"], (True, False))
            self.assertTrue(r["reason"])
        s2 = call(self.url, "/api/system?refresh=1")[1]
        self.assertIn("languages", s2)

    def test_bare_machine_pages_load_and_run_is_refused_with_reason(self):
        for _ in range(100):
            _, s = call(self.bare, "/api/system")
            if not s["checking"]:
                break
            time.sleep(0.2)
        L = s["languages"]
        self.assertFalse(L["cuda"]["can_run"])
        self.assertIn("nvcc", L["cuda"]["reason"])
        self.assertFalse(L["triton"]["can_run"])
        self.assertFalse(L["metal"]["can_run"])
        with urllib.request.urlopen(self.bare + "/") as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(call(self.bare, "/api/puzzles")[0], 200)
        self.assertEqual(call(self.bare, "/api/arena/problems")[0], 200)
        self.assertEqual(call(self.bare, "/api/gpu")[1]["name"], "unknown")
        s, e = call(self.bare, "/api/puzzle/p01_map/run", {"code": "int x;"})
        self.assertEqual(s, 409)
        self.assertIn("nvcc", e["error"])
        self.assertTrue(e["fix"])
        self.assertFalse(e["can_run"])
        s, e = call(self.bare, "/api/track/triton/puzzle/t01_demo/run", {"code": "x = 1"})
        self.assertEqual(s, 409)
        s, e = call(self.bare, "/api/arena/problem/vector-add/run", {"lang": "cuda", "code": "x"})
        self.assertEqual(s, 409, e)
        self.assertIn("nvcc", e["error"])
        s, e = call(self.bare, "/api/arena/problem/vector-add/submit", {"lang": "cuda", "code": "x"})
        self.assertEqual(s, 409)

    def test_triton_run_is_never_a_success_or_crash(self):
        s, e = call(self.url, "/api/track/triton/puzzle/t01_demo/run", {"code": "x = 1"})
        # 409 if this machine cannot run Triton. Otherwise the Triton runner judges it (the scratch puzzle has no test.py): never a success.
        self.assertTrue(s == 409 or (s == 200 and not e["solved"] and e["verdict"] != "Accepted"), e)


if __name__ == "__main__":
    unittest.main()
