"""Tiny stdlib-only web server for the CUDA Puzzles app.

  GET  /                          -> web/index.html (and other static files under web/)
  GET  /api/tracks                -> the learning tracks (cuda, triton, metal) with puzzle counts
  GET  /api/system[?refresh=1]    -> what this machine can run, per language (checker/system.py)
  GET  /api/track/<track>/puzzles           -> catalogue + progress of one track
  GET  /api/track/<track>/puzzle/<id>[/solution]
  POST /api/track/<track>/puzzle/<id>/{save,reset,run}
  The old paths below are the CUDA track under its original names (same responses):
  GET  /api/puzzles               -> catalogue + progress
  GET  /api/puzzle/<id>           -> lesson, starter, your saved code
  GET  /api/puzzle/<id>/solution  -> reference solution (only when you ask for it)
  POST /api/puzzle/<id>/save      {code}
  POST /api/puzzle/<id>/reset
  POST /api/puzzle/<id>/run       {code}  -> full check result
  GET  /api/glossary              -> learning/glossary.json (terms shown as hover/tap definitions in lessons)
  GET  /api/gpu
  /api/arena/*                    -> LeetCUDA track (see arena_api.py)
"""

from __future__ import annotations

import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent / "checker"))
import live_lint  # noqa: E402
import runner  # noqa: E402
import system  # noqa: E402
import tracks  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena_api  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
GLOSSARY = Path(__file__).resolve().parent / "learning" / "glossary.json"


class Handler(BaseHTTPRequestHandler):
    server_version = "CudaPuzzles/1.0"

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("  %s\n" % (fmt % args))

    # ---- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def _static(self, path: str):
        rel = path.lstrip("/") or "index.html"
        f = (WEB / rel).resolve()
        if WEB not in f.parents and f != WEB or not f.is_file():
            f = WEB / "index.html"
        data = f.read_bytes()
        self.send_response(200)
        ctype = mimetypes.guess_type(str(f))[0] or ("text/plain; charset=utf-8" if f.name.startswith("LICENSE") else "application/octet-stream")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _puzzle_payload(self, pid: str, track: str = "cuda") -> dict:
        meta = runner.get_puzzle(pid, track)
        d = meta.pop("dir")
        t = tracks.get_track(track)
        wf = runner.workspace_file(pid, track)
        try:
            shown = str(wf.relative_to(runner.ROOT))
        except ValueError:      # PZ_WORKSPACE outside the project
            shown = str(wf)
        data_file = d / "data.json"      # measurements a lesson cites (viz blocks and {{...}} values)
        lesson_data = {}
        if data_file.is_file():
            try:
                lesson_data = json.loads(data_file.read_text()).get("measurements", {})
            except ValueError:
                lesson_data = {}
        return {
            **meta,
            "lesson_data": lesson_data,
            "track": track, "language": t["language"], "ext": t["ext"], "editor_mode": t["editor_mode"],
            "lesson": (d / "lesson.md").read_text(),
            "starter": runner.starter_file(pid, track).read_text(),
            "code": runner.load_code(pid, track),
            "progress": runner.load_progress(track).get(pid),
            "workspace_file": shown,
        }

    def _puzzles_payload(self, track: str) -> dict:
        prog = runner.load_progress(track)
        items = [{k: m.get(k) for k in ("id", "title", "number", "chapter", "summary", "concepts", "scoring")}
                 | {"progress": prog.get(m["id"])} for m in runner.list_puzzles(track)]
        practice = arena_api.practice_index() if track == "cuda" else {}
        for it in items:
            it["practice"] = [{k: v for k, v in x.items() if k != "id"} for x in practice.get(it["id"], [])]
        return {"puzzles": items}

    def _tracks_payload(self) -> dict:
        out = []
        for tid, t in tracks.TRACKS.items():
            prog = runner.load_progress(tid)
            ps = runner.list_puzzles(tid)
            out.append({"id": tid, "language": t["language"], "ext": t["ext"], "editor_mode": t["editor_mode"],
                        "route": "#/puzzles" if tid == "cuda" else "#/learn/" + tid,
                        "count": len(ps), "solved": sum(1 for p in ps if (prog.get(p["id"]) or {}).get("solved")),
                        "has_runner": t["runner"] in runner.RUNNERS})
        return {"tracks": out}

    def _blocked(self, e: "system.RunBlocked"):
        return self._json({"error": e.reason, "fix": e.fix, "can_run": False, "language": e.language}, 409)

    # ---- routes
    @staticmethod
    def _split(path: str):
        """-> (track, parts) where parts is the path as the old CUDA routes spell it: ['api', 'puzzle', id, ...]."""
        parts = path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["api", "track"]:
            track = parts[2]
            if track not in tracks.TRACKS:
                raise KeyError(track)
            return track, ["api"] + parts[3:]
        return "cuda", parts

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        try:
            if path == "/api/system":
                if parse_qs(url.query).get("refresh"):
                    system.refresh()
                return self._json(system.snapshot())
            if path == "/api/tracks":
                return self._json(self._tracks_payload())
            if path.startswith("/api/arena/"):
                return self._json(arena_api.handle_get(path, parse_qs(url.query)))
            if path == "/api/glossary":
                return self._json(json.loads(GLOSSARY.read_text()) if GLOSSARY.is_file() else {"schema": 1, "terms": {}})
            if path == "/api/gpu":
                return self._json(runner.gpu_info())
            track, parts = self._split(path)
            if parts == ["api", "puzzles"]:
                return self._json(self._puzzles_payload(track))
            if len(parts) >= 3 and parts[:2] == ["api", "puzzle"]:
                pid = parts[2]
                if len(parts) == 3:
                    return self._json(self._puzzle_payload(pid, track))
                if parts[3] == "solution":
                    runner.get_puzzle(pid, track)
                    return self._json({"solution": runner.solution_file(pid, track).read_text()})
            if path.startswith("/api/"):
                return self._json({"error": "not found"}, 404)
            return self._static(path)
        except KeyError:
            return self._json({"error": "unknown puzzle"}, 404)
        except arena_api.ApiError as e:
            return self._json({"error": str(e)}, e.code)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/lint":
                try:
                    return self._json(live_lint.lint(self._body()))
                except KeyError:
                    return self._json({"error": "unknown puzzle or problem"}, 404)
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
            if path.startswith("/api/arena/"):
                return self._json(arena_api.handle_post(path, self._body()))
            track, parts = self._split(path)
            if len(parts) == 4 and parts[:2] == ["api", "puzzle"]:
                pid, action = parts[2], parts[3]
                runner.get_puzzle(pid, track)
                if action == "save":
                    runner.save_code(pid, self._body()["code"], track)
                    return self._json({"ok": True})
                if action == "reset":
                    return self._json({"code": runner.reset_code(pid, track)})
                if action == "run":
                    code = self._body()["code"]
                    runner.save_code(pid, code, track)
                    system.require(tracks.get_track(track)["language"])
                    if tracks.get_track(track)["runner"] not in runner.RUNNERS:
                        return self._json({"error": f"The {track} runner is not built yet; lessons and editing work."}, 501)
                    return self._json(runner.check(pid, code, track=track))
            return self._json({"error": "not found"}, 404)
        except system.RunBlocked as e:
            return self._blocked(e)
        except KeyError:
            return self._json({"error": "unknown puzzle"}, 404)
        except arena_api.ApiError as e:
            return self._json({"error": str(e)}, e.code)
        except Exception as e:  # report instead of dropping the connection
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def serve(host: str = "127.0.0.1", port: int = 8000):
    httpd = ThreadingHTTPServer((host, port), Handler)
    system.start_background()   # probes run in threads: a slow `import torch` never delays the first page
    print(f"CUDA Puzzles running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
