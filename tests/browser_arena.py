#!/usr/bin/env python3
"""Browser test for the arena language API/UI (A1.4), headless Chrome over DevTools, stdlib only.

Loads #/arena and #/arena/vector-add at 1280 and 360 px in both themes, checks
that the CUDA and Triton code stay separate while switching, the language
filter, a Triton Run and Submit (memory card), the disabled coming-soon/CUDA-only
language options, and that nothing scrolls sideways or raises a JS error.

  python3 tests/browser_arena.py [--port 8150] [--cdp-port 9360] [--shots DIR] [--skip-runs]
Starts its own server with a scratch PZ_WORKSPACE and its own headless Chrome.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from browser_lessons import CDP, up, free_port  # noqa: E402

CUDA_SAVED = "// CUDA code saved by browser_arena (must stay separate)\n"
TRI_SOLUTION = (ROOT / "arena" / "problems" / "001-vector-add" / "triton" / "solution.py").read_text()


def post_json(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


class Run:
    def __init__(self, a):
        self.a = a
        self.tmp = Path(tempfile.mkdtemp(prefix="pz_browser_arena_"))
        self.shots = Path(a.shots) if a.shots else self.tmp / "shots"
        self.shots.mkdir(parents=True, exist_ok=True)
        self.procs = []
        self.checks = 0
        self.fail = []
        self.nshots = 0

    def check(self, ok, msg):
        self.checks += 1
        if not ok:
            self.fail.append(msg)
            print("  FAIL:", msg)

    def start(self):
        a = self.a
        self.base = f"http://127.0.0.1:{a.port}/"
        if not up(self.base + "api/tracks"):
            env = {**os.environ, "PZ_WORKSPACE": str(self.tmp / "ws"), "PZ_TRITON_CACHE": str(self.tmp / "tcache")}
            self.procs.append(subprocess.Popen([sys.executable, str(ROOT / "pz.py"), "serve", "--port", str(a.port)],
                                               env=env, cwd=str(self.tmp), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            for _ in range(200):
                if up(self.base + "api/tracks"):
                    break
                time.sleep(0.1)
        if not up(f"http://127.0.0.1:{a.cdp_port}/json/version"):
            chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")
            self.procs.append(subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                                                f"--remote-debugging-port={a.cdp_port}",
                                                f"--user-data-dir={self.tmp / 'profile'}", "--window-size=1280,1000", "about:blank"],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            for _ in range(200):
                if up(f"http://127.0.0.1:{a.cdp_port}/json/version"):
                    break
                time.sleep(0.1)
        self.c = CDP(a.cdp_port)
        for m in ("Page.enable", "Runtime.enable", "Log.enable"):
            self.c.call(m)
        # Seed one CUDA and one Triton file for the same problem; the UI must keep both.
        post_json(self.base + "api/arena/problem/vector-add/save", {"lang": "cuda", "code": CUDA_SAVED})
        post_json(self.base + "api/arena/problem/vector-add/save", {"lang": "triton", "code": TRI_SOLUTION})
        # A solved problem in both languages, so the list can show per-language badges.
        arena_ws = self.tmp / "ws" / "arena"
        arena_ws.mkdir(parents=True, exist_ok=True)
        (arena_ws / "progress.json").write_text(json.dumps({"vector-add": {
            "status": "solved", "attempts": 2, "best_ms": 0.5, "best_tier": "gold",
            "languages": {"cuda": {"status": "solved", "attempts": 1, "best_ms": 0.5, "best_tier": "gold"},
                          "triton": {"status": "solved", "attempts": 1, "best_ms": 0.7, "best_tier": "silver"}}}}))

    def stop(self):
        try:
            self.c.close()
        except Exception:
            pass
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(10)
            except Exception:
                p.kill()
        shutil.rmtree(self.tmp / "profile", ignore_errors=True)

    def viewport(self, w, h=1000):
        self.c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=w < 600)

    def wait(self, expr, timeout=30):
        for _ in range(int(timeout / 0.1)):
            if self.c.eval(expr):
                return True
            time.sleep(0.1)
        return False

    def open(self, route, w, theme):
        c = self.c
        self.viewport(w)
        c.call("Page.navigate", url=self.base + "?t=%d" % (time.time() * 1000))
        time.sleep(0.4)
        c.eval(f"localStorage.setItem('pz.theme', '{theme}')", False)
        c.events.clear()
        c.call("Page.navigate", url=self.base + "?t=%d%s" % (time.time() * 1000, route))
        for _ in range(120):
            time.sleep(0.15)
            ready = c.eval("document.readyState === 'complete' && (!!document.querySelector('.ar-table') || "
                           "(!!document.querySelector('.ar-title') && typeof state !== 'undefined' && state.current && state.current.editor))")
            if ready:
                break
        self.wait("typeof state === 'undefined' || !state.system || !state.system.checking", 20)
        time.sleep(0.3)

    def errors(self, tag):
        errs = self.c.errors()
        self.check(not errs, f"{tag}: JavaScript errors: {errs[:3]}")

    def sideways(self, tag):
        sw = self.c.eval("[document.documentElement.scrollWidth, window.innerWidth]")
        self.check(sw[0] <= sw[1] + 1, f"{tag}: page scrolls sideways ({sw[0]} > {sw[1]})")
        host = self.c.eval("(() => { const e = document.querySelector('.ar-table-host, .ar-table, .lesson-scroll'); return e ? [e.scrollWidth, e.clientWidth] : null; })()")
        if host:
            self.check(host[0] <= host[1] + 1, f"{tag}: content scrolls sideways ({host[0]} > {host[1]})")

    def shot(self, name):
        self.nshots += 1
        self.c.shot(str(self.shots / (name + ".png")))

    def select_lang(self, lang):
        self.c.eval("(() => { const s = document.querySelector('.lang-select'); s.value = %s; s.dispatchEvent(new Event('change')); })()" % json.dumps(lang), False)
        return self.wait("state.current && state.current.lang === %s" % json.dumps(lang), 15)

    def langs(self):
        return self.c.eval("[...document.querySelectorAll('.lang-select option')].map(o => ({value:o.value, text:o.textContent, disabled:o.disabled, title:o.title}))")

    def run(self):
        self.open("#/arena/vector-add", 1280, "dark")
        self.check(self.c.eval("state.current.lang") == "cuda", "vector-add does not start on CUDA")
        self.check(self.c.eval("state.current.editor.getValue()") == CUDA_SAVED, "CUDA saved code did not load")
        self.check(self.select_lang("triton"), "could not switch to Triton")
        self.check(self.c.eval("state.current.editor.getValue()") == TRI_SOLUTION, "Triton saved code did not load")
        self.check(self.c.eval("state.current.codes.cuda") == CUDA_SAVED, "CUDA code was overwritten while switching")
        self.check(self.select_lang("cuda"), "could not switch back to CUDA")
        self.check(self.c.eval("state.current.editor.getValue()") == CUDA_SAVED, "CUDA code did not come back")
        self.check(self.select_lang("triton"), "could not switch to Triton again")
        self.wait("!!document.querySelector('.ar-desc')", 10)
        tri_desc = self.c.eval("document.querySelector('.ar-desc').textContent")
        self.check("C++ linkage" not in tri_desc, "Triton description still shows C++ linkage")
        self.check("Write solve(...) in Python" in tri_desc and "torch.empty" in tri_desc,
                   "Triton requirements did not replace the CUDA list")
        self.check(self.select_lang("cuda"), "could not switch back to CUDA after the requirements check")
        cuda_desc = self.c.eval("document.querySelector('.ar-desc').innerText")
        self.check("C++ linkage" in cuda_desc, "CUDA requirements did not come back")
        self.errors("language switch")

        # CUDA-only options stay visible but disabled. There is no real
        # "missing Triton files" problem left after batch 5, so that specific
        # UI state is covered by the fake-Problem API/unit tests instead.
        self.open("#/arena/layernorm-backward", 1280, "dark")
        L = {x["value"]: x for x in self.langs()}
        self.check("triton" in L and not L["triton"]["disabled"], "layernorm-backward: Triton files should now be available")
        self.check("coming soon" not in L["triton"]["text"], "layernorm-backward: Triton still says coming soon")
        self.open("#/arena/int8-gemm", 1280, "dark")
        L = {x["value"]: x for x in self.langs()}
        self.check("triton" in L and L["triton"]["disabled"], "int8-gemm: Triton none is not disabled")
        self.check("CUDA only" in L["triton"]["text"], "int8-gemm: Triton none does not say CUDA only")
        self.check(bool(L["triton"]["title"]), "int8-gemm: the disabled Triton option has no reason in its title")

        # list language filter
        self.open("#/arena", 1280, "dark")
        total = self.c.eval("document.querySelectorAll('.prow').length")
        badges = self.c.eval("(document.querySelector('.prow[data-slug=vector-add]') || {querySelectorAll: () => []}).querySelectorAll('.lang-badge.solved').length")
        self.check(badges == 2, f"vector-add shows {badges} per-language solved badges, expected 2")
        sax = self.c.eval("[...document.querySelector('.prow[data-slug=layernorm-backward]').querySelectorAll('.lang-badge')].map(e => e.textContent)")
        self.check(any("Triton" in x for x in sax) and not any("soon" in x for x in sax), f"layernorm-backward badges are {sax}")
        none_badges = self.c.eval("[...document.querySelector('.prow[data-slug=int8-gemm]').querySelectorAll('.lang-badge')].map(e => e.textContent)")
        self.check(not any("Triton" in x for x in none_badges), f"int8-gemm should have no Triton badge: {none_badges}")
        self.c.eval("(() => { const s = [...document.querySelectorAll('.ar-select')].find(x => x.getAttribute('aria-label') === 'Language'); s.value = 'triton'; s.dispatchEvent(new Event('change')); })()", False)
        time.sleep(0.3)
        filtered = self.c.eval("document.querySelectorAll('.prow').length")
        self.check(0 < filtered < total, f"language filter did not reduce the table ({filtered} of {total})")

        # Triton view + run/submit
        self.open("#/arena/histogram", 1280, "dark")
        self.check(self.select_lang("triton"), "histogram: could not switch to Triton")
        note = self.c.eval("document.querySelector('.lang-note').textContent")
        self.check(note == "", "histogram: a full Triton problem should have no note line")
        self.c.eval("[...document.querySelectorAll('.ptab')].find(a => a.textContent === 'Editorial').click()", False)
        self.wait("!!document.querySelector('.spoiler-gate, .triton-notes')", 10)
        if self.c.eval("!!document.querySelector('.spoiler-gate button')"):
            self.c.eval("document.querySelector('.spoiler-gate button').click()", False)
        self.check(self.wait("!!document.querySelector('.triton-notes')", 15), "histogram: Triton notes section missing")
        notes = self.c.eval("document.querySelector('.triton-notes').innerText")
        self.check("Triton notes" in notes and len(notes) > 20, "histogram: Triton notes section is empty")
        running = self.c.eval("(() => { const d = document.createElement('div'); renderArenaRunning(d, 'submit', 'triton'); return d.innerText; })()")
        self.check("Python process" in running and "no compute-sanitizer" in running, "Triton running text does not mention Python/no compute-sanitizer")
        # adapted problem: the non-spoiler note line is the generic learner sentence
        self.open("#/arena/gemm", 1280, "dark")
        self.check(self.select_lang("triton"), "gemm: could not switch to Triton")
        note = self.c.eval("document.querySelector('.lang-note').textContent")
        self.check(note.startswith("Adapted for Triton:") and "task is the same" in note, f"gemm: adapted learner note is missing ({note})")
        style = self.c.eval("(() => { const s = getComputedStyle(document.querySelector('.lang-note')); return [s.whiteSpace, s.textOverflow]; })()")
        self.check(style[0] == "normal" and style[1] != "ellipsis", f"gemm: the note line is ellipsized ({style})")
        self.shot("arena_gemm_triton_1280_dark")
        self.open("#/arena/vector-add", 1280, "dark")
        self.check(self.select_lang("triton"), "vector-add: could not switch to Triton")
        if not self.a.skip_runs:
            self.c.eval("document.querySelector('.btn.run').click()", False)
            self.check(self.wait("state.current.result && state.current.result.state === 'done'", 180), "Triton Run did not finish")
            v = self.c.eval("state.current.result.res.verdict")
            self.check(v == "Passed", f"Triton Run verdict is {v}")
            self.check(self.c.eval("state.current.result.res.language") == "triton", "Run result language is not triton")
            self.c.eval("document.querySelector('.btn.primary.submit').click()", False)
            self.check(self.wait("state.current.result && state.current.result.state === 'done'", 240), "Triton Submit did not finish")
            v = self.c.eval("state.current.result.res.verdict")
            self.check(v == "Accepted", f"Triton Submit verdict is {v}")
            has_mem = self.c.eval("[...document.querySelectorAll('.res-h')].some(e => e.textContent === 'Memory check (partial)')")
            self.check(has_mem, "Triton Submit did not render the memory card")
            lists = self.c.eval("document.querySelectorAll('.mem-list').length")
            self.check(lists >= 2, f"memory card has {lists} checked/not-checked lists")
            self.check(self.c.eval("state.current.data.progress_languages.triton.status") == "solved", "progress_languages.triton was not updated")
            self.shot("arena_vector-add_triton_submit_1280_dark")
            self.c.eval("(() => { const h = [...document.querySelectorAll('.res-h')].find(e => e.textContent === 'Memory check (partial)'); if (h) h.scrollIntoView({block: 'center'}); })()", False)
            time.sleep(0.3)
            self.shot("arena_vector-add_triton_memory_1280_dark")
        # batch 1: the shared generated requirements block is visible
        self.open("#/arena/saxpy", 1280, "dark")
        self.check(self.select_lang("triton"), "saxpy: could not switch to Triton")
        self.wait("!!document.querySelector('.ar-desc')", 10)
        req = self.c.eval("document.querySelector('.ar-req').textContent")
        self.check("Exactly what Python may call" in req, "saxpy: the shared allowlist block is missing")
        self.check("must not be modified" in req, "saxpy: the problem-specific bullets are missing")
        self.check("device pointer" not in req.lower(), "saxpy: Triton requirements still say device pointer")
        self.errors("Triton view/run")

    def run_pages(self):
        pages = [("arena_list", "#/arena"), ("arena_vector-add", "#/arena/vector-add"), ("arena_histogram", "#/arena/histogram")]
        for name, route in pages:
            for w in (1280, 360):
                for theme in ("dark", "light"):
                    tag = f"{name}@{w}/{theme}"
                    print(tag, "...", flush=True)
                    self.open(route, w, theme)
                    self.errors(tag)
                    self.sideways(tag)
                    self.shot(f"{name}_{w}_{theme}")
        # Triton views (same problem pages)
        for name in ("vector-add", "histogram", "saxpy"):
            for w in (1280, 360):
                for theme in ("dark", "light"):
                    tag = f"arena_{name}_triton@{w}/{theme}"
                    self.open("#/arena/" + name, w, theme)
                    self.check(self.select_lang("triton"), f"{tag}: could not switch to Triton")
                    self.errors(tag)
                    self.sideways(tag)
                    self.shot(f"arena_{name}_triton_{w}_{theme}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=free_port())
    ap.add_argument("--cdp-port", type=int, default=free_port())
    ap.add_argument("--shots", default=None)
    ap.add_argument("--skip-runs", action="store_true", help="do not press Run/Submit for Triton")
    a = ap.parse_args()
    r = Run(a)
    try:
        r.start()
        r.run_pages()
        r.run()
    finally:
        r.stop()
    print(f"\n{r.checks} checks, {len(r.fail)} failed, {r.nshots} screenshots in {r.shots}")
    for f in r.fail:
        print(" -", f)
    sys.exit(1 if r.fail else 0)


if __name__ == "__main__":
    main()
