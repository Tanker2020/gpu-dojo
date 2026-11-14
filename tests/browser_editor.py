#!/usr/bin/env python3
"""Browser checks for the editor autocomplete and live lint (stdlib only).

  python3 tests/browser_editor.py [--port 8150] [--cdp-port 9360] [--shots DIR]

Starts its own server with a scratch PZ_WORKSPACE and its own headless Chrome.
Checks: tl./CUDA member popups accept with Enter, closebrackets, Ctrl-/ comment,
Triton syntax marker, CUDA nvcc marker after the debounce, Ctrl-Enter still runs,
no console errors, and popup/lint screenshots in both themes at 1280 and 360.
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
from browser_lessons import CDP, up  # noqa: E402

CUDA_CLEAN = ("#include <cuda_runtime.h>\n\n"
              "__global__ void k(float* c) { c[0] = 0.0f; }\n\n"
              "void solve(const float* A, const float* B, float* C, int N) { k<<<1, 1>>>(C); }\n")
TRI_CLEAN = ("import triton\nimport triton.language as tl\n\n"
             "@triton.jit\ndef k(x):\n    pass\n\n"
             "def solve(A, B, C, N):\n    k[(1,)](A)\n")


def post_json(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


class Run:
    def __init__(self, a):
        self.a = a
        self.tmp = Path(tempfile.mkdtemp(prefix="pz_browser_editor_"))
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
        post_json(self.base + "api/arena/problem/vector-add/save", {"lang": "cuda", "code": CUDA_CLEAN})
        post_json(self.base + "api/arena/problem/vector-add/save", {"lang": "triton", "code": TRI_CLEAN})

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

    def open(self, route, w=1280, theme="dark"):
        c = self.c
        self.viewport(w)
        c.call("Page.navigate", url=self.base + "?t=%d" % (time.time() * 1000))
        time.sleep(0.35)
        c.eval(f"localStorage.setItem('pz.theme', '{theme}')", False)
        c.events.clear()
        c.call("Page.navigate", url=self.base + "?t=%d%s" % (time.time() * 1000, route))
        self.wait("document.readyState === 'complete' && typeof state !== 'undefined' && state.current && "
                  "state.current.editor && state.current.editor.kind === 'codemirror'", 25)
        self.wait("typeof state === 'undefined' || !state.system || !state.system.checking", 20)
        time.sleep(0.35)

    def shot(self, name):
        self.nshots += 1
        self.c.shot(str(self.shots / (name + ".png")))

    def set_code(self, text):
        self.c.eval("(() => { const cm = document.querySelector('.CodeMirror').CodeMirror; "
                    "cm.setValue(%s); cm.focus(); cm.setCursor({line: cm.lastLine(), ch: cm.getLine(cm.lastLine()).length}); })()"
                    % json.dumps(text), False)

    def type_text(self, text):
        for ch in text:
            self.c.call("Input.dispatchKeyEvent", type="keyDown", key=ch, text=ch, unmodifiedText=ch)
            self.c.call("Input.dispatchKeyEvent", type="keyUp", key=ch)
            time.sleep(0.03)

    def key(self, key, code, vk, modifiers=0):
        for t in ("keyDown", "keyUp"):
            self.c.call("Input.dispatchKeyEvent", type=t, key=key, code=code,
                        windowsVirtualKeyCode=vk, nativeVirtualKeyCode=vk, modifiers=modifiers)

    def hint_names(self):
        return self.c.eval("[...document.querySelectorAll('.CodeMirror-hints .pz-hint-name')].map(e => e.textContent)") or []

    def popup_open(self):
        return self.c.eval("!!document.querySelector('.CodeMirror-hints')")

    def diagnostics(self):
        return self.c.eval("(state.current.editor.getDiagnostics ? state.current.editor.getDiagnostics() : [])") or []

    def errors(self, tag):
        errs = self.c.errors()
        self.check(not errs, f"{tag}: JavaScript errors: {errs[:3]}")

    # ---- checks
    def hints(self):
        self.open("#/arena/vector-add", 1280, "dark")
        self.c.eval("(() => { const s = document.querySelector('.lang-select'); s.value = 'triton'; s.dispatchEvent(new Event('change')); })()", False)
        self.check(self.wait("state.current.lang === 'triton' && state.current.editor"), "could not switch to Triton")
        self.set_code("import triton\nimport triton.language as tl\n\n")
        self.type_text("tl.lo")
        self.check(self.wait("!!document.querySelector('.CodeMirror-hints')", 5), "no popup after tl.lo")
        names = self.hint_names()
        self.check("load" in names, "tl.lo popup does not contain load: %r" % (names[:8],))
        self.key("Enter", "Enter", 13)
        time.sleep(0.2)
        val = self.c.eval("state.current.editor.getValue()")
        self.check(val.endswith("tl.load"), "Enter did not accept tl.load: %r" % val[-40:])
        self.shot("editor_hints_triton_1280_dark")

        # Tab accepts too
        self.set_code("import triton\nimport triton.language as tl\n\n")
        self.type_text("tl.lo")
        self.check(self.wait("!!document.querySelector('.CodeMirror-hints')", 5), "no popup for the Tab check")
        self.key("Tab", "Tab", 9)
        time.sleep(0.2)
        val = self.c.eval("state.current.editor.getValue()")
        self.check(val.endswith("tl.load"), "Tab did not accept tl.load: %r" % val[-40:])

        # context names: TPB from the puzzle harness
        self.open("#/puzzles/p08_shared_reverse", 1280, "dark")
        self.set_code("")
        self.type_text("TP")
        self.check(self.wait("!!document.querySelector('.CodeMirror-hints')", 5), "no popup after TP")
        names = self.hint_names()
        self.check("TPB" in names, "puzzle context TPB missing: %r" % (names[:8],))
        self.key("Escape", "Escape", 27)
        time.sleep(0.2)
        self.check(not self.popup_open(), "Escape did not close the popup")

        # CUDA intrinsic
        self.open("#/arena/vector-add", 1280, "dark")
        self.set_code("#include <cuda_runtime.h>\n\n")
        self.type_text("__sync")
        self.check(self.wait("!!document.querySelector('.CodeMirror-hints')", 5), "no popup after __sync")
        names = self.hint_names()
        self.check("__syncthreads" in names, "__sync popup does not contain __syncthreads: %r" % (names[:8],))
        self.key("Enter", "Enter", 13)
        time.sleep(0.2)
        val = self.c.eval("state.current.editor.getValue()")
        self.check(val.endswith("__syncthreads"), "Enter did not accept __syncthreads: %r" % val[-40:])
        self.shot("editor_hints_cuda_1280_dark")

        # closebrackets + comment toggle
        self.set_code("#include <cuda_runtime.h>\n\nint x = ")
        self.type_text("(")
        val = self.c.eval("state.current.editor.getValue()")
        self.check(val.endswith("()"), "closebrackets did not insert ): %r" % val[-20:])
        self.set_code("int y = 1;\n")
        self.c.eval("(() => { const cm = document.querySelector('.CodeMirror').CodeMirror; cm.setCursor({line:0,ch:0}); cm.focus(); })()", False)
        self.key("/", "Slash", 191, modifiers=2)
        time.sleep(0.2)
        line = self.c.eval("document.querySelector('.CodeMirror').CodeMirror.getLine(0)")
        self.check(line.strip().startswith("//"), "Ctrl-/ did not comment the line: %r" % line)
        self.errors("hints")

    def lint(self):
        self.open("#/arena/vector-add", 1280, "dark")
        self.c.eval("(() => { const s = document.querySelector('.lang-select'); s.value = 'triton'; s.dispatchEvent(new Event('change')); })()", False)
        self.wait("state.current.lang === 'triton'", 10)
        self.set_code("import triton\n\ndef solve(:\n    pass\n")
        self.check(self.wait("document.querySelectorAll('.CodeMirror-lint-marker-error').length > 0", 8), "no Triton lint marker")
        self.check(self.wait("[...document.querySelectorAll('.CodeMirror-lint-marker-error')].length > 0 && "
                             "state.current.editor.getDiagnostics().some(d => d.line === 3 && d.severity === 'error')", 5),
                   "Triton lint marker is not on line 3: %r" % (self.diagnostics()[:3],))
        self.shot("editor_lint_triton_1280_dark")

        self.c.eval("(() => { const s = document.querySelector('.lang-select'); s.value = 'cuda'; s.dispatchEvent(new Event('change')); })()", False)
        self.wait("state.current.lang === 'cuda'", 10)
        self.set_code("#include <cuda_runtime.h>\n\n__global__ void k(float* c) {\n    no_such_name(c);\n}\n")
        self.check(self.wait("state.current.editor.getDiagnostics().some(d => d.source === 'nvcc' && d.line === 4)", 10),
                   "no CUDA nvcc diagnostic on line 4: %r" % (self.diagnostics()[:4],))
        self.check(self.wait("document.querySelectorAll('.CodeMirror-lint-marker-error').length > 0", 5), "no CUDA lint marker")
        self.shot("editor_lint_cuda_1280_dark")

        # Ctrl-Enter still submits (a syntax error returns a Compile Error without a GPU run)
        self.c.eval("(() => { const cm = document.querySelector('.CodeMirror').CodeMirror; cm.focus(); })()", False)
        self.key("Enter", "Enter", 13, modifiers=2)
        self.check(self.wait("state.current.result && state.current.result.res && "
                             "state.current.result.res.verdict === 'Compile Error'", 20),
                   "Ctrl-Enter did not submit (or the verdict was not Compile Error)")
        self.errors("lint")

    def screenshots(self):
        for w in (1280, 360):
            for theme in ("dark", "light"):
                self.open("#/arena/vector-add", w, theme)
                self.c.eval("(() => { const s = document.querySelector('.lang-select'); s.value = 'triton'; s.dispatchEvent(new Event('change')); })()", False)
                self.wait("state.current.lang === 'triton'", 10)
                self.set_code("import triton\nimport triton.language as tl\n\n")
                self.type_text("tl.lo")
                self.wait("!!document.querySelector('.CodeMirror-hints')", 5)
                self.shot(f"editor_hints_{w}_{theme}")
                self.key("Escape", "Escape", 27)

                self.open("#/arena/vector-add", w, theme)
                self.set_code("#include <cuda_runtime.h>\n\n__global__ void k(float* c) {\n    no_such_name(c);\n}\n")
                self.wait("state.current.editor.getDiagnostics().some(d => d.source === 'nvcc')", 10)
                self.shot(f"editor_lint_{w}_{theme}")
        self.errors("screenshots")

    def run(self):
        self.start()
        try:
            self.hints()
            self.lint()
            self.screenshots()
        finally:
            self.stop()
        print(f"{self.checks} checks, {len(self.fail)} failed, {self.nshots} screenshots in {self.shots}")
        return 0 if not self.fail else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8150)
    ap.add_argument("--cdp-port", type=int, default=9360)
    ap.add_argument("--shots")
    a = ap.parse_args()
    return Run(a).run()


if __name__ == "__main__":
    sys.exit(main())
