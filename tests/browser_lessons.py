#!/usr/bin/env python3
"""Browser test for the visual kit and the standard-2 lessons (headless Chrome over the DevTools protocol, stdlib only).

For every page (the lessons of puzzles p01, p08, p16, and #/viz-demo) at 1280 and 360 px, in the dark and the light theme:
  - no JavaScript error, no failed visual (.viz-err), no missing measured value (.mv-err), every ```viz block built;
  - no sideways scrolling (page, lesson column, and each visual);
  - every visual is stepped (Step / thread buttons / thread selection) and its text status changes; one real key press per visual;
  - the tile-walk counters equal learning/measure/cache_model.py;
  - glossary terms open with the keyboard and close with Escape;
  - with prefers-reduced-motion: reduce, Play is disabled and nothing moves by itself; with normal motion, Play moves.
Screenshots of each lesson and of each visual (before and after stepping) are written to --shots.

  python3 tests/browser_lessons.py [--port 8139] [--cdp-port 9347] [--shots DIR] [--quick]
Starts its own server (with a scratch PZ_WORKSPACE, never workspace/) and its own headless Chrome unless they already answer.
"""
import argparse
import base64
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "learning" / "measure"))
import cache_model  # noqa: E402

def standard2_lessons():
    """Every lesson whose meta.json says "standard": 2, in order. New lessons are picked up without editing this file."""
    out = []
    for d in sorted((ROOT / "puzzles").iterdir()):
        mf = d / "meta.json"
        if mf.exists() and int(json.loads(mf.read_text()).get("standard", 1)) >= 2 and (d / "lesson.md").exists():
            out.append(d.name)
    return out


LESSONS = standard2_lessons()


def triton_lessons():
    """Every Triton lesson at standard 2 (puzzles_triton/*)."""
    out = []
    for d in sorted((ROOT / "puzzles_triton").glob("*/meta.json")):
        if int(json.loads(d.read_text()).get("standard", 1)) >= 2 and (d.parent / "lesson.md").exists():
            out.append(d.parent.name)
    return out


TRITON_LESSONS = triton_lessons()


def metal_lessons():
    """Every Metal lesson at standard 2 (puzzles_metal/*)."""
    out = []
    for d in sorted((ROOT / "puzzles_metal").glob("*/meta.json")):
        if int(json.loads(d.read_text()).get("standard", 1)) >= 2 and (d.parent / "lesson.md").exists():
            out.append(d.parent.name)
    return out


METAL_LESSONS = metal_lessons()


def grid2d_expected(variant, rows, cols, bx, by):
    """Independent re-computation of the grid-2d memory summary: (written once, never written, written more than once, writes past the end)."""
    import math
    gx, gy = math.ceil(cols / bx), math.ceil(rows / by)
    n = rows * cols
    w = [0] * n
    past = 0
    for cy in range(gy * by):
        for cx in range(gx * bx):
            col, row = (cx // bx) * bx + cx % bx, (cy // by) * by + cy % by
            if variant == "swap-xy":
                row, col = cx, cy          # row from the x direction, col from the y direction (same as gx*bx+tx, gy*by+ty)
            ok = col < cols if variant == "guard-col" else row < rows if variant == "guard-row" else (row < rows and col < cols)
            if not ok:
                continue
            idx = row * rows + col if variant == "flat-rows" else row * cols + col
            if idx < n:
                w[idx] += 1
            else:
                past += 1
    return sum(1 for x in w if x == 1), sum(1 for x in w if x == 0), sum(1 for x in w if x > 1), past


def scan_tree_expected(spec):
    """Independent re-computation of what scan-tree shows: the values of the LAST row of every frame (frame 0 first), and the total additions."""
    import math
    mode = spec["mode"]
    rows, adds = [], 0
    if mode == "reduce":
        if "a" in spec:
            vals = [x * y for x, y in zip(spec["a"], spec["b"])]
        else:
            vals = list(spec["values"])
        T = spec.get("threads")
        S = T or spec.get("slots") or len(vals)
        if T is None:
            padded = vals + [0] * (S - len(vals))
            rows = [spec["b"], padded] if "a" in spec else [padded]
            x = padded
        else:
            rows = [vals]
            priv = [0] * T
            for g in range(math.ceil(len(vals) / T)):
                for t in range(T):
                    if g * T + t < len(vals):
                        priv[t] += vals[g * T + t]
                rows.append(priv[:])
            rows.append(priv[:])
            x = priv[:]
        stride = S // 2
        while stride >= 1:
            x = [x[t] + x[t + stride] if t < stride else x[t] for t in range(S)]
            rows.append(x[:])
            adds += stride
            stride //= 2
    elif mode == "scan":
        x = list(spec["values"])
        rows = [x[:]]
        off = 1
        while off < len(x):
            rows.append([x[t - off] if t >= off else "–" for t in range(len(x))])
            x = [x[t] + x[t - off] if t >= off else x[t] for t in range(len(x))]
            rows.append(x[:])
            adds += len(x) - off
            off *= 2
    else:
        vals, CH = list(spec["values"]), spec["chunk"]
        nb = math.ceil(len(vals) / CH)
        padded = vals + [0] * (nb * CH - len(vals))
        scanned = []
        for b in range(nb):
            s = 0
            for v in padded[b * CH:(b + 1) * CH]:
                s += v
                scanned.append(s)
        totals = [scanned[b * CH + CH - 1] for b in range(nb)]
        sc, s = [], 0
        for t in totals:
            s += t
            sc.append(s)
        out = [scanned[i] + (sc[i // CH - 1] if i // CH > 0 else 0) for i in range(nb * CH)]
        rows = [padded, scanned, totals, sc, out]
    return rows, adds


def warp_expected(vals, valid, shuffle, order, variant):
    """Independent re-computation of warp-lanes: the 32 values after each of the 5 shuffles (frame 0 first); "?" is a value CUDA does not define."""
    offs = [16, 8, 4, 2, 1] if order == "down" else [1, 2, 4, 8, 16]
    gone = [variant == "early" and L >= valid for L in range(32)]
    v = ["?" if gone[L] else (vals[L] if L < valid else 0) for L in range(32)]
    frames = [v[:]]
    for off in offs:
        nxt = []
        for L in range(32):
            if gone[L]:
                nxt.append("?")
                continue
            src = (L + off if L + off < 32 else L) if shuffle == "down" else L ^ off
            nxt.append("?" if (gone[src] or v[src] == "?" or v[L] == "?") else v[L] + v[src])
        frames.append(nxt)
        v = nxt
    return frames


def compact_expected(vals, level, first):
    """Independent re-computation of warp-compact: masks, ranks (64 entries, None = dropped), bases, the packed output, number of atomics."""
    masks, ranks, counts = [], [], []
    for w in range(2):
        a = vals[32 * w:32 * w + 32]
        m = sum(1 << L for L, v in enumerate(a) if v > 0)
        masks.append("0x%08x" % m)
        counts.append(bin(m).count("1"))
        ranks += [bin(m & ((1 << L) - 1)).count("1") if v > 0 else None for L, v in enumerate(a)]
    if level == "warp":
        order = [0, 1] if first == 0 else [1, 0]
        bases, c = [0, 0], 0
        for w in order:
            bases[w] = c
            c += counts[w]
    else:
        bases = [0, counts[0]]
    out = [None] * 64
    for i, r in enumerate(ranks):
        if r is not None:
            out[bases[i // 32] + r] = vals[i]
    total = counts[0] + counts[1]
    return masks, ranks, bases, out[:total], total, (2 if level == "warp" else 1)


def access_expected(kernel, n=4096):
    """Independent re-computation of memory-access: for each instruction (space, addresses of the 32 lanes, sectors or passes)."""
    bx, by = 2, 3
    ld = [(by * 32) * n + bx * 32 + L for L in range(32)]
    W = 33 if kernel == "padded" else 32
    out = [("global", ld)]
    if kernel == "naive":
        out.append(("global", [(bx * 32 + L) * n + by * 32 for L in range(32)]))
    else:
        out.append(("shared", [L for L in range(32)]))                         # tile[0][tx]
        out[-1] = ("shared", [0 * W + L for L in range(32)])
        out.append(("shared", [L * W + 0 for L in range(32)]))                 # tile[tx][0]
        out.append(("global", [(bx * 32) * n + by * 32 + L for L in range(32)]))
    res = []
    for space, addrs in out:
        if space == "global":
            res.append((addrs, len({a * 4 // 32 for a in addrs}), None))
        else:
            banks = [a % 32 for a in addrs]
            res.append((addrs, None, max(banks.count(b) for b in set(banks))))
    return res


def f32(x):
    """Round a Python float to IEEE single precision (overflow to +-inf)."""
    import struct
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


def softmax_float32(row, s):
    import math
    def soft(xs):
        e = []
        for v in xs:
            try:
                e.append(f32(math.exp(v)))
            except OverflowError:
                e.append(float("inf"))
        t = 0.0
        for v in e:
            t = f32(t + v)
        def div(a, b):
            if b == 0:
                return float("nan") if a == 0 or a != a else float("inf")
            if math.isinf(a) and math.isinf(b) or a != a or b != b:
                return float("nan")
            return f32(a / b)
        return e, t, [div(v, t) for v in e]
    x = [f32(v + s) for v in row]
    m = max(x)
    return soft(x), soft([f32(v - m) for v in x])


# ---------------------------------------------------------------- minimal DevTools client
class CDP:
    def __init__(self, port):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
        info = json.loads(urllib.request.urlopen(req).read())
        self.target = info["id"]
        self.port = port
        path = info["webSocketDebuggerUrl"].split(f":{port}")[1]
        self.s = socket.create_connection(("127.0.0.1", port))
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(1)
        self.id, self.events = 0, []

    def _send(self, text):
        d = text.encode()
        hdr = bytearray([0x81])
        n = len(d)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr += struct.pack(">H", n)
        else:
            hdr.append(0x80 | 127)
            hdr += struct.pack(">Q", n)
        mask = os.urandom(4)
        hdr += mask
        self.s.sendall(bytes(hdr) + bytes(b ^ mask[i % 4] for i, b in enumerate(d)))

    def _recvn(self, n):
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c:
                raise EOFError
            b += c
        return b

    def _recv(self):
        msg = b""
        while True:
            b1, b2 = self._recvn(2)
            fin, n = b1 & 0x80, b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recvn(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recvn(8))[0]
            msg += self._recvn(n)
            if fin:
                return msg.decode()

    def call(self, method, **params):
        self.id += 1
        i = self.id
        self._send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            m = json.loads(self._recv())
            if m.get("id") == i:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]
            self.events.append(m)

    def eval(self, expr, await_=True):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=await_, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:600])
        return r["result"].get("value")

    def shot(self, path, clip=None):
        kw = {"format": "png"}
        if clip:
            kw["clip"] = {**clip, "scale": 1}
        open(path, "wb").write(base64.b64decode(self.call("Page.captureScreenshot", **kw)["data"]))

    def key(self, key, code, vk):
        for t in ("keyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=t, key=key, code=code, windowsVirtualKeyCode=vk, nativeVirtualKeyCode=vk)

    def errors(self):
        out = []
        for e in self.events:
            m, p = e.get("method"), e.get("params", {})
            if m == "Runtime.exceptionThrown":
                out.append("exception: " + json.dumps(p["exceptionDetails"])[:400])
            elif m == "Runtime.consoleAPICalled" and p.get("type") in ("error", "assert"):
                out.append("console.error: " + json.dumps([a.get("value", a.get("description")) for a in p["args"]])[:300])
            elif m == "Log.entryAdded" and p["entry"].get("level") == "error":
                out.append("log: " + p["entry"].get("text", "")[:160] + " " + p["entry"].get("url", ""))
        return out

    def close(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/close/{self.target}").read()
        except Exception:
            pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def up(url):
    try:
        urllib.request.urlopen(url, timeout=1).read()
        return True
    except Exception:
        return False



CONTRAST_JS = r"""
((rootSel) => {
  const root = rootSel;
  const parse = c => {
    let m = /^rgba?\(([^)]+)\)$/.exec(c);
    if (m) { const p = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; }
    m = /^color\(srgb ([^)]+)\)$/.exec(c);
    if (m) { const p = m[1].split(/[ \/]+/).filter(Boolean).map(Number); return [p[0] * 255, p[1] * 255, p[2] * 255, p.length > 3 ? p[3] : 1]; }
    return [0, 0, 0, 1];
  };
  const over = (top, bot) => { const a = top[3]; return [top[0] * a + bot[0] * (1 - a), top[1] * a + bot[1] * (1 - a), top[2] * a + bot[2] * (1 - a), 1]; };
  const bgOf = el => {
    const layers = [];
    for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor); if (c[3] > 0) layers.push(c); if (c[3] >= 1) break; }
    let acc = [255, 255, 255, 1];
    if (!layers.length || layers[layers.length - 1][3] < 1) acc = parse(getComputedStyle(document.body).backgroundColor);
    for (let i = layers.length - 1; i >= 0; i--) acc = over(layers[i], acc);
    return acc;
  };
  const lum = c => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
  const bad = [];
  let n = 0;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const seen = new Set();
  while (walker.nextNode()) {
    const t = walker.currentNode;
    if (!t.textContent.trim()) continue;
    const el = t.parentElement;
    if (seen.has(el)) continue;
    seen.add(el);
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || !el.getClientRects().length) continue;
    if (el.closest('button:disabled, select:disabled, [hidden], .rc-sr')) continue;
    let op = 1;
    for (let e = el; e && e !== root.parentElement; e = e.parentElement) op *= parseFloat(getComputedStyle(e).opacity);
    const bg = bgOf(el);
    let fg = parse(cs.color);
    fg = [fg[0], fg[1], fg[2], fg[3] * op];
    const f = over(fg, bg);
    const l1 = lum(f), l2 = lum(bg), hi = Math.max(l1, l2), lo = Math.min(l1, l2);
    const ratio = (hi + 0.05) / (lo + 0.05);
    n++;
    if (ratio < 4.5) bad.push(el.className + ' "' + t.textContent.trim().slice(0, 24) + '" ' + ratio.toFixed(2));
  }
  const clipped = [...root.querySelectorAll('*')].filter(e => { const o = getComputedStyle(e).overflowX; return o !== 'visible' && e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1 && !/^(INPUT|SELECT|TEXTAREA)$/.test(e.tagName) && !e.classList.contains('rc-sr'); }).map(e => e.className + ' ' + e.scrollWidth + '>' + e.clientWidth);
  return { n, bad, clipped };
})(%s)
"""

# ---------------------------------------------------------------- the test
class Run:
    def __init__(self, a):
        self.a, self.fail, self.checks, self.procs, self.tmp = a, [], 0, [], Path(tempfile.mkdtemp(prefix="pz_browser_"))
        self.shots = Path(a.shots) if a.shots else self.tmp / "shots"
        self.shots.mkdir(parents=True, exist_ok=True)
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
            env = {**os.environ, "PZ_WORKSPACE": str(self.tmp / "ws"), "PZ_TRITON_CACHE": str(self.tmp / "triton-cache")}   # the tests' own Triton cache
            self.procs.append(subprocess.Popen([sys.executable, str(ROOT / "pz.py"), "serve", "--port", str(a.port)], env=env, cwd=str(self.tmp),
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            for _ in range(100):
                if up(self.base + "api/tracks"):
                    break
                time.sleep(0.1)
        if not up(f"http://127.0.0.1:{a.cdp_port}/json/version"):
            chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")
            self.procs.append(subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={a.cdp_port}",
                                                f"--user-data-dir={self.tmp / 'profile'}", "--window-size=1280,1000", "about:blank"],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            for _ in range(100):
                if up(f"http://127.0.0.1:{a.cdp_port}/json/version"):
                    break
                time.sleep(0.1)
        self.c = CDP(a.cdp_port)
        for m in ("Page.enable", "Runtime.enable", "Log.enable"):
            self.c.call(m)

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

    # ---- helpers
    def viewport(self, w, h):
        self.c.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=w < 600)

    def open(self, route, w, theme, reduced=False):
        c = self.c
        self.viewport(w, 1000)
        c.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "reduce" if reduced else "no-preference"}])
        c.call("Page.navigate", url=self.base + "?t=%d#/" % (time.time() * 1000))     # same-origin page to set localStorage
        time.sleep(0.6)
        c.eval(f"localStorage.setItem('pz.theme', '{theme}')", False)
        c.events.clear()
        c.call("Page.navigate", url=self.base + "?t=%d%s" % (time.time() * 1000, route))
        for _ in range(60):
            time.sleep(0.25)
            ready = c.eval("!!document.querySelector('.lesson, .viz-demo') && !document.querySelector('.viz[data-spec]') && !!document.querySelector('.viz')")
            if ready:
                break
        time.sleep(0.4)
        # a tall viewport so the whole lesson is visible for screenshots
        for _ in range(3):
            hgt = c.eval("Math.max(document.documentElement.scrollHeight, (document.querySelector('.lesson-scroll')||{scrollHeight:0}).scrollHeight + 120)")
            self.viewport(w, int(min(max(hgt, 800), 9000)))
            time.sleep(0.3)

    def contrast(self, name, sel):
        """Text against its background in the state the page is in now: at least 4.5:1. Also: nothing inside the visual is clipped sideways."""
        r = self.c.eval(CONTRAST_JS % sel)
        self.contrast_checked = getattr(self, "contrast_checked", 0) + r["n"]
        self.check(not r["bad"], f"{name}: text below 4.5:1 contrast: {r['bad'][:4]}")
        self.check(not r["clipped"], f"{name}: content clipped or scrolling sideways inside the visual: {r['clipped'][:3]}")

    def shot(self, name, clip=None):
        if getattr(self, "cur_sel", None) and "_viz" in name:
            self.contrast(name, self.cur_sel)
        self.nshots += 1
        self.c.shot(str(self.shots / (name + ".png")), clip)

    def rect(self, sel_js):
        return self.c.eval("(() => { const e = " + sel_js + "; e.scrollIntoView({block:'nearest'}); const r = e.getBoundingClientRect(); return {x: Math.max(0, r.left), y: Math.max(0, r.top), width: r.width, height: r.height}; })()")

    # ---- checks of one opened page
    def page_checks(self, tag, expect_viz, expect_err=0):
        c = self.c
        errs = c.errors()
        self.check(not errs, f"{tag}: JavaScript errors: {errs[:3]}")
        n = c.eval("document.querySelectorAll('.viz-box').length")
        self.check(n == expect_viz, f"{tag}: {n} visuals built, expected {expect_viz}")
        bad = c.eval("document.querySelectorAll('.viz-err').length")
        self.check(bad == expect_err, f"{tag}: {bad} failed visuals, expected {expect_err}")
        self.check(c.eval("document.querySelectorAll('.mv-err').length") == 0, f"{tag}: a measured value is missing")
        sw = c.eval("[document.documentElement.scrollWidth, window.innerWidth, (document.querySelector('.lesson-scroll')||{scrollWidth:0,clientWidth:0}).scrollWidth, (document.querySelector('.lesson-scroll')||{scrollWidth:0,clientWidth:0}).clientWidth]")
        self.check(sw[0] <= sw[1] + 1, f"{tag}: page scrolls sideways ({sw[0]} > {sw[1]})")
        self.check(sw[2] <= sw[3] + 1, f"{tag}: lesson column scrolls sideways ({sw[2]} > {sw[3]})")
        wide = c.eval("[...document.querySelectorAll('.viz-box')].filter(b => b.scrollWidth > b.clientWidth + 1 || b.getBoundingClientRect().right > window.innerWidth + 1).map(b => b.className)")
        self.check(not wide, f"{tag}: visuals wider than the screen: {wide}")
        small = c.eval("[...document.querySelectorAll('.viz-box button, .viz-box select')].filter(b => { const r = b.getBoundingClientRect(); return r.width && (r.height < 22); }).length")
        self.check(small == 0, f"{tag}: {small} controls are shorter than 22 px")
        # code panels must not need sideways scrolling (the lesson column is only about 420 px wide on a 1280 px screen)
        code = c.eval("[...document.querySelectorAll('.sk-code')].map(e => [e.scrollWidth, e.clientWidth])")
        self.check(all(a <= b + 1 for a, b in code), f"{tag}: a step-kernel code panel scrolls sideways {code}")
        colw = c.eval("(document.querySelector('.lesson-scroll')||document.body).clientWidth")
        self.col_width = colw
        if getattr(self, "lang", None) == "metal":
            can = c.eval("fetch('/api/system').then(r => r.json()).then(j => j.languages.metal.can_run)")
            guard = c.eval("(document.querySelector('.run-guard')||{}).innerText||''")
            for _ in range(30):
                if (can is False and "Metal runs only on macOS" in guard) or (can is True and guard == ""):
                    break
                time.sleep(0.2)
                can = c.eval("fetch('/api/system').then(r => r.json()).then(j => j.languages.metal.can_run)")
                guard = c.eval("(document.querySelector('.run-guard')||{}).innerText||''")
            if can is False:
                self.check("Metal runs only on macOS" in guard, f"{tag}: the Metal page does not show the detector reason in the run guard")
                self.check(c.eval("(document.querySelector('.toolbar .run')||{}).disabled") is True,
                           f"{tag}: the Metal Run button is not disabled")
            else:
                self.check(guard == "", f"{tag}: Metal runs here but the page shows a run guard")

    def step_visuals(self, tag, w, theme):
        """Step every visual; check its text changes; one real key press; screenshot before and after."""
        c = self.c
        n = c.eval("document.querySelectorAll('.viz-box').length")
        for k in range(n):
            sel = f"document.querySelectorAll('.viz-box')[{k}]"
            self.cur_sel = sel
            typ = c.eval(f"{sel}.className.replace('viz-box viz-','')")
            base = f"{tag}_{w}_{theme}_viz{k:02d}_{typ}"
            self.rect(sel)
            clip = self.rect(sel)
            self.shot(base + "_a_start", clip)
            before = c.eval(f"{sel}.innerText")
            if typ == "chart-measured":
                self.check(re.search(r"Measured on .*\d{4}-\d\d-\d\d", before) is not None, f"{tag} viz{k}: chart caption lacks machine and date")
                continue
            if typ == "thread-grid":
                c.eval(f"{sel}.querySelectorAll('.tg-thread')[1].click()", False)
                t1 = c.eval(f"{sel}.querySelector('.viz-info').innerText")
                c.eval(f"{sel}.querySelectorAll('.tg-thread')[1].focus()", False)
                c.key("ArrowRight", "ArrowRight", 39)
                time.sleep(0.15)
                t2 = c.eval(f"{sel}.querySelector('.viz-info').innerText")
                self.check(t1 != t2, f"{tag} viz{k}: thread-grid ArrowRight did not move the selection")
                self.check(c.eval(f"{sel}.querySelector('.tg-thread[aria-pressed=true]').dataset.i") == "2", f"{tag} viz{k}: selected thread is not 2 after ArrowRight")
                if c.eval(f"!!{sel}.querySelector('input[type=range]')"):
                    c.eval(f"(() => {{ const r = {sel}.querySelector('input[type=range]'); r.value = Math.max(+r.min, +r.value - 3); r.dispatchEvent(new Event('input')); }})()", False)
                    time.sleep(0.1)
                    self.check(c.eval(f"{sel}.querySelector('.viz-legend').innerText") != "", f"{tag} viz{k}: slider left no text")
                    self.check_title(tag, k, sel, "thread-grid")
                    for si in range(c.eval(f"{sel}.querySelectorAll('input[type=range]').length")):    # every slider, both directions
                        for delta in (5, -9):
                            c.eval(f"(() => {{ const r = {sel}.querySelectorAll('input[type=range]')[{si}]; r.value = Math.min(+r.max, Math.max(+r.min, +r.value + ({delta}))); r.dispatchEvent(new Event('input')); }})()", False)
                            time.sleep(0.05)
                            self.check_title(tag, k, sel, "thread-grid")
                if c.eval(f"!!{sel}.querySelector('.tg-tog input')"):
                    self.thread_grid_guard(tag, k, sel, base)
                self.shot(base + "_b_selected", self.rect(sel))
                continue
            if typ == "grid-2d":
                self.grid_2d(tag, k, sel, base)
                continue
            if typ == "scan-tree":
                self.scan_tree(tag, k, sel, base)
            if typ == "warp-lanes":
                self.warp_lanes(tag, k, sel, base)
            if typ == "warp-compact":
                self.warp_compact(tag, k, sel, base)
            if typ == "memory-access":
                self.memory_access(tag, k, sel, base)
            if typ == "softmax-numerics":
                self.softmax_numerics(tag, k, sel, base)
            if typ == "fragment-layout":
                self.fragment_layout(tag, k, sel, base)
            if typ == "race":
                self.check(c.eval(f"!{sel}.querySelector('.viz-controls button:nth-child(3)').disabled") or self.reduced, f"{tag} viz{k}: Play disabled without reduced motion")
                s0 = c.eval(f"{sel}.querySelector('.viz-status').innerText")
                c.eval(f"{sel}.querySelectorAll('.rc-run')[0].click()", False)
                c.eval(f"{sel}.querySelectorAll('.rc-run')[1].click()", False)
                time.sleep(0.1)
                s1 = c.eval(f"{sel}.querySelector('.viz-status').innerText")
                self.check(s0 != s1, f"{tag} viz{k}: race status did not change after running threads")
                c.eval(f"{sel}.querySelector('.viz-controls button:nth-child(4)').focus()", False)
                c.key("ArrowRight", "ArrowRight", 39)
                time.sleep(0.15)
                c.eval(f"{sel}.querySelector('.viz-controls button:nth-child(1)').click()", False)
                # scripted orders: with and without the barrier
                if c.eval(f"!!{sel}.querySelector('.rc-orders button')"):
                    nb = c.eval(f"{sel}.querySelectorAll('.rc-orders button').length")
                    for b in range(nb):
                        c.eval(f"{sel}.querySelectorAll('.rc-orders button')[{b}].click()", False)
                        time.sleep(0.1)
                        res = c.eval(f"{sel}.querySelector('.rc-result').className + '|' + {sel}.querySelector('.rc-result').innerText")
                        self.shot(f"{base}_c_order{b}", self.rect(sel))
                        self.check(res.startswith("rc-result rc-good") or res.startswith("rc-result rc-bad"), f"{tag} viz{k}: order {b} gave no verdict: {res[:80]}")
                    if c.eval(f"!!{sel}.querySelector('.rc-tog input')"):
                        c.eval(f"{sel}.querySelector('.rc-tog input').click()", False)   # barrier off
                        c.eval(f"{sel}.querySelectorAll('.rc-orders button')[0].click()", False)
                        time.sleep(0.1)
                        off = c.eval(f"{sel}.querySelector('.rc-result').className")
                        self.shot(f"{base}_d_barrier_off", self.rect(sel))
                        self.check("rc-bad" in off, f"{tag} viz{k}: with the barrier off, the first order should be wrong ({off})")
                        c.eval(f"{sel}.querySelector('.rc-tog input').click()", False)
                        c.eval(f"{sel}.querySelectorAll('.rc-orders button')[0].click()", False)
                        time.sleep(0.1)
                        on = c.eval(f"{sel}.querySelector('.rc-result').className")
                        self.check("rc-good" in on, f"{tag} viz{k}: with the barrier on, the first order should be right ({on})")
                continue
            # animated components: Step button, status text, real key press, Back, Reset
            btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"          # 1 reset, 2 back, 3 play, 4 step
            self.check(c.eval(f"{sel}.dataset.step") == "0", f"{tag} viz{k}: does not start at step 0")
            st0 = c.eval(f"{sel}.querySelector('.viz-status').innerText")
            c.eval(f"{btn(4)}.click()", False)
            time.sleep(0.15)
            st1 = c.eval(f"{sel}.querySelector('.viz-status').innerText")
            self.check(st0 != st1, f"{tag} viz{k}: status text did not change on Step")
            c.eval(f"{btn(4)}.focus()", False)
            c.key("ArrowRight", "ArrowRight", 39)
            time.sleep(0.15)
            self.check(int(c.eval(f"{sel}.dataset.step")) >= 2, f"{tag} viz{k}: ArrowRight key did not step")
            c.key("ArrowLeft", "ArrowLeft", 37)
            time.sleep(0.15)
            total = 0
            for _ in range(200):
                if c.eval(f"{btn(4)}.disabled"):
                    break
                c.eval(f"{btn(4)}.click()", False)
                total += 1
            self.shot(base + "_b_end", self.rect(sel))
            self.check(int(c.eval(f"{sel}.dataset.step")) >= 2, f"{tag} viz{k}: fewer than 2 steps")
            c.eval(f"{btn(2)}.click()", False)
            self.check(int(c.eval(f"{sel}.dataset.step")) >= 0, f"{tag} viz{k}: Back failed")
            c.eval(f"{btn(1)}.click()", False)
            self.check(c.eval(f"{sel}.dataset.step") == "0", f"{tag} viz{k}: Reset did not return to step 0")
            if typ == "tile-walk":
                self.tile_walk(tag, k, sel)
            if typ == "memory-path":
                c.eval(f"{sel}.querySelectorAll('.mp-pick input')[1].click()", False)
                time.sleep(0.1)
                c.eval(f"{btn(4)}.click()", False)
                st = c.eval(f"{sel}.querySelector('.viz-status').innerText")
                self.check(st.startswith("Step 1 of"), f"{tag} viz{k}: second scenario status is wrong: {st[:60]}")
            # play: moves by itself with normal motion, stays put with reduced motion
            play_off = c.eval(f"{btn(3)}.disabled")
            self.check(play_off == self.reduced, f"{tag} viz{k}: Play disabled={play_off} with reduced={self.reduced}")
            c.eval(f"(() => {{ const s = {sel}.querySelector('.viz-speed'); if (s) {{ s.selectedIndex = s.options.length - 1; s.dispatchEvent(new Event('change')); }} }})()", False)
            c.eval(f"{btn(1)}.click()", False)
            c.eval(f"{btn(3)}.click()", False)
            time.sleep(1.4)
            moved = int(c.eval(f"{sel}.dataset.step")) > 0
            self.check(moved != self.reduced, f"{tag} viz{k}: after Play the step is {'moved' if moved else 'unmoved'} (reduced motion={self.reduced})")
            if not self.reduced and "Pause" in c.eval(f"{btn(3)}.innerText"):
                c.eval(f"{btn(3)}.click()", False)        # pause
                t = c.eval(f"{sel}.dataset.step")
                time.sleep(1.0)
                self.check(c.eval(f"{sel}.dataset.step") == t, f"{tag} viz{k}: Pause did not stop the animation")
            c.eval(f"{btn(1)}.click()", False)

    def scan_tree(self, tag, k, sel, base):
        """scan-tree: after every step the last row equals an independent calculation; it says it is simulated."""
        c = self.c
        spec = json.loads(c.eval(f"{sel}.dataset.vizSpec"))
        rows, adds = scan_tree_expected(spec)
        btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"
        c.eval(f"{btn(1)}.click()", False)
        self.check("simulated" in c.eval(f"{sel}.innerText").lower(), f"{tag} viz{k}: scan-tree does not say it is simulated")
        self.check(int(c.eval(f"{sel}.dataset.rowCount")) >= 1, f"{tag} viz{k}: scan-tree shows no rows")
        n_steps = 0
        for i, want in enumerate(rows):
            got = json.loads(c.eval(f"{sel}.dataset.lastRow"))
            self.check(got == want, f"{tag} viz{k}: scan-tree {spec['mode']} frame {i} shows {got}, independent calculation says {want}")
            if i < len(rows) - 1:
                c.eval(f"{btn(4)}.click()", False)
                n_steps += 1
        self.check(c.eval(f"{btn(4)}.disabled"), f"{tag} viz{k}: scan-tree has more steps than the calculation ({len(rows) - 1})")
        self.check(c.eval(f"{sel}.dataset.step") == str(len(rows) - 1), f"{tag} viz{k}: scan-tree ended at step {c.eval(f'{sel}.dataset.step')}, expected {len(rows) - 1}")
        shown_adds = c.eval(f"{sel}.dataset.adds")
        if adds:
            self.check(shown_adds == str(adds), f"{tag} viz{k}: scan-tree counts {shown_adds} additions, independent calculation says {adds}")
        txt = c.eval(f"{sel}.querySelector('.viz-status').innerText")
        if spec["mode"] == "blocks":
            self.check("equals a plain running sum" in txt, f"{tag} viz{k}: blocks mode does not report the check against a running sum: {txt[-120:]}")
        self.shot(base + "_c_end", self.rect(sel))
        c.eval(f"{btn(1)}.click()", False)

    def warp_lanes(self, tag, k, sel, base):
        """warp-lanes: every setting is compared with an independent calculation; the default input is compared with the values read back from the GPU."""
        c = self.c
        spec = json.loads(c.eval(f"{sel}.dataset.vizSpec"))
        vals = spec["values"]
        self.check("simulated" in c.eval(f"{sel}.innerText").lower(), f"{tag} viz{k}: warp-lanes does not say it is simulated")
        btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"
        setv = lambda label, v: c.eval(f"(() => {{ const s = {sel}.querySelector('select[aria-label=\"{label}\"]'); s.value = '{v}'; s.dispatchEvent(new Event('change')); }})()", False)
        slide = lambda v: c.eval(f"(() => {{ const r = {sel}.querySelector('input[type=range]'); r.value = {v}; r.dispatchEvent(new Event('input')); }})()", False)
        # the GPU run stored in data.json (the default input)
        gpu = c.eval("fetch('/api/puzzle/p17_warp_sum').then(r => r.json()).then(j => j.lesson_data.lanes)")
        self.check(gpu["input"] == vals, f"{tag} viz{k}: the lesson's values differ from the input of the GPU run in data.json")
        combos = [(32, "down", "down", "zero"), (32, "down", "up", "zero"), (32, "xor", "down", "zero"), (20, "down", "down", "zero"), (4, "down", "down", "zero"), (1, "xor", "up", "zero"),
                  (20, "down", "down", "early"), (32, "xor", "up", "early"), (7, "xor", "down", "early")]
        for valid, shuffle, order, variant in combos:
            slide(valid); setv("Shuffle", shuffle); setv("Offsets", order); setv("Lanes without data", variant)
            c.eval(f"{btn(1)}.click()", False)
            want = warp_expected(vals, valid, shuffle, order, variant)
            for i in range(6):
                got = json.loads(c.eval(f"{sel}.dataset.lanes"))
                self.check(got == want[i], f"{tag} viz{k}: warp-lanes valid={valid} {shuffle} {order} {variant} shuffle {i} shows {got}, independent calculation says {want[i]}")
                if i < 5:
                    c.eval(f"{btn(4)}.click()", False)
            l0 = c.eval(f"{sel}.dataset.lane0")
            exp = sum(vals[:valid])
            if variant == "zero":
                self.check(l0 == str(exp), f"{tag} viz{k}: lane 0 holds {l0} but the sum of the {valid} elements is {exp}")
                self.check("Correct" in c.eval(f"{sel}.querySelector('.viz-info').innerText"), f"{tag} viz{k}: warp-lanes does not say the result is correct")
            title = c.eval(f"{sel}.querySelector('.viz-title').innerText")
            self.check(str(valid) in title and "{" not in title, f"{tag} viz{k}: title '{title}' does not show valid={valid}")
            if variant == "early" and valid < 32:
                self.check(not c.eval(f"{sel}.querySelector('.wl-warn').hidden"), f"{tag} viz{k}: early return shows no warning")
                self.check("Undefined" in c.eval(f"{sel}.querySelector('.wl-warn').innerText"), f"{tag} viz{k}: early-return warning does not say undefined")
            if (valid, shuffle, order, variant) in ((20, "down", "down", "early"), (4, "down", "down", "zero")):
                self.shot(f"{base}_d_{valid}_{shuffle}_{order}_{variant}", self.rect(sel))
        # the real GPU values, default input, all three kinds
        for name, (valid, shuffle, order) in {"down_16_to_1": (32, "down", "down"), "down_1_to_16": (32, "down", "up"), "xor_16_to_1": (32, "xor", "down")}.items():
            slide(valid); setv("Shuffle", shuffle); setv("Offsets", order); setv("Lanes without data", "zero")
            c.eval(f"{btn(1)}.click()", False)
            for i in range(1, 6):
                c.eval(f"{btn(4)}.click()", False)
                got = json.loads(c.eval(f"{sel}.dataset.lanes"))
                self.check(got == gpu[name][i - 1], f"{tag} viz{k}: after shuffle {i} ({name}) the page shows {got} but the GPU gave {gpu[name][i - 1]}")
        # back to the default
        slide(32); setv("Shuffle", "down"); setv("Offsets", "down"); setv("Lanes without data", "zero")
        c.eval(f"{btn(1)}.click()", False)
        # keyboard: arrow keys move the selected lane when a lane is focused
        c.eval(f"{sel}.querySelectorAll('.wl-lane')[3].click()", False)
        c.eval(f"{sel}.querySelectorAll('.wl-lane')[3].focus()", False)
        c.key("ArrowRight", "ArrowRight", 39)
        time.sleep(0.15)
        self.check(c.eval(f"{sel}.querySelector('.wl-lane[aria-pressed=true]').dataset.lane") == "4", f"{tag} viz{k}: ArrowRight did not move the selected lane to 4")
        self.shot(base + "_e_selected", self.rect(sel))
        c.eval(f"{sel}.querySelectorAll('.wl-lane')[0].click()", False)

    def warp_compact(self, tag, k, sel, base):
        """warp-compact: every combination of choices is compared with an independent calculation; the packed output holds exactly the positive numbers."""
        c = self.c
        spec = json.loads(c.eval(f"{sel}.dataset.vizSpec"))
        vals = spec["values"]
        self.check("simulated" in c.eval(f"{sel}.innerText").lower(), f"{tag} viz{k}: warp-compact does not say it is simulated")
        btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"
        setv = lambda label, v: c.eval(f"(() => {{ const s = {sel}.querySelector('select[aria-label=\"{label}\"]'); s.value = '{v}'; s.dispatchEvent(new Event('change')); }})()", False)
        for level in ("warp", "block"):
            for first in (0, 1):
                setv("Reserve slots with", level); setv("Warp that reaches the counter first", first)
                c.eval(f"{btn(1)}.click()", False)
                for _ in range(4):
                    c.eval(f"{btn(4)}.click()", False)
                masks, ranks, bases, out, total, atomics = compact_expected(vals, level, first)
                got = {k2: json.loads(c.eval(f"{sel}.dataset.{k2}")) for k2 in ("masks", "ranks", "bases", "out")}
                self.check(got["masks"] == masks, f"{tag} viz{k}: warp-compact {level}/{first} masks {got['masks']} but independent calculation says {masks}")
                self.check(got["ranks"] == ranks, f"{tag} viz{k}: warp-compact {level}/{first} ranks differ from the independent calculation")
                self.check(got["bases"] == bases, f"{tag} viz{k}: warp-compact {level}/{first} bases {got['bases']} but independent calculation says {bases}")
                self.check(got["out"] == out, f"{tag} viz{k}: warp-compact {level}/{first} output {got['out']} but independent calculation says {out}")
                self.check(sorted(got["out"]) == sorted(v for v in vals if v > 0), f"{tag} viz{k}: warp-compact {level}/{first} output does not hold exactly the positive numbers")
                self.check(c.eval(f"{sel}.dataset.atomics") == str(atomics) and c.eval(f"{sel}.dataset.counter") == str(total), f"{tag} viz{k}: warp-compact {level}/{first} atomics or count wrong")
                if level == "block":
                    self.check(got["out"] == [v for v in vals[:32] if v > 0] + [v for v in vals[32:] if v > 0], f"{tag} viz{k}: block level should keep the input order")
                if (level, first) in (("warp", 1), ("block", 0)):
                    self.shot(f"{base}_d_{level}_{first}", self.rect(sel))
        setv("Reserve slots with", "warp"); setv("Warp that reaches the counter first", 0)
        c.eval(f"{btn(1)}.click()", False)

    def memory_access(self, tag, k, sel, base):
        """memory-access: sectors and bank passes of every instruction of every kernel against an independent calculation, and against the Nsight counters in data.json."""
        c = self.c
        spec = json.loads(c.eval(f"{sel}.dataset.vizSpec"))
        n = spec.get("n", 4096)
        btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"
        setk = lambda v: c.eval(f"(() => {{ const s = {sel}.querySelector('select[aria-label=\"Kernel\"]'); s.value = '{v}'; s.dispatchEvent(new Event('change')); }})()", False)
        prof = c.eval("fetch('/api/puzzle/p20_transpose').then(r => r.json()).then(j => j.lesson_data.profile.rows)")
        prof = {r["key"]: r for r in prof}
        for kernel in ("naive", "tiled", "padded"):
            setk(kernel)
            c.eval(f"{btn(1)}.click()", False)
            want = access_expected(kernel, n)
            for i, (addrs, sectors, passes) in enumerate(want):
                c.eval(f"{btn(4)}.click()", False)
                got_addrs = json.loads(c.eval(f"{sel}.dataset.addrs"))
                self.check(got_addrs == addrs, f"{tag} viz{k}: memory-access {kernel} instruction {i} addresses differ from the independent calculation")
                gs, gp = c.eval(f"{sel}.dataset.sectors"), c.eval(f"{sel}.dataset.passes")
                if sectors is not None:
                    self.check(gs == str(sectors), f"{tag} viz{k}: memory-access {kernel} instruction {i} shows {gs} sectors, independent calculation says {sectors}")
                else:
                    self.check(gp == str(passes), f"{tag} viz{k}: memory-access {kernel} instruction {i} shows {gp} passes, independent calculation says {passes}")
            self.check(c.eval(f"{btn(4)}.disabled"), f"{tag} viz{k}: memory-access {kernel} has more steps than instructions ({len(want)})")
            key = {"naive": "naive", "tiled": "unpadded", "padded": "padded"}[kernel]
            store = want[-1][1]
            self.check(store == round(prof[key]["store_sectors_per_request"]), f"{tag} viz{k}: {kernel}: page counts {store} sectors per global store but Nsight measured {prof[key]['store_sectors_per_request']}")
            self.check(prof[key]["load_sectors_per_request"] == want[0][1], f"{tag} viz{k}: {kernel}: page counts {want[0][1]} sectors per global load but Nsight measured {prof[key]['load_sectors_per_request']}")
            if kernel != "naive":
                self.check(want[2][2] == round(prof[key]["wavefronts_per_shared_load"]), f"{tag} viz{k}: {kernel}: page counts {want[2][2]} passes per shared load but Nsight measured {prof[key]['wavefronts_per_shared_load']}")
            self.shot(f"{base}_d_{kernel}", self.rect(sel))
        setk("naive")
        c.eval(f"{btn(1)}.click()", False)

    def softmax_numerics(self, tag, k, sel, base):
        """softmax-numerics: for every shift that was run on the GPU the page equals an independent float32 calculation, and agrees with the values read back from the GPU."""
        import math
        c = self.c
        self.check("simulated" in c.eval(f"{sel}.innerText").lower(), f"{tag} viz{k}: softmax-numerics does not say it is simulated")
        spec = json.loads(c.eval(f"{sel}.dataset.vizSpec"))
        row = spec.get("row", [1, 2, 3])
        rows = c.eval("fetch('/api/puzzle/p22_softmax').then(r => r.json()).then(j => j.lesson_data.numerics.rows)")
        slide = lambda v: c.eval(f"(() => {{ const r = {sel}.querySelector('input[type=range]'); r.value = {v}; r.dispatchEvent(new Event('input')); }})()", False)
        num = lambda v: float(v) if not isinstance(v, str) else {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[v]
        def same(a, b, rel):
            if math.isnan(a) or math.isnan(b):
                return math.isnan(a) and math.isnan(b)
            if math.isinf(a) or math.isinf(b) or a == 0 or b == 0:
                return a == b
            return abs(a - b) <= rel * max(abs(a), abs(b))
        for r in rows:
            slide(r["shift"])
            got = {k2: [num(v) for v in json.loads(c.eval(f"{sel}.dataset.{k2}"))] for k2 in ("plain", "stable", "exp")}
            (e, t, p), (_, _, st) = softmax_float32(row, r["shift"])
            self.check(all(same(a, b, 1e-6) for a, b in zip(got["plain"], p)) and all(same(a, b, 1e-6) for a, b in zip(got["stable"], st)) and all(same(a, b, 1e-6) for a, b in zip(got["exp"], e)),
                       f"{tag} viz{k}: softmax-numerics s={r['shift']} page {got} but independent float32 calculation says exp={e} plain={p} stable={st}")
            gp, gs, ge = [num(v) for v in r["plain"]], [num(v) for v in r["stable"]], [num(v) for v in r["exp"]]
            self.check(all(same(a, b, 1e-5) for a, b in zip(got["plain"], gp)), f"{tag} viz{k}: softmax-numerics s={r['shift']} plain output {got['plain']} but the GPU gave {gp}")
            self.check(all(same(a, b, 1e-5) for a, b in zip(got["stable"], gs)), f"{tag} viz{k}: softmax-numerics s={r['shift']} stable output {got['stable']} but the GPU gave {gs}")
            self.check(all(same(a, b, 1e-5) for a, b in zip(got["exp"], ge)), f"{tag} viz{k}: softmax-numerics s={r['shift']} exp values {got['exp']} but the GPU gave {ge}")
            gtxt = c.eval(f"{sel}.querySelector('.sn-gpu').innerText")
            self.check("GPU" in gtxt and "No GPU run" not in gtxt, f"{tag} viz{k}: softmax-numerics s={r['shift']} shows no GPU line: {gtxt[:60]}")
            if r["shift"] in (89, -100, -200):
                self.shot(f"{base}_d_shift{r['shift']}", self.rect(sel))
        slide(7)
        self.check("No GPU run for s = 7" in c.eval(f"{sel}.querySelector('.sn-gpu').innerText"), f"{tag} viz{k}: softmax-numerics does not say that s = 7 was not run on the GPU")
        self.check("s = 7" in c.eval(f"{sel}.querySelector('.viz-status').innerText"), f"{tag} viz{k}: softmax-numerics status text does not follow the slider")
        slide(0)

    def fragment_layout(self, tag, k, sel, base):
        """fragment-layout: the owner of every element on the page equals the owner computed from the values read back from the GPU in data.json."""
        c = self.c
        lay = c.eval("fetch('/api/puzzle/p23_wmma_gemm').then(r => r.json()).then(j => j.lesson_data.layout)")
        setm = lambda v: c.eval(f"(() => {{ const s = {sel}.querySelector('select[aria-label=\"Fragment\"]'); s.value = '{v}'; s.dispatchEvent(new Event('change')); }})()", False)
        btn = lambda i: f"{sel}.querySelector('.viz-controls button:nth-child({i})')"
        for which in ("a", "b", "acc"):
            setm(which)
            c.eval(f"{btn(1)}.click()", False)
            owners = [None] * 256
            for L, nums in enumerate(lay[which]):
                for v in nums[:8]:
                    owners[v] = L
            self.check(json.loads(c.eval(f"{sel}.dataset.owners")) == owners, f"{tag} viz{k}: fragment-layout {which} owners differ from the values read back from the GPU")
            for L in (0, 5, 31):
                c.eval(f"{sel}.querySelectorAll('.fl-lane')[{L}].click()", False)
                self.check(c.eval(f"{sel}.dataset.lane") == str(L) and json.loads(c.eval(f"{sel}.dataset.held")) == lay[which][L][:8], f"{tag} viz{k}: fragment-layout {which} lane {L} shows the wrong elements")
                cells = c.eval(f"[...{sel}.querySelectorAll('.fl-cell.vz-hit')].map(e => +e.dataset.r * 16 + +e.dataset.c).sort((a, b) => a - b)")
                self.check(cells == sorted(lay[which][L][:8]), f"{tag} viz{k}: fragment-layout {which} lane {L} highlights {cells}")
            # the sentence in the lesson: lanes 4g..4g+3 share rows g and g+8 (a, acc) or columns g and g+8 (b)
            for L in range(32):
                g = L // 4
                axis = (lambda v: v % 16) if which == "b" else (lambda v: v // 16)
                self.check({axis(v) for v in lay[which][L][:8]} == {g, g + 8}, f"{tag} viz{k}: the lesson says lane {L} shares {'columns' if which == 'b' else 'rows'} {g} and {g + 8} in {which}, the data disagrees")
            self.check(all(lay[which][L][8:] == lay[which][L][:8] for L in range(32)) if which != "acc" else True, f"{tag} viz{k}: x[8..15] do not repeat x[0..7] for {which}")
            self.shot(f"{base}_d_{which}", self.rect(sel))
        setm("acc")
        c.eval(f"{btn(1)}.click()", False)

    def check_title(self, tag, k, sel, typ):
        """The title must stay true for any slider setting: it is filled in live from the current sizes (and states no fixed number)."""
        c = self.c
        tpl = c.eval(f"{sel}.dataset.titleTemplate")
        shown = c.eval(f"{sel}.querySelector('.viz-title').innerText")
        leg = c.eval(f"{sel}.querySelector('.viz-legend').innerText")
        fixed = re.sub(r"\{\w+\}", "", tpl)
        self.check(not re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", fixed, re.I), f"{tag} viz{k}: this visual has sliders but its title states a fixed number: '{tpl}'")
        if typ == "grid-2d":
            m = re.search(r"(\d+) \w+s launched: (\d+) x (\d+) \w+s of (\d+) x (\d+), for a (\d+) x (\d+) matrix", leg)
            _, gx, gy, bx, by, rows, cols = (int(x) for x in m.groups())
            vals = {"rows": rows, "cols": cols, "blockX": bx, "blockY": by, "blocksX": gx, "blocksY": gy, "elements": rows * cols}
        else:
            if getattr(self, "lang", "cuda") == "triton":
                m = re.search(r"grid = (\d+) programs?, BLOCK = (\d+): (\d+) lanes for (\d+) elements", leg)
                blocks, bs, thr, el = (int(x) for x in m.groups())
            else:
                m = re.search(r"(\d+) threads launched in (\d+) \w+ of (\d+) for (\d+) elements", leg)
                thr, blocks, bs, el = (int(x) for x in m.groups())
            vals = {"elements": el, "blockSize": bs, "blocks": blocks, "threads": thr}
        want = re.sub(r"\{(\w+)\}", lambda mm: str(vals.get(mm.group(1), mm.group(0))), tpl)
        self.check(shown == want, f"{tag} viz{k}: title says '{shown}' but the sliders are at {vals} (expected '{want}')")
        self.check("{" not in shown, f"{tag} viz{k}: title still has a placeholder: '{shown}'")

    def thread_grid_guard(self, tag, k, sel, base):
        """The guard checkbox: off, every spare thread writes past the end (and the picture says so); on, none does."""
        c = self.c
        legend = lambda: c.eval(f"{sel}.querySelector('.viz-legend').innerText")
        spare = c.eval(f"{sel}.querySelectorAll('.tg-thread.vz-out').length")
        self.check(spare > 0, f"{tag} viz{k}: guard demo has no spare threads")
        self.check(c.eval(f"{sel}.querySelectorAll('.tg-pcell.vz-bad').length") == 0, f"{tag} viz{k}: guard on, but cells after the array are marked written")
        c.eval(f"{sel}.querySelector('.tg-tog input').click()", False)
        time.sleep(0.1)
        bad = c.eval(f"{sel}.querySelectorAll('.tg-pcell.vz-bad').length")
        self.check(bad == spare, f"{tag} viz{k}: guard off marks {bad} cells written, expected {spare}")
        word = "Mask" if getattr(self, "lang", "cuda") == "triton" else "Guard"
        self.check(f"{word} off" in legend(), f"{tag} viz{k}: guard off is not said in text: {legend()}")
        c.eval(f"{sel}.querySelectorAll('.tg-thread.vz-out')[0].click()", False)
        info = c.eval(f"{sel}.querySelector('.viz-info').innerText")
        self.check(f"No {word.lower()}" in info, f"{tag} viz{k}: info of a spare thread without the guard: {info}")
        self.shot(base + "_c_guard_off", self.rect(sel))
        c.eval(f"{sel}.querySelector('.tg-tog input').click()", False)
        time.sleep(0.1)
        self.check(c.eval(f"{sel}.querySelectorAll('.tg-pcell.vz-bad').length") == 0, f"{tag} viz{k}: guard back on, cells still marked")
        self.check(f"The {word.lower()}" in c.eval(f"{sel}.querySelector('.viz-info').innerText"), f"{tag} viz{k}: guard on, info does not mention the guard")

    def grid_2d(self, tag, k, sel, base):
        """grid-2d: select by click and by arrow keys, sliders, every code variant (memory summary against an independent calculation), broadcast values."""
        c = self.c
        thr = f"{sel}.querySelectorAll('.g2-thread')"
        info = lambda: c.eval(f"{sel}.querySelector('.viz-info').innerText")
        c.eval(f"{thr}[1].click()", False)
        i1 = info()
        c.eval(f"{thr}[1].focus()", False)
        c.key("ArrowRight", "ArrowRight", 39)
        time.sleep(0.15)
        sx = c.eval(f"{sel}.querySelector('.g2-thread[aria-pressed=true]').dataset.x + ',' + {sel}.querySelector('.g2-thread[aria-pressed=true]').dataset.y")
        self.check(sx == "2,0", f"{tag} viz{k}: grid-2d selected {sx} after click on 1 and ArrowRight, expected 2,0")
        self.check(info() != i1, f"{tag} viz{k}: grid-2d ArrowRight did not change the text")
        c.key("ArrowDown", "ArrowDown", 40)
        time.sleep(0.15)
        sx = c.eval(f"{sel}.querySelector('.g2-thread[aria-pressed=true]').dataset.x + ',' + {sel}.querySelector('.g2-thread[aria-pressed=true]').dataset.y")
        self.check(sx == "2,1", f"{tag} viz{k}: grid-2d selected {sx} after ArrowDown, expected 2,1")
        legend = lambda: c.eval(f"{sel}.querySelector('.viz-legend').innerText")
        parse = lambda: tuple(int(x) for x in re.search(r"(\d+) \w+s launched: (\d+) x (\d+) \w+s of (\d+) x (\d+), for a (\d+) x (\d+) matrix", legend()).groups())
        self.shot(base + "_b_selected", self.rect(sel))
        n_sl = c.eval(f"{sel}.querySelectorAll('input[type=range]').length")
        for si in range(n_sl):   # move every slider away from its start and back
            before = legend()
            c.eval(f"(() => {{ const r = {sel}.querySelectorAll('input[type=range]')[{si}]; const v = +r.value; r.value = v > +r.min ? v - 1 : v + 1; r.dispatchEvent(new Event('input')); }})()", False)
            time.sleep(0.1)
            self.check(legend() != before, f"{tag} viz{k}: slider {si} did not change the legend")
            self.check_title(tag, k, sel, "grid-2d")
            self.shot(f"{base}_c_slider{si}", self.rect(sel))
        has_sel = c.eval(f"!!{sel}.querySelector('.g2-pick select')")
        if has_sel:
            opts = c.eval(f"[...{sel}.querySelectorAll('.g2-pick option')].map(o => o.value)")
            for oi, v in enumerate(opts):
                c.eval(f"(() => {{ const s = {sel}.querySelector('.g2-pick select'); s.value = '{v}'; s.dispatchEvent(new Event('change')); }})()", False)
                time.sleep(0.1)
                _, gx, gy, bx, by, rows, cols = parse()
                want = grid2d_expected(v, rows, cols, bx, by)
                n = rows * cols
                got = c.eval(f"{sel}.querySelector('.g2-sum').innerText")
                text = f"Memory: {n} cells. Written once: {want[0]}. Never written: {want[1]}. Written more than once: {want[2]}. Writes past the end of the array: {want[3]}."
                self.check(got == text, f"{tag} viz{k}: variant {v} says '{got}', independent calculation says '{text}'")
                cells = c.eval(f"[...{sel}.querySelectorAll('.g2-strip:not(.g2-past) .g2-mcell')].filter(x => x.dataset.w === '0').length")
                self.check(cells == want[1], f"{tag} viz{k}: variant {v} shows {cells} unwritten memory cells, expected {want[1]}")
                if v != "correct":
                    wrong = c.eval(f"{sel}.querySelector('.g2-sum').className")
                    self.check(("g2-wrong" in wrong) == (want[0] != n or want[3] > 0), f"{tag} viz{k}: variant {v} summary style {wrong}")
                c.eval(f"{thr}[{(oi * 7) % 20}].click()", False)    # a thread whose text is read in the screenshot
                self.shot(f"{base}_d_variant{oi}_{v}", self.rect(sel))
            c.eval(f"(() => {{ const s = {sel}.querySelector('.g2-pick select'); s.selectedIndex = 0; s.dispatchEvent(new Event('change')); }})()", False)
        if c.eval(f"!!{sel}.querySelector('.tg-data')"):      # broadcast: shown value equals a[col] + b[row]
            c.eval(f"{thr}[9].click()", False)
            inf = info()
            m = re.search(r"reads a\[(\d+)\] = (-?\d+) and b\[(\d+)\] = (-?\d+)\nwrites out\[\d+\]\[\d+\] = (-?\d+)", inf)
            self.check(m is not None and int(m.group(2)) + int(m.group(4)) == int(m.group(5)), f"{tag} viz{k}: broadcast text is wrong: {inf}")
            shown = c.eval(f"{sel}.querySelector('.g2-thread[aria-pressed=true] .g2-v').innerText")
            self.check(m is not None and shown == m.group(5), f"{tag} viz{k}: broadcast thread shows {shown}, text says {m and m.group(5)}")
            self.check(c.eval(f"{sel}.querySelectorAll('.g2-sc').length") > 0 and c.eval(f"{sel}.querySelectorAll('.g2-sr').length") > 0, f"{tag} viz{k}: broadcast does not mark the threads that share a row or column")
            self.shot(base + "_e_broadcast", self.rect(sel))

    def tile_walk(self, tag, k, sel):   # (cur_sel is still this visual)
        c = self.c
        for lines in (2, 4, 8, 16, 32):
            c.eval(f"{sel}.tileWalk.setCache({lines})", False)
            got = c.eval(f"{sel}.tileWalk.totals()")
            for mode in ("naive", "tiled"):
                want = cache_model.run(8, 4, 4, lines, mode)
                self.check(got[mode] == want, f"{tag} viz{k}: tile-walk {mode} with {lines} lines is {got[mode]}, model says {want}")
        c.eval(f"{sel}.tileWalk.setCache(4)", False)
        self.check("simulated" in c.eval(f"{sel}.innerText").lower(), f"{tag} viz{k}: tile-walk does not say it is simulated")
        # counters shown on screen after stepping to the end equal the model
        b4 = f"{sel}.querySelector('.viz-controls button:nth-child(4)')"
        c.eval(f"(() => {{ const s = {sel}.querySelectorAll('select')[2]; s.selectedIndex = 1; s.dispatchEvent(new Event('change')); }})()", False)
        for _ in range(40):
            c.eval(f"{b4}.click()", False)
        for mode in ("naive", "tiled"):
            txt = c.eval(f"{sel}.querySelector('.tw-panel.{mode} .tw-stats').innerText")
            want = cache_model.run(8, 4, 4, 4, mode)
            self.check(f"Hits {want['hits']}" in txt and f"Misses {want['misses']}" in txt and f"Requests {want['requests']} of" in txt, f"{tag} viz{k}: on-screen {mode} counters '{txt}' do not match the model {want}")
        self.shot(f"{tag}_viz{k:02d}_tile-walk_c_final", self.rect(sel))
        c.eval(f"{sel}.querySelector('.viz-controls button:nth-child(1)').click()", False)

    def glossary(self, tag):
        c = self.c
        n = c.eval("document.querySelectorAll('.gl').length")
        if not n:
            return
        c.eval("document.querySelector('.gl').scrollIntoView({block:'center'}); document.querySelector('.gl').focus()", False)
        time.sleep(0.5)
        vis = c.eval("(() => { const p = document.getElementById('gl-pop'); return !!p && !p.hidden && p.innerText.length > 10 && p.getBoundingClientRect().right <= window.innerWidth + 1; })()")
        self.check(vis, f"{tag}: focusing a glossary term did not show its definition on screen")
        self.shot(f"{tag}_glossary", {"x": 0, "y": 0, "width": c.eval("window.innerWidth"), "height": min(1000, c.eval("window.innerHeight"))})
        c.key("Escape", "Escape", 27)
        time.sleep(0.2)
        self.check(c.eval("document.getElementById('gl-pop').hidden"), f"{tag}: Escape did not close the glossary popover")
        c.eval("document.querySelector('.gl').focus()", False)
        c.key("Enter", "Enter", 13)
        time.sleep(0.3)
        # Enter on a focused term toggles it (it was already opened by focus, so it closes): either state is fine, no error is the check

    def save_code(self, pid, code):
        req = urllib.request.Request(self.base + f"api/track/triton/puzzle/{pid}/save", data=json.dumps({"code": code}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req).read()

    def run_in_ui(self, tag, pid, w, code, expect, want_text):
        """Save `code`, open the puzzle page, press the real Run button, wait for the result panel; check what it says, JS errors and sideways scrolling."""
        c = self.c
        self.save_code(pid, code)
        self.viewport(w, 1000)
        c.call("Page.navigate", url=self.base + "?t=%d#/learn/triton/%s" % (time.time() * 1000, pid))
        for _ in range(60):
            time.sleep(0.25)
            if c.eval("!!document.querySelector('.btn.run') && !document.querySelector('.btn.run').disabled"):
                break
        c.events.clear()
        c.eval("document.querySelector('.btn.run').click()", False)
        txt = ""
        for _ in range(240):
            time.sleep(0.5)
            txt = c.eval("(document.querySelector('.score') || document.querySelector('.banner-err') || {innerText: ''}).innerText")
            if txt:
                break
        full = c.eval("document.body.innerText")
        self.check(bool(txt), f"{tag}: no result appeared after Run")
        self.check(expect in txt, f"{tag}: result says {txt[:80]!r}, expected {expect!r}")
        for w_ in want_text:
            self.check(w_.lower() in full.lower(), f"{tag}: the page does not show {w_!r}")      # headings are upper-cased by CSS
        self.check("Triton (Python)" in full or "Triton" in full, f"{tag}: language is not shown")
        errs = c.errors()
        self.check(not errs, f"{tag}: JavaScript errors: {errs[:3]}")
        sw = c.eval("[document.documentElement.scrollWidth, window.innerWidth]")
        self.check(sw[0] <= sw[1] + 1, f"{tag}: page scrolls sideways ({sw[0]} > {sw[1]})")
        res = c.eval("(() => { const r = document.querySelector('.score'); if (!r) return null; let p = r.parentElement; return [p.scrollWidth, p.clientWidth]; })()")
        if res:
            self.check(res[0] <= res[1] + 1, f"{tag}: result panel scrolls sideways {res}")
        c.eval("(document.querySelector('.score') || document.body).scrollIntoView()", False)
        time.sleep(0.3)
        self.c.shot(str(self.shots / f"{tag}.png"))
        self.nshots += 1

    def triton_runs(self):
        """A real Triton Run in the UI: each puzzle's solution at 1280 and 360 px, one wrong solution (Memory Error) and one compile error."""
        for pid in TRITON_LESSONS:
            code = (ROOT / "puzzles_triton" / pid / "solution.py").read_text()
            for w in (1280, 360):
                print(f"triton run {pid} {w}px ...", flush=True)
                self.run_in_ui(f"triton_run_{pid[:3]}_{w}", pid, w, code, "Solved!", ["Memory check (partial)", "Not checked"])
        mist = ROOT / "learning" / "measure" / "triton" / "mistakes" / "t03_masks"
        for name, expect, want in (("store_without_mask", "Memory Error", ["Out-of-bounds write", "Not checked"]), ):
            for w in (1280, 360):
                print(f"triton run mistake {name} {w}px ...", flush=True)
                self.run_in_ui(f"triton_run_t03_{name}_{w}", "t03_masks", w, (mist / f"{name}.py").read_text(), expect, want)
        bad = (ROOT / "learning" / "measure" / "triton" / "mistakes" / "t01_map" / "no_constexpr.py").read_text()
        print("triton run compile error ...", flush=True)
        self.run_in_ui("triton_run_t01_compile_error", "t01_map", 1280, bad, "Compile Error", ["arange's arguments must be of type tl.constexpr"])
        self.check(self.c.eval("document.querySelectorAll('.srcref').length") >= 1, "compile error shows no clickable your_code.py line")

    def run(self):
        a = self.a
        counts = {}
        for pid in LESSONS:
            md = (ROOT / "puzzles" / pid / "lesson.md").read_text()
            counts[pid] = len(re.findall(r"^```viz\s*$", md, re.M))
        demo_viz = 21
        tcounts = {pid: len(re.findall(r"^```viz\s*$", (ROOT / "puzzles_triton" / pid / "lesson.md").read_text(), re.M)) for pid in TRITON_LESSONS}
        mcounts = {pid: len(re.findall(r"^```viz\s*$", (ROOT / "puzzles_metal" / pid / "lesson.md").read_text(), re.M)) for pid in METAL_LESSONS}
        pages = [(f"lesson_{pid[:3]}", f"#/puzzles/{pid}", counts[pid], 0) for pid in LESSONS] + \
                [(f"lesson_{pid[:3]}", f"#/learn/triton/{pid}", tcounts[pid], 0) for pid in TRITON_LESSONS] + \
                [(f"lesson_m{pid[1:3]}", f"#/learn/metal/{pid}", mcounts[pid], 0) for pid in METAL_LESSONS] + [("viz-demo", "#/viz-demo", demo_viz, 3)]
        if a.only:
            keep = set(a.only.split(","))
            pages = [p for p in pages if p[0] == "viz-demo" and "demo" in keep or p[0][-3:] in keep]
        widths = [1280, 360]
        themes = ["dark", "light"]
        if a.quick:
            widths, themes = [1280], ["dark"]
        for reduced in (False, True):
            self.reduced = reduced
            for tag, route, nviz, nerr in pages:
                for w in widths:
                    for theme in themes:
                        if reduced and (w != 1280 or theme != "dark"):
                            continue
                        self.lang = "metal" if tag.startswith("lesson_m") else ("triton" if tag.startswith("lesson_t") else "cuda")
                        name = f"{tag}{'_reduced' if reduced else ''}"
                        print(f"{name} {w}px {theme} ...", flush=True)
                        self.open(route, w, theme, reduced)
                        self.page_checks(f"{name}@{w}/{theme}", nviz, nerr)
                        self.shot(f"{name}_{w}_{theme}_full")
                        self.step_visuals(name, w, theme)
                        if not reduced:
                            self.glossary(f"{name}_{w}_{theme}")
                        errs = self.c.errors()
                        self.check(not errs, f"{name}@{w}/{theme}: JavaScript errors after stepping: {errs[:3]}")
        if not a.skip_runs:
            self.triton_runs()
        # a level that was not reliably measured says so and shows no number (data copied from the real measurement, flag set by the test)
        self.open("#/viz-demo", 1280, "dark")
        txt = self.c.eval('''(() => { const d = document.createElement('div'); d.className = 'lesson';
          const data = JSON.parse(JSON.stringify(window.__lat || {}));
          return null; })()''')
        res = self.c.eval('''(async () => {
          const r = await fetch('/api/puzzle/p08_shared_reverse'); const j = await r.json(); const data = j.lesson_data;
          data.latency.series.find(s => s.key === 'l2').reliable = false;
          const d = document.createElement('div'); d.className = 'lesson';
          d.innerHTML = '<div class="viz" data-spec="' + esc(JSON.stringify({type: 'memory-path', data: 'latency', levels: [{key: 'dram', label: 'Global'}, {key: 'l2', label: 'L2 cache'}, {key: 'reg', label: 'Register'}], scenarios: [{name: 'from L2', from: 'l2'}]})) + '"></div>';
          document.body.append(d); hydrateViz(d, {lang: 'cuda', data}); const t = d.innerText; d.remove(); return t; })()''')
        self.check("not reliably measured" in res and "110" not in res and "ns (" not in res.split("L2 cache")[1].split("Register")[0], f"unreliable level is shown with a number: {res[:200]}")
        # the theme toggle
        self.open("#/puzzles/p01_map", 1280, "dark")
        self.c.eval("document.getElementById('theme-toggle').click()", False)
        self.check(self.c.eval("document.documentElement.dataset.theme") == "light", "theme toggle did not switch to light")
        self.c.eval("document.getElementById('theme-toggle').click()", False)
        self.check(self.c.eval("document.documentElement.dataset.theme") is None, "theme toggle did not switch back to dark")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=free_port())
    ap.add_argument("--cdp-port", type=int, default=free_port())
    ap.add_argument("--shots", default=None)
    ap.add_argument("--quick", action="store_true", help="1280 px, dark theme only")
    ap.add_argument("--skip-runs", action="store_true", help="do not press Run for the Triton puzzles")
    ap.add_argument("--only", default=None, help="comma-separated pages to test, e.g. p18,p19,demo (default: all standard-2 lessons and the demo)")
    a = ap.parse_args()
    r = Run(a)
    try:
        r.start()
        r.run()
    finally:
        r.stop()
    print(f"\n{r.checks} checks ({getattr(r, 'contrast_checked', 0)} text elements contrast-checked, lesson column {getattr(r, 'col_width', '?')} px at last page), {len(r.fail)} failed, {r.nshots} screenshots in {r.shots}")
    for f in r.fail:
        print(" -", f)
    shutil.rmtree(r.tmp / "profile", ignore_errors=True)
    sys.exit(1 if r.fail else 0)


if __name__ == "__main__":
    main()
