'use strict';
// Verdict views for the practice track: verdict header, per-verdict bodies, runtime card with an SVG log-scale chart,
// resources card (program/design problems). Reuses results.js pieces (linkify, renderTest, renderCheck, sanitizerSection,
// rulesSection, perfSection, section).
//
// renderArenaResult(container, res, ctx)   res = body of POST /api/arena/problem/<slug>/{run,submit}
//   ctx = { jump(line), extras?: {alts: [{label, ms}], earlier: [{id, ms}]} }

const VERDICT_CLASS = {
  'Accepted': 'good', 'Passed': 'good',
  'Resource Limit Exceeded': 'resource', 'Memory Leak': 'resource',
  'Memory Error': 'sanitizer', 'Race Detected': 'sanitizer',
};
const verdictClass = v => VERDICT_CLASS[v] || 'bad';
const verdictName = v => (APP.verdicts && APP.verdicts[v]) || v || 'Unknown';

function renderArenaRunning(container, mode, lang) {
  const tri = lang === 'triton';
  const text = mode === 'submit'
    ? (tri ? 'Compiling, running every test, then the benchmark. This starts a Python process; Triton has no compute-sanitizer.'
           : 'Compiling, running every test, then compute-sanitizer and the benchmark. This can take up to a minute.')
    : (tri ? 'Compiling and running the example (or custom) cases in a Python process.'
           : 'Compiling and running the example (or custom) cases.');
  container.replaceChildren(h('div', { class: 'res-running' }, h('span', { class: 'spinner' }),
    h('div', {}, h('strong', { text: mode === 'submit' ? 'Judging…' : 'Running…' }), h('div', { class: 'muted', text }))));
}

function renderArenaEmpty(container, lang) {
  const tri = lang === 'triton';
  container.replaceChildren(h('div', { class: 'res-empty muted' }, 'Press ', h('kbd', { text: 'Run' }), ' (Ctrl/Cmd+\') to check the testcases, or ',
    h('kbd', { text: 'Submit' }), tri ? ' (Ctrl/Cmd+Enter) to run every test and the benchmark.'
                                     : ' (Ctrl/Cmd+Enter) to run every test, the sanitizers and the benchmark.'));
}

function renderArenaError(container, message) {
  container.replaceChildren(h('div', { class: 'banner banner-err' }, h('strong', { text: 'Could not run: ' }), message));
}

function renderArenaResult(container, res, ctx) {
  const v = res.verdict;
  const isRun = res.mode === 'run';
  const kids = [verdictHeader(res, isRun)];
  const rules = (res.rules || []).filter(r => !r.ok);
  const arenaMemorySection = m => {
    const el = memorySection(m);
    const details = el.querySelector('details');   // show the partial card's checked / not-checked lists
    if (details) details.open = true;
    return el;
  };

  if (v === 'Compile Error') {
    kids.push(section('Compiler output', 'err', h('pre', { class: 'log' }, linkify((res.compile && res.compile.log) || res.message || '(no compiler output)', ctx.jump))));
    if (rules.length) kids.push(rulesSection(res.rules));
  } else {
    if (v === 'Accepted') {
      kids.push(runtimeCard(res, ctx.extras || {}));
      if (res.resources) kids.push(resourcesCard(res.resources));
    } else {
      if (res.fatal && !(res.message || '').includes(res.fatal)) kids.push(h('div', { class: 'banner banner-err' }, h('strong', { text: 'Fatal error: ' }), h('span', { class: 'mono', text: res.fatal })));
      if (v === 'Time Limit Exceeded') kids.push(h('div', { class: 'banner banner-err' }, 'The run did not finish in time. A common cause is a deadlock from ',
        h('code', { text: '__syncthreads()' }), ' inside a branch that not every thread takes, or an infinite loop.'));
      if (res.resources) kids.push(resourcesCard(res.resources));
    }
    for (const w of (res.warnings || [])) kids.push(h('div', { class: 'note-warn', text: String(w) }));
    if (!isRun && v === 'Wrong Answer' && res.failing) {
      kids.push(section('Failing testcase', 'err', renderTest(res.failing, { params: true, noPoints: true, open: true })));
    }
    if (res.memory) kids.push(arenaMemorySection(res.memory));
    if (res.sanitizer && res.sanitizer.length && (v !== 'Accepted' || res.sanitizer.some(s => !s.clean))) kids.push(sanitizerSection(res.sanitizer, ctx));
    if (res.tests && res.tests.length) kids.push(casesSection(res, isRun, v));
    if (v === 'Accepted' && res.perf && res.perf.length) kids.push(perfSection(res.perf));
    if (v === 'Accepted' && res.sanitizer && res.sanitizer.length && res.sanitizer.every(s => s.clean)) {
      kids.push(h('div', { class: 'san-ok muted' }, '✔ ' + res.sanitizer.map(s => s.tool).join(' and ') + ' clean'));
    }
    if (res.stdout) kids.push(section('Program output', '', h('pre', { class: 'log' }, res.stdout)));
  }
  container.replaceChildren(...kids);
  container.scrollTop = 0;
}

function verdictHeader(res, isRun) {
  const v = res.verdict, cls = verdictClass(v);
  const parts = [];
  if (res.total) parts.push(res.passed + ' / ' + res.total + (isRun ? ' cases passed' : ' testcases passed'));
  if (res.elapsed != null) parts.push('took ' + res.elapsed + ' s');
  const ln = langDisplayName(res.language);
  if (ln) parts.push(ln);
  if (res.device && res.device.name) parts.push(APP.system.runningOn + ' ' + res.device.name);
  const kids = [h('div', { class: 'v-name', text: verdictName(v) }), h('div', { class: 'v-sub muted', text: parts.join(' · ') })];
  if (v !== 'Accepted' && v !== 'Passed' && res.message && v !== 'Compile Error') kids.push(h('div', { class: 'v-msg', text: res.message }));
  if (v === 'Compile Error' && res.message) kids.push(h('div', { class: 'v-msg mono', text: res.message.split('\n')[0] }));
  if (v === 'Passed') kids.push(h('div', { class: 'v-msg muted' }, (res.message || '') + ' Run only checks the example (or custom) cases: ',
    h('strong', { text: 'Submit' }), res.language === 'triton' ? ' runs every test and the benchmark.' : ' runs every test, the sanitizers and the benchmark.'));
  return h('div', { class: 'verdict-head ' + cls }, kids);
}

function casesSection(res, isRun, v) {
  const tests = res.tests;
  const passed = tests.filter(t => t.passed).length;
  const list = h('div', { class: 'tests' }, tests.map(t => renderTest(t, { params: true, noPoints: true, open: isRun })));
  // Run: always visible. Submit: collapsed unless it adds information (everything passed / not-run list).
  const title = (isRun ? 'Cases' : 'Testcases') + ' (' + passed + '/' + tests.length + ' passed)';
  return isRun ? section(title, '', list) : section(title, '', list, v !== 'Runtime Error');
}

// ---------------------------------------------------------------- runtime card + chart
function runtimeCard(res, extras) {
  const perf = res.perf || [];
  const parts = [];
  if (perf.length === 1) {
    const p = perf[0];
    if (p.gbps != null) parts.push(Number(p.gbps).toFixed(1) + ' GB/s');
    if (p.gflops != null && (p.gbps == null || p.gflops > 0)) parts.push(Number(p.gflops).toFixed(1) + ' GFLOP/s');
  }
  const compare = [];
  if (res.ratio_ref != null) compare.push(Number(res.ratio_ref).toFixed(2) + '× reference time');
  if (res.speedup_vs_naive != null) compare.push(Number(res.speedup_vs_naive).toFixed(1) + '× faster than naive');
  const points = [];
  if (res.naive_ms != null) points.push({ kind: 'naive', label: 'naive', ms: res.naive_ms });
  if (res.ref_ms != null) points.push({ kind: 'ref', label: 'reference', ms: res.ref_ms });
  for (const a of (extras.alts || [])) points.push({ kind: 'alt', label: a.label, ms: a.ms });
  for (const e of (extras.earlier || [])) points.push({ kind: 'earlier', label: 'earlier #' + e.id, ms: e.ms });
  if (res.runtime_ms != null) points.push({ kind: 'you', label: 'you', ms: res.runtime_ms });
  return h('div', { class: 'runtime-card' },
    h('div', { class: 'rc-top' },
      h('div', {}, h('div', { class: 'rc-label', text: 'Runtime' }), h('div', { class: 'rc-big', text: fmtMs(res.runtime_ms) })),
      h('div', { class: 'rc-side' },
        tierBadge(res.tier),
        parts.length ? h('div', { class: 'rc-thr mono', text: parts.join(' · ') }) : null,
        compare.length ? h('div', { class: 'rc-cmp', text: compare.join(' · ') }) : null)),
    runtimeChart(points),
    h('div', { class: 'muted small', text: 'Measured on ' + ((res.device && res.device.name) || 'this GPU') + '. Runtime is the geometric mean of the benchmark medians; lower is better.' }));
}

const SVGNS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}

const fmtTick = ms => ms >= 1000 ? +(ms / 1000).toPrecision(2) + ' s' : ms >= 0.01 ? +ms.toPrecision(2) + ' ms' : +(ms * 1000).toPrecision(2) + ' µs';

/** points: [{kind: 'naive'|'ref'|'alt'|'earlier'|'you', label, ms}] -> <svg> with a log-scale time axis (left = faster). */
function runtimeChart(points) {
  const pts = points.filter(p => p.ms > 0 && isFinite(p.ms));
  const W = window.innerWidth < 520 ? 340 : 640, H = 138, L = 26, R = 26, AX = 108;
  if (!pts.length) return h('span');
  let lo = Math.min(...pts.map(p => p.ms)), hi = Math.max(...pts.map(p => p.ms));
  if (hi / lo < 1.25) { lo /= 1.6; hi *= 1.6; }
  const a = Math.log10(lo) - 0.12, b = Math.log10(hi) + 0.12;
  const X = ms => L + (Math.log10(ms) - a) / (b - a) * (W - L - R);
  const root = svg('svg', { class: 'rt-chart', viewBox: '0 0 ' + W + ' ' + H, role: 'img', preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'Runtime on a log scale: ' + pts.map(p => p.label + ' ' + fmtMs(p.ms)).join(', ') });
  root.append(svg('line', { class: 'rt-axis', x1: L - 8, x2: W - R + 8, y1: AX, y2: AX }));
  // ticks at 1-2-5 per decade
  for (let d = Math.floor(a); d <= Math.ceil(b); d++) {
    for (const m of [1, 2, 5]) {
      const ms = m * Math.pow(10, d);
      if (Math.log10(ms) < a || Math.log10(ms) > b) continue;
      const x = X(ms);
      root.append(svg('line', { class: 'rt-tick', x1: x, x2: x, y1: AX, y2: AX + (m === 1 ? 7 : 4) }));
      if (m === 1 || (b - a) < 3) root.append(svg('text', { class: 'rt-ticklbl', x, y: AX + 20, 'text-anchor': 'middle' }, fmtTick(ms)));
    }
  }
  // markers; labelled ones are staggered over 3 rows so the text does not overlap
  const labelled = pts.filter(p => p.kind !== 'earlier').sort((p, q) => X(p.ms) - X(q.ms));
  const rowEnd = [-1e9, -1e9, -1e9], rowY = [84, 64, 44];
  for (const p of pts.filter(p => p.kind === 'earlier')) {
    root.append(svg('circle', { class: 'rt-pt earlier', cx: X(p.ms), cy: AX, r: 3.5 }, svg('title', {}, p.label + ': ' + fmtMs(p.ms))));
  }
  for (const p of labelled.filter(p => p.kind === 'ref')) {   // ring, so it stays visible when "you" sits on the same spot
    root.append(svg('circle', { class: 'rt-ring ref', cx: X(p.ms), cy: AX, r: 9 }));
  }
  for (const p of labelled) {
    const x = X(p.ms), text = p.label + ' ' + fmtMs(p.ms), w = text.length * 6.4 + 8;
    let x0 = clamp(x - w / 2, 2, W - w - 2);
    let row = rowEnd.findIndex(e => x0 >= e + 6);
    if (row < 0) row = rowEnd.indexOf(Math.min(...rowEnd));
    rowEnd[row] = x0 + w;
    root.append(svg('line', { class: 'rt-leader ' + p.kind, x1: x, x2: x, y1: rowY[row] + 4, y2: AX - 6 }));
    root.append(svg('text', { class: 'rt-lbl ' + p.kind, x: x0 + w / 2, y: rowY[row], 'text-anchor': 'middle' }, text));
    root.append(svg('circle', { class: 'rt-pt ' + p.kind, cx: x, cy: AX, r: p.kind === 'you' ? 5.5 : 5 }, svg('title', {}, p.label + ': ' + fmtMs(p.ms))));
  }
  return h('div', { class: 'rt-wrap' }, root);
}

// ---------------------------------------------------------------- resources card (program / design problems)
const RES_FIELDS = [
  ['device_bytes_peak', 'Peak device memory', 'bytes', ['peak_device_bytes', 'device_peak_bytes', 'device_peak']],
  ['allocations', 'Device allocations', 'count', ['alloc_count', 'num_allocations']],
  ['pinned_host_bytes', 'Pinned host memory', 'bytes', ['pinned_bytes', 'pinned_host_peak']],
  ['h2d_bytes', 'Host → device', 'bytes', []],
  ['d2h_bytes', 'Device → host', 'bytes', []],
  ['d2d_bytes', 'Device → device', 'bytes', []],
  ['memcpy_calls', 'Memcpy calls', 'count', ['copies', 'memcpy_count']],
  ['leaked_bytes', 'Leaked device memory', 'bytes', ['leak_bytes', 'device_bytes_live', 'live_bytes']],
];
/** res.resources = {device_bytes_peak, allocations, ..., limits: {name: limit | {limit, value}}} (shape documented in ARENA_PROGRESS.md). */
function resourcesCard(r) {
  const limits = r.limits || {};
  const rows = [];
  const seen = new Set(['type', 'limits', 'name']);
  const limitOf = key => {
    const l = limits[key] != null ? limits[key] : r['limit_' + key];
    return l && typeof l === 'object' ? l.limit : l;
  };
  for (const [key, label, unit, aliases] of RES_FIELDS) {
    const k = [key, ...aliases].find(x => r[x] != null);
    if (k == null) continue;
    seen.add(k);
    rows.push({ label, value: Number(r[k]), limit: limitOf(key) != null ? Number(limitOf(key)) : limitOf(k) != null ? Number(limitOf(k)) : null, unit });
  }
  for (const [k, v] of Object.entries(r)) {          // anything else numeric the harness reported
    if (seen.has(k) || typeof v !== 'number') continue;
    rows.push({ label: k.replace(/_/g, ' '), value: v, limit: limitOf(k) != null ? Number(limitOf(k)) : null, unit: /bytes$/.test(k) ? 'bytes' : 'count' });
  }
  const fmt = (v, unit) => unit === 'bytes' ? fmtBytes(v) : String(Math.round(v));
  return h('section', { class: 'res-sec resources-card' }, h('h3', { class: 'res-h', text: 'Resources' }),
    h('div', { class: 'res-grid' }, rows.map(row => {
      const over = row.limit != null && row.value > row.limit;
      return h('div', { class: 'res-cell' + (over ? ' over' : '') },
        h('div', { class: 'rl', text: row.label }),
        h('div', { class: 'rv mono' }, fmt(row.value, row.unit), row.limit != null ? h('span', { class: 'lim', text: ' / ' + fmt(row.limit, row.unit) }) : null),
        over ? h('div', { class: 'ro', text: 'over the limit' }) : null);
    })));
}
