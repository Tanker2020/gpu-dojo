'use strict';
// Renders the JSON returned by POST /api/puzzle/<id>/run (see checker/runner.check) into the results panel.
// ctx = { jump(line), next: {href, title} | null }

const SRC_REF_RE = /your_code\.(?:cu|py)[:(](\d+)/g;

/** Text -> fragment, turning "your_code.cu:NN" / "your_code.cu(NN)" / "your_code.py:NN" into links that jump to that editor line. */
function linkify(text, jump) {
  const frag = document.createDocumentFragment();
  let last = 0, m;
  SRC_REF_RE.lastIndex = 0;
  while ((m = SRC_REF_RE.exec(text))) {
    frag.append(text.slice(last, m.index));
    const line = +m[1];
    frag.append(h('a', { class: 'srcref', href: 'javascript:void(0)', title: 'Jump to line ' + line, onclick: e => { e.preventDefault(); jump(line); } }, m[0]));
    last = m.index + m[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

function renderRunning(container, lang) {
  const triton = lang === 'triton';
  container.replaceChildren(h('div', { class: 'res-running' }, h('span', { class: 'spinner' }),
    h('div', {}, h('strong', { text: triton ? 'Starting Python, compiling your kernel and running…' : 'Compiling and running…' }),
      h('div', { class: 'muted', text: triton ? 'Each run starts a fresh Python process: loading torch and compiling the kernel take a few seconds. Tests and (for some puzzles) benchmarks run on the GPU.'
        : 'Tests, compute-sanitizer and (for some puzzles) benchmarks run on the GPU. This can take up to a minute.' }))));
}

function renderRunError(container, message) {
  container.replaceChildren(h('div', { class: 'banner banner-err' }, h('strong', { text: 'Could not run: ' }), message));
}

function renderEmptyResults(container) {
  container.replaceChildren(h('div', { class: 'res-empty muted' }, 'Press ', h('kbd', { text: 'Run' }), ' (Ctrl/Cmd+Enter) to compile your kernel and check it. Results appear here.'));
}

function renderResults(container, res, ctx) {
  const kids = [scoreHeader(res, ctx)];

  if (res.status === 'compile_error' || (res.compile && !res.compile.ok)) {
    kids.push(section('Compile error', 'err',
      h('pre', { class: 'log' }, linkify(res.compile.log || '(no compiler output)', ctx.jump))));
    if (res.rules && res.rules.length) kids.push(rulesSection(res.rules));
    container.replaceChildren(...kids);
    container.scrollTop = 0;
    return;
  }

  if (res.status === 'timeout') {
    kids.push(h('div', { class: 'banner banner-err' }, h('strong', { text: 'Timed out. ' }),
      res.language === 'triton' ? 'Your program ran too long and was killed. A common cause is a kernel loop that never ends. The tests before it were judged; the rest were not run.'
        : 'Your program ran too long and was killed. A common cause is a deadlock from __syncthreads() inside a branch that not every thread takes, or an infinite loop.'));
  }
  if (res.fatal) {
    kids.push(h('div', { class: 'banner banner-err' }, h('strong', { text: 'Fatal error: ' }), h('span', { class: 'mono', text: res.fatal })));
  } else if (res.status === 'runtime_error') {
    kids.push(h('div', { class: 'banner banner-err' }, h('strong', { text: 'The program crashed.' })));
  }
  if (res.compile && res.compile.log && /warning/.test(res.compile.log)) {
    kids.push(section('Compiler warnings', 'warn', h('pre', { class: 'log' }, linkify(res.compile.log, ctx.jump)), true));
  }
  if (res.rules && res.rules.length) kids.push(rulesSection(res.rules));
  if (res.tests && res.tests.length) kids.push(testsSection(res.tests, ctx));
  if (res.stdout) kids.push(section('Program output', '', h('pre', { class: 'log' }, res.stdout)));
  if (res.sanitizer && res.sanitizer.length) kids.push(sanitizerSection(res.sanitizer, ctx));
  if (res.memory) kids.push(memorySection(res.memory));
  if (res.language === 'triton') kids.push(h('div', { class: 'note-info', text: 'Not checked in Triton: data races. A race shows up only as a wrong answer.' }));
  if (res.perf && res.perf.length) kids.push(perfSection(res.perf));

  container.replaceChildren(...kids);
  container.scrollTop = 0;
}

// ---------------------------------------------------------------- pieces
function section(title, kind, body, collapsed) {
  const head = h('h3', { class: 'res-h' }, title);
  if (collapsed !== undefined) {
    return h('details', { class: 'res-sec ' + (kind || ''), open: !collapsed }, h('summary', { class: 'res-h' }, title), body);
  }
  return h('section', { class: 'res-sec ' + (kind || '') }, head, body);
}

function scoreHeader(res, ctx) {
  const s = res.score || { total: 0 };
  const parts = [['Tests', s.tests, s.tests_max, 'tests'], s.memory_max != null ? ['Memory (partial)', s.memory, s.memory_max, 'san'] : ['Sanitizer', s.sanitizer, s.sanitizer_max, 'san'], ['Perf', s.perf, s.perf_max, 'perf']]
    .filter(p => p[2] > 0);
  const bar = h('div', { class: 'score-bar' }, parts.map(([name, v, max, cls]) =>
    h('div', { class: 'seg ' + cls, style: 'flex:' + max + ' 1 0', title: name + ': ' + v + ' / ' + max },
      h('div', { class: 'seg-fill', style: 'width:' + clamp(100 * (v || 0) / max, 0, 100) + '%' }))));
  const legend = h('div', { class: 'score-legend' }, parts.map(([name, v, max, cls]) =>
    h('span', {}, h('i', { class: 'dot ' + cls }), name + ' ' + fmtScore(v) + '/' + max)));
  const statusText = res.solved ? 'Solved!' : res.verdict ? (APP.verdicts[res.verdict] || res.verdict) : res.status === 'compile_error' ? 'Compile error' : res.status === 'timeout' ? 'Timed out'
    : res.status === 'runtime_error' ? 'Runtime error' : 'Not solved yet';
  const head = h('div', { class: 'score-top' },
    h('div', { class: 'score-big' }, h('span', { class: 'num', text: String(s.total) }), h('span', { class: 'of', text: '/100' })),
    h('div', { class: 'score-meta' },
      h('div', { class: 'score-status', text: (res.solved ? '✔ ' : '') + statusText }),
      h('div', { class: 'muted' }, (res.elapsed != null ? 'took ' + res.elapsed + ' s' : ''), (langDisplayName(res.language) ? ' · ' + langDisplayName(res.language) : ''),
        (res.device && res.device.name ? ' · ' + APP.system.runningOn + ' ' + res.device.name : ''))));
  const kids = [head, bar, legend];
  if (s.rules_penalty) kids.push(h('div', { class: 'note-warn', text: 'A rule was violated, so the score is halved (see Rules below).' }));
  if (res.solved) {
    kids.push(h('div', { class: 'solved-note' }, res.language === 'triton' ? 'All tests pass, the memory check found no damage (it is partial: see below) and every rule is satisfied.'
      : 'All tests pass, the sanitizers are clean and every rule is satisfied.',
      ctx.next ? h('a', { class: 'btn primary small', href: ctx.next.href }, 'Next: ' + ctx.next.title + ' →') : null));
  }
  return h('div', { class: 'score' + (res.solved ? ' solved' : '') + (res.status === 'compile_error' ? ' failed' : '') }, kids);
}
const fmtScore = v => (Math.round((v || 0) * 10) / 10).toString();

function rulesSection(rules) {
  return section('Rules', rules.every(r => r.ok) ? '' : 'warn',
    h('ul', { class: 'rules' }, rules.map(r => h('li', { class: r.ok ? 'ok' : 'bad' }, h('span', { class: 'ico', text: r.ok ? '✔' : '✘' }), r.desc,
      !r.ok && r.message ? h('span', { class: 'muted', text: ' (' + r.message + ')' }) : null))));
}

function testsSection(tests, ctx) {
  const passed = tests.filter(t => t.passed).length;
  return section('Tests (' + passed + '/' + tests.length + ' passed)', '', h('div', { class: 'tests' }, tests.map(t => renderTest(t))));
}

/** opts (arena): {params: true} adds the scalar params as chips, {noPoints: true} hides the per-test points. */
function renderTest(t, opts) {
  opts = opts || {};
  const state = t.not_run ? 'notrun' : t.skipped ? 'skipped' : t.passed ? 'pass' : 'fail';
  const icon = { pass: '✔', fail: '✘', notrun: '–', skipped: '–' }[state];
  const body = h('div', { class: 'test-body' });
  if (state === 'notrun') body.append(h('p', { class: 'muted', text: 'Not run: the program stopped (crash, fatal error or timeout) before reaching this test.' }));
  if (state === 'skipped') body.append(h('p', { class: 'muted', text: t.reason || 'Skipped in this mode.' }));
  const chipList = (t.info || []).concat(opts.params ? (t.params || []) : []);
  if (chipList.length) {
    body.append(h('div', { class: 'chips' }, chipList.map(([k, v]) => h('span', { class: 'chip' }, h('span', { class: 'k', text: k }), h('span', { class: 'v', text: String(v) })))));
  }
  for (const c of (t.checks || [])) body.append(renderCheck(c));
  for (const s of (t.shows || [])) body.append(h('div', { class: 'show' }, h('div', { class: 'cap', text: 'input ' + s.label + ' (' + s.shape.join(' x ') + ')' }), gridTable(s.data, { r0: (s.origin || [0, 0])[0], c0: (s.origin || [0, 0])[1], cols: s.shape[1], cls: 'small' })));
  return h('details', { class: 'test ' + state, open: opts.open != null ? opts.open : state === 'fail' },
    h('summary', {}, h('span', { class: 'ico', text: icon }), h('span', { class: 'tname', text: t.name }),
      opts.noPoints ? null : h('span', { class: 'pts', text: t.passed ? '+' + t.points : (state === 'notrun' || state === 'skipped' ? '' : '0/' + t.points) })),
    body);
}

function renderCheck(c) {
  const box = h('div', { class: 'check ' + (c.passed ? 'pass' : 'fail') },
    h('div', { class: 'cmsg' }, h('span', { class: 'ico', text: c.passed ? '✔' : '✘' }), h('span', {}, h('strong', { text: c.label + ': ' }), c.message || '')));
  if (c.expected && c.actual && c.shape) {
    const [R, C] = c.shape;
    const [r0, c0] = c.origin || [0, 0];
    const bad = new Set((c.bad || []).map(b => b.flat));
    const truncated = (c.n_bad || 0) > (c.bad || []).length;
    const isBad = (i, j, e, a) => {
      if (bad.has((r0 + i) * C + (c0 + j))) return true;
      return truncated && e !== a && !(typeof e === 'number' && typeof a === 'number' && Math.abs(e - a) <= 1e-5 * Math.max(1, Math.abs(e)));
    };
    const wrows = c.expected.length, wcols = wrows ? c.expected[0].length : 0;
    if (!c.passed || R * C <= 64) {
      box.append(h('div', { class: 'diff' },
        h('div', {}, h('div', { class: 'cap', text: 'expected' }), gridTable(c.expected, { r0, c0, cols: C, cls: 'exp', isBad })),
        h('div', {}, h('div', { class: 'cap', text: 'actual (mismatches in red; hover for the expected value)' }), gridTable(c.actual, { r0, c0, cols: C, cls: 'act', isBad, expected: c.expected }))));
      if (wrows < R || wcols < C) box.append(h('div', { class: 'muted small', text: 'Showing a ' + wrows + ' x ' + wcols + ' window starting at row ' + r0 + ', column ' + c0 + ' of ' + R + ' x ' + C + '.' }));
    }
    if (c.bad && c.bad.length) {
      const shown = c.bad.slice(0, 12);
      box.append(h('table', { class: 'badlist' },
        h('thead', {}, h('tr', {}, h('th', { text: 'index' }), h('th', { text: 'expected' }), h('th', { text: 'got' }))),
        h('tbody', {}, shown.map(b => h('tr', {}, h('td', { text: b.idx }), h('td', { text: fmtNum(b.exp) }), h('td', { class: 'got', text: fmtNum(b.got) }))))));
      if ((c.n_bad || 0) > shown.length) box.append(h('div', { class: 'muted small', text: '…and ' + (c.n_bad - shown.length) + ' more mismatches (' + c.n_bad + ' of ' + c.n + ' in total).' }));
    }
  }
  return box;
}

/** data: 2D array (a window). Header row/column show the real row/column indices (offset by r0/c0). */
function gridTable(data, o) {
  const cols = data.length ? data[0].length : 0;
  const head = h('tr', {}, h('th', { class: 'corner' }), Array.from({ length: cols }, (_, j) => h('th', { text: String(o.c0 + j) })));
  const body = data.map((row, i) => h('tr', {}, h('th', { text: String(o.r0 + i) }), row.map((v, j) => {
    const bad = o.isBad ? o.isBad(i, j, o.expected ? o.expected[i][j] : v, v) : false;
    // for the expected grid we compare against the actual via the same flat set, so isBad needs (e,a) only for truncation fallback
    return h('td', { class: bad ? 'bad' : null, title: bad && o.expected ? 'expected ' + fmtNum(o.expected[i][j]) : null, text: fmtNum(v) });
  })));
  return h('div', { class: 'grid-wrap' }, h('table', { class: 'grid ' + (o.cls || '') }, h('thead', {}, head), h('tbody', {}, body)));
}

function sanitizerSection(list, ctx) {
  return section('Sanitizers', list.every(s => s.clean) ? '' : 'warn', h('div', { class: 'san-list' }, list.map(s => {
    const head = h('span', {}, h('span', { class: 'ico ' + (s.clean ? 'ok' : 'bad'), text: s.clean ? '✔' : '✘' }), h('strong', { text: s.tool }), h('span', { class: 'muted', text: ' ' + (s.summary || '') }));
    if (!s.report) return h('div', { class: 'san' }, head);
    return h('details', { class: 'san', open: !s.clean }, h('summary', {}, head), h('pre', { class: 'log' }, linkify(s.report, ctx.jump)));
  })));
}

/** Triton: the memory check is partial. Say what it looked at and what it did not, never "clean" for the whole program. */
function memorySection(m) {
  const head = h('span', {}, h('span', { class: 'ico ' + (m.clean ? 'ok' : 'bad'), text: m.clean ? '✔' : m.clean === false ? '✘' : '–' }), h('strong', { text: 'Guard zones' }), h('span', { class: 'muted', text: ' ' + (m.summary || '') }));
  const body = h('div', { class: 'mem-body' },
    (m.damaged || []).map(d => h('div', { class: 'check fail' }, h('div', { class: 'cmsg' }, h('span', { class: 'ico', text: '✘' }), h('span', {}, h('strong', { text: d.test + ': ' }), d.message)))),
    h('div', { class: 'mem-h', text: 'Checked' }), h('ul', { class: 'mem-list' }, (m.checked || []).map(x => h('li', { text: x }))),
    h('div', { class: 'mem-h', text: 'Not checked' }), h('ul', { class: 'mem-list mem-not' }, (m.not_checked || []).map(x => h('li', { text: x }))));
  return section(m.title || 'Memory check (partial)', m.clean === false ? 'warn' : '', h('div', { class: 'san-list' }, h('details', { class: 'san', open: m.clean !== true }, h('summary', {}, head), body)));
}

function perfSection(rows) {
  const anyRef = rows.some(r => r.ref_ms != null);
  const f = (v, d) => v == null ? '–' : Number(v).toFixed(d);
  const table = h('table', { class: 'perf' },
    h('thead', {}, h('tr', {}, ['benchmark', 'your ms', 'throughput', anyRef ? 'ref ms' : null, anyRef ? 'ratio' : null, anyRef ? 'tier' : null].filter(Boolean).map(x => h('th', { text: x })))),
    h('tbody', {}, rows.map(r => h('tr', {},
      h('td', { text: r.name }), h('td', { text: f(r.ms, 3) }),
      h('td', { text: r.gbps != null ? f(r.gbps, 1) + ' GB/s' : r.gflops != null ? f(r.gflops, 1) + ' GFLOP/s' : '–' }),
      anyRef ? h('td', { text: f(r.ref_ms, 3) }) : null,
      anyRef ? h('td', { text: r.ratio != null ? f(r.ratio, 2) + 'x' : '–' }) : null,
      anyRef ? h('td', {}, r.tier ? h('span', { class: 'tier ' + r.tier.replace(/\s+/g, '-'), text: r.tier }) : '–') : null))));
  return section('Performance', '', h('div', { class: 'table-wrap' }, table));
}
