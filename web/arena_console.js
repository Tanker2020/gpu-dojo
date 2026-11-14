'use strict';
// Console under the editor: "Testcase" (editable cases) and "Test Result" tabs, plus the Run / Submit flow.
// Uses the page object A from arena_problem.js.

const MAX_CASES = 12;   // arena_engine/spec.py MAX_CUSTOM_CASES

// ---------------------------------------------------------------- cases model
function caseFromExample(ex, custom) {
  const c = { name: ex.name, custom: !!custom, expect: ex.expect || {}, scalars: {}, arrays: {} };
  for (const [k, v] of Object.entries(ex.scalars || {})) c.scalars[k] = String(v);
  for (const [k, v] of Object.entries(ex.data || {})) c.arrays[k] = JSON.stringify(v);
  c.orig = JSON.stringify([c.scalars, c.arrays]);
  return c;
}
function initCases(A) {
  A.cases = (A.data.examples || []).map(ex => caseFromExample(ex, false));
  A.sel = 0;
  A.caseError = null;
}
const caseEdited = c => c.custom || JSON.stringify([c.scalars, c.arrays]) !== c.orig;

/** Parse the text fields. Returns {error} or {tests: [...] | null} (null = nothing edited, so run the examples). */
function collectCustom(A) {
  if (!A.cases.some(caseEdited)) return { tests: null };
  const tests = [];
  for (const c of A.cases) {
    const scalars = {}, data = {};
    for (const [k, t] of Object.entries(c.scalars)) {
      const v = Number(String(t).trim());
      if (String(t).trim() === '' || !isFinite(v)) return { error: c.name + ': scalar ' + k + ' must be a number (got "' + t + '")' };
      scalars[k] = v;
    }
    for (const [k, t] of Object.entries(c.arrays)) {
      let v;
      const s = String(t).trim();
      try { v = JSON.parse(s.startsWith('[') ? s : '[' + s + ']'); } catch (e) { return { error: c.name + ': array ' + k + ' is not valid JSON (use [1, 2, 3])' }; }
      if (!Array.isArray(v) || !v.every(x => typeof x === 'number' && isFinite(x))) return { error: c.name + ': array ' + k + ' must be a flat list of numbers' };
      data[k] = v;
    }
    for (const p of A.data.params) {       // same check as the server, so a typo does not cost a round trip
      if (!(p.name in data)) continue;
      const want = evalSize(p.size, scalars);
      if (want != null && want !== data[p.name].length)
        return { error: c.name + ': array ' + p.name + ' has ' + data[p.name].length + ' values, but its size ' + p.size + ' is ' + want + ' for these scalars' };
    }
    tests.push({ name: c.name, scalars, data });
  }
  return { tests };
}

// ---------------------------------------------------------------- console shell
function buildConsole(A) {
  const tabs = {};
  const mk = (id) => (tabs[id] = h('button', { class: 'con-tab', role: 'tab', onclick: () => { setConsoleCollapsed(A, false); showConsoleTab(A, id); } }, APP.consoleTabs[id]));
  const toggle = h('button', { class: 'con-toggle btn small', title: 'Collapse / expand the console', 'aria-label': 'Collapse or expand the console',
    onclick: () => setConsoleCollapsed(A, !A.root.classList.contains('con-collapsed')) }, '▼');
  const body = h('div', { class: 'console-body' });
  const root = h('div', { class: 'console' }, h('div', { class: 'con-bar', role: 'tablist' }, mk('testcase'), mk('result'), h('span', { class: 'spacer' }), toggle), body);
  A.con = { root, body, tabs, toggle, active: 'testcase' };
  return root;
}

function setConsoleCollapsed(A, collapsed) {
  A.root.classList.toggle('con-collapsed', collapsed);
  A.con.toggle.textContent = collapsed ? '▲' : '▼';
  lsSet('ar.console', collapsed ? '0' : '1');
  if (A.editor) setTimeout(() => A.editor.refresh(), 0);
}

function showConsoleTab(A, id) {
  A.con.active = id;
  for (const [k, el] of Object.entries(A.con.tabs)) { el.classList.toggle('active', k === id); el.setAttribute('aria-selected', k === id ? 'true' : 'false'); }
  if (id === 'testcase') renderTestcaseTab(A); else renderResultTab(A);
}

// ---------------------------------------------------------------- Testcase tab
function renderTestcaseTab(A) {
  const body = A.con.body, d = A.data;
  if (d.kind !== 'kernel') { body.replaceChildren(readOnlyExamples(A)); return; }
  if (!A.cases.length) { body.replaceChildren(h('p', { class: 'muted pad', text: 'This problem has no example cases.' })); return; }
  const c = A.cases[A.sel];
  const pills = h('div', { class: 'case-pills' },
    A.cases.map((k, i) => h('span', { class: 'case-pill' + (i === A.sel ? ' active' : '') + (caseEdited(k) ? ' edited' : '') },
      h('button', { class: 'cp-main', onclick: () => { A.sel = i; renderTestcaseTab(A); } }, k.name.replace(/\s*\(.*$/, '') || 'Case ' + (i + 1)),
      k.custom ? h('button', { class: 'cp-x', title: 'Remove this case', 'aria-label': 'Remove ' + k.name, onclick: () => { A.cases.splice(i, 1); A.sel = Math.min(A.sel, A.cases.length - 1); renderTestcaseTab(A); } }, '×') : null)),
    A.cases.length < MAX_CASES ? h('button', { class: 'case-add', title: 'Add a custom case (cloned from this one)', 'aria-label': 'Add a custom case', onclick: () => {
      const n = A.cases.filter(k => k.custom).length + 1;
      const k = { ...c, name: 'Custom ' + n, custom: true, scalars: { ...c.scalars }, arrays: { ...c.arrays }, expect: {} };
      A.cases.push(k); A.sel = A.cases.length - 1; renderTestcaseTab(A);
    } }, '+') : null,
    h('span', { class: 'spacer' }),
    caseEdited(c) || A.cases.some(caseEdited) ? h('button', { class: 'btn small', onclick: () => { initCases(A); renderTestcaseTab(A); } }, 'Reset cases') : null);

  const form = h('div', { class: 'case-form' });
  const scalarNames = d.params.filter(p => p.role === 'scalar' && p.name in c.scalars);
  if (scalarNames.length) {
    form.append(h('div', { class: 'case-scalars' }, scalarNames.map(p => h('label', { class: 'case-field' },
      h('span', { class: 'cf-name mono', text: p.name + ' =' }),
      h('input', { type: 'text', inputmode: 'decimal', value: c.scalars[p.name], 'aria-label': p.name, spellcheck: 'false', oninput: e => { c.scalars[p.name] = e.target.value; markEdited(); } })))));
  }
  for (const p of d.params.filter(p => (p.role === 'in' || p.role === 'inout') && p.name in c.arrays)) {
    form.append(h('label', { class: 'case-field block' },
      h('span', { class: 'cf-name mono', text: p.name + ' =' }), h('span', { class: 'cf-hint muted small', text: ' ' + p.type + ' array, ' + p.size + ' values' }),
      h('textarea', { class: 'case-array mono', rows: 2, spellcheck: 'false', 'aria-label': p.name, oninput: e => { c.arrays[p.name] = e.target.value; markEdited(); } }, c.arrays[p.name])));
  }
  const exp = Object.entries(c.expect || {});
  if (!caseEdited(c) && exp.length) {
    form.append(h('div', { class: 'case-expect' }, h('div', { class: 'cap', text: 'expected output (from the example)' }),
      exp.map(([k, v]) => h('div', { class: 'ex-line' }, h('span', { class: 'ex-name', text: k + ' = ' }), h('span', { class: 'ex-val', text: fmtArray(v, null, 40) })))));
  } else {
    form.append(h('div', { class: 'muted small', text: 'Edited and custom cases are checked against the CPU reference; Run uses every case listed above. Arrays are JSON lists (flat, row-major).' }));
  }
  if (A.caseError) form.append(h('div', { class: 'banner banner-err', text: A.caseError }));
  function markEdited() { pills.querySelectorAll('.case-pill')[A.sel].classList.toggle('edited', caseEdited(c)); }
  body.replaceChildren(pills, form);
}

function readOnlyExamples(A) {
  const ex = A.data.examples || [];
  if (!ex.length) return h('p', { class: 'muted pad', text: 'The example operation sequence is in the problem description.' });
  return h('div', { class: 'case-form' }, h('div', { class: 'muted small', text: 'Example operation sequences (read-only; custom input is available for Kernel problems only).' }),
    ex.map(e => h('details', { class: 'test', open: true }, h('summary', {}, e.name || 'Example'), h('pre', { class: 'log' }, e.ops ? e.ops.map((o, i) => (i + 1) + '. ' + o).join('\n') : JSON.stringify(e, null, 1)))));
}

// ---------------------------------------------------------------- Test Result tab
function renderResultTab(A) {
  const r = A.result, body = A.con.body;
  if (!r) { renderArenaEmpty(body, A.lang); return; }
  if (r.state === 'running') { renderArenaRunning(body, r.mode, A.lang); return; }
  if (r.state === 'error') { renderArenaError(body, r.message); return; }
  renderArenaResult(body, r.res, { jump: line => A.editor.jumpTo(line), extras: r.extras });
  if (r.res.verdict === 'Compile Error') for (const dg of ((r.res.compile && r.res.compile.diagnostics) || [])) A.editor.markLine(dg.line, dg.severity, dg.message);
  else markSanitizerLines(A, r.res);
}

function markSanitizerLines(A, res) {
  const seen = new Set();
  for (const s of (res.sanitizer || [])) {
    if (s.clean || !s.report) continue;
    const re = /your_code\.cu[:(](\d+)/g;
    let m;
    while ((m = re.exec(s.report)) && seen.size < 4) {
      if (seen.has(m[1])) continue;
      seen.add(m[1]);
      A.editor.markLine(+m[1], 'error', s.tool + ': ' + (s.summary || 'problem found here'));
    }
  }
}

// ---------------------------------------------------------------- run / submit
function setArenaRunUI(A, mode, running) {
  const blocked = !!runBlock(A.lang);
  const tri = A.lang === 'triton';
  A.runBtn.disabled = running || blocked; A.submitBtn.disabled = running || blocked;
  A.runBtn.title = runTitle(A.lang, "Run the testcases (Ctrl/Cmd+')");
  A.submitBtn.title = runTitle(A.lang, tri ? 'Submit: all tests and the benchmark (Ctrl/Cmd+Enter)'
                                           : 'Submit: all tests, sanitizers, benchmark (Ctrl/Cmd+Enter)');
  if (A.guardEl) refreshGuard(A.guardEl, A.lang);
  A.runBtn.replaceChildren(running && mode === 'run' ? h('span', { class: 'spinner small' }) : '▶ ', running && mode === 'run' ? ' Running…' : 'Run');
  if (running && mode === 'submit') A.submitBtn.replaceChildren(h('span', { class: 'spinner small' }), ' Judging…');
  else A.submitBtn.replaceChildren('Submit');
}

async function chartExtras(A, res) {
  const out = { alts: [], earlier: [] };
  const [subs, ed] = await Promise.all([
    api('/api/arena/problem/' + A.slug + '/submissions').catch(() => null),
    A.loadEditorial().catch(() => null)]);
  const myId = res.submission && res.submission.id;
  if (subs) out.earlier = subs.submissions.filter(s => s.verdict === 'Accepted' && s.runtime_ms != null && s.id !== myId).map(s => ({ id: s.id, ms: s.runtime_ms }));
  if (ed) for (const [f, t] of Object.entries(ed.timings || {})) {
    if (/^(naive|solution)/.test(f) || !t.ms) continue;
    out.alts.push({ label: (ed.titles[f] || f).replace(/^Alternative:\s*/, 'alt ').slice(0, 22), ms: t.ms });
  }
  return out;
}

async function arenaExecute(A, mode) {
  if (state.running || runBlock(A.lang)) return;
  const body = { lang: A.lang, code: A.editor.getValue() };
  if (mode === 'run' && A.data.kind === 'kernel') {
    const c = collectCustom(A);
    if (c.error) { A.caseError = c.error; setConsoleCollapsed(A, false); showConsoleTab(A, 'testcase'); return; }
    if (c.tests) body.custom_tests = c.tests;
  }
  A.caseError = null;
  state.running = true;
  setArenaRunUI(A, mode, true);
  A.editor.clearMarks();
  clearTimeout(A.saveTimer);
  A.result = { state: 'running', mode };
  setConsoleCollapsed(A, false);
  showConsoleTab(A, 'result');
  try {
    const res = await post('/api/arena/problem/' + A.slug + '/' + mode, body);   // the server saves the code too
    if (A.editor.getValue() === body.code) { A.dirty = false; setArenaStatus(A, 'saved'); }
    let extras = null;
    if (mode === 'submit') {
      let curPL = A.data.progress_languages || (A.data.progress && A.data.progress.languages) || {};
      if (!Object.keys(curPL).length && A.data.progress && A.data.progress.status === 'solved') curPL = { cuda: { status: 'solved' } };
      const prev = curPL[A.lang] || {};
      const nextStatus = res.verdict === 'Accepted' ? 'solved' : (prev.status === 'solved' ? 'solved' : 'attempted');
      A.data.progress_languages = { ...curPL,
        [A.lang]: { ...prev, status: nextStatus } };
      const langData = (A.data.languages || []).find(l => l.id === A.lang);
      if (langData) langData.solved = nextStatus === 'solved';
      const mapped = (A.langs || []).find(l => l.id === A.lang);
      if (mapped) mapped.solved = nextStatus === 'solved';
      A.refreshLangOptions();
      const anySolved = Object.values(A.data.progress_languages).some(x => x.status === 'solved');
      A.data.progress = { ...(A.data.progress || {}), status: anySolved ? 'solved' : 'attempted',
                          languages: A.data.progress_languages };
      arena.problems = null;           // list/landing reload their statuses next time
      updateStatus(A);
      if (res.verdict === 'Accepted') extras = await chartExtras(A, res);
      if (A.renderSubmissions) A.renderSubmissions();
    }
    A.result = { state: 'done', mode, res, extras };
  } catch (e) {
    A.result = { state: 'error', mode, message: e.message };
  } finally {
    state.running = false;
    if (state.current === A) { setArenaRunUI(A, mode, false); showConsoleTab(A, 'result'); }
  }
}
