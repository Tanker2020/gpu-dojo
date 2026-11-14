'use strict';
// Left-panel content of the problem page: Description, Editorial, Solutions, Submissions.
// `A` is the problem-page object from arena_problem.js: { slug, data, setCode(code, lang), loadEditorial(), ... }.

// ---------------------------------------------------------------- Description
function buildDescription(A) {
  const d = A.data;
  const root = h('div', { class: 'ar-desc' });
  const learn = (d.learn || []).map(l => h('a', { href: '#/puzzles/' + l.id, text: puzzleLabel(l.id, l.title) }));
  const topics = h('details', { class: 'topics' }, h('summary', { text: 'Topics' }),
    h('div', { class: 'tags' }, (d.tags || []).map(t => h('span', { class: 'tag', text: tagName(t) }))));
  A.statusEl = h('span', { class: 'ar-status' });
  root.append(
    h('h1', { class: 'ar-title', text: problemLabel(d) }),
    h('div', { class: 'ar-meta' }, diffPill(d.difficulty), kindBadge(d.kind), A.statusEl),
    topics,
    learn.length ? h('div', { class: 'learn-first' }, h('span', { class: 'muted', text: 'Learn first: ' }), learn.flatMap((a, i) => i ? [h('span', { class: 'muted', text: '  ·  ' }), a] : [a])) : null);
  if (d.kind !== 'kernel') {
    const k = APP.kinds[d.kind] || { name: d.kind, short: '' };
    root.append(h('div', { class: 'kind-note ' + d.kind }, h('strong', { text: k.name + ' problem. ' }), k.short));
  }
  updateStatus(A);

  const desc = d.description || '';
  const cut = desc.search(/^## Constraints/m);
  const article = h('article', { class: 'lesson' });
  const part = md => h('div', { class: 'md-part', html: renderMarkdown(md) });
  if (d.kind === 'kernel' && (d.examples || []).length) {
    article.append(part(cut >= 0 ? desc.slice(0, cut) : desc), examplesBlock(d), cut >= 0 ? part(desc.slice(cut)) : null);
  } else {
    article.append(part(desc));   // program/design descriptions carry their own "## Example" (an op sequence)
  }
  bindAnchorScroll(article);
  const reqH2 = [...article.querySelectorAll('h2, h3')].find(e => /^implementation requirements$/i.test(e.textContent.trim()));
  if (reqH2) {
    const original = [];
    for (let n = reqH2.nextElementSibling; n && !/^H[23]$/.test(n.tagName); n = n.nextElementSibling) original.push(n);
    let triBox = null, showingTriton = false;
    A.updateRequirements = () => {
      if (A.lang === 'triton' && d.requirements && d.requirements.triton) {
        if (!showingTriton) { original.forEach(n => n.remove()); showingTriton = true; }
        if (triBox) triBox.remove();
        triBox = h('div', { class: 'ar-req', html: renderMarkdown(d.requirements.triton) });
        reqH2.after(triBox);
      } else {
        if (triBox) { triBox.remove(); triBox = null; }
        if (showingTriton) {
          let ref = reqH2;
          for (const n of original) { n.remove(); ref.after(n); ref = n; }
          showingTriton = false;
        }
      }
    };
    if (A.lang === 'triton') A.updateRequirements();
  }
  root.append(article);

  if ((d.hints || []).length) {
    root.append(h('section', { class: 'ar-hints' }, h('h2', { text: 'Hints' }),
      d.hints.map((t, i) => h('details', { class: 'hint' }, h('summary', { text: 'Hint ' + (i + 1) }), h('div', { class: 'hint-body', html: renderInline(t) })))));
  }
  if ((d.similar || []).length) {
    root.append(h('section', { class: 'ar-similar' }, h('h2', { text: 'Similar problems' }),
      h('ul', { class: 'plain' }, d.similar.map(s => h('li', {}, h('a', { href: '#/arena/' + s.slug, text: problemLabel(s) }), ' ', diffPill(s.difficulty))))));
  }
  return root;
}

function updateStatus(A) {
  if (!A.statusEl) return;
  const st = (A.data.progress && A.data.progress.status) || 'todo';
  A.statusEl.replaceChildren(statusIcon(st), ' ', (APP.statuses && APP.statuses[st]) || st);
  A.statusEl.className = 'ar-status ' + st;
}

function examplesBlock(d) {
  const wrap = h('section', { class: 'ar-examples' });
  d.examples.forEach((ex, i) => {
    const env = ex.scalars || {};
    const line = (p, vals) => {
      const shape = p.shape ? p.shape.map(e => evalSize(e, env)) : null;
      return h('div', { class: 'ex-line' }, h('span', { class: 'ex-name', text: p.name + ' = ' }),
        h('span', { class: 'ex-val', text: Array.isArray(vals) ? fmtArray(vals, shape && shape.every(x => x != null) ? shape : null) : fmtNum(vals) }));
    };
    const ins = [], outs = [];
    for (const p of d.params) {
      if (p.role === 'scalar') { if (p.name in env) ins.push(line(p, env[p.name])); }
      else {
        if ((p.role === 'in' || p.role === 'inout') && ex.data && p.name in ex.data) ins.push(line(p, ex.data[p.name]));
        if ((p.role === 'out' || p.role === 'inout') && ex.expect && p.name in ex.expect) outs.push(line(p, ex.expect[p.name]));
      }
    }
    wrap.append(h('div', { class: 'ar-ex' },
      h('div', { class: 'ar-ex-title', text: 'Example ' + (i + 1) + (ex.name && !/^Example \d+$/.test(ex.name) ? ' · ' + ex.name.replace(/^Example \d+\s*/, '') : '') }),
      h('div', { class: 'ex-box' }, h('div', { class: 'ex-sec', text: 'Input' }), ins, h('div', { class: 'ex-sec', text: 'Output' }), outs)));
  });
  return wrap;
}

// ---------------------------------------------------------------- spoiler gate (Editorial + Solutions)
function spoilerGate(A, what, build) {
  const host = h('div', { class: 'spoiler-host' });
  const key = 'ar.spoiler.' + A.slug;
  const show = async () => {
    host.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
    try { host.replaceChildren(await build()); }
    catch (e) { host.replaceChildren(h('div', { class: 'banner banner-err', text: 'Could not load the ' + what + ': ' + e.message })); }
  };
  if (lsGet(key, '0') === '1') { show(); return host; }
  host.append(h('div', { class: 'spoiler-gate' },
    h('p', {}, 'This walks through the solution. Show ' + what + '?'),
    h('button', { class: 'btn primary', onclick: () => { lsSet(key, '1'); show(); } }, 'Show ' + what)));
  return host;
}

// ---------------------------------------------------------------- Editorial
function buildEditorial(A) {
  return spoilerGate(A, 'editorial', async () => {
    const ed = await A.loadEditorial();
    const article = h('article', { class: 'lesson', html: renderMarkdown(ed.editorial) });
    const notes = ed.triton_notes;
    if (ed.language === 'triton' && notes && (notes.reason || notes.note)) {
      article.prepend(h('section', { class: 'triton-notes' },
        h('h2', { text: 'Triton notes' }),
        notes.reason ? h('p', { text: notes.reason }) : null,
        notes.note ? h('p', { text: notes.note }) : null));
    }
    bindAnchorScroll(article);
    hydrateExplorers(article);
    article.querySelectorAll('.md-include').forEach(el => el.replaceWith(includeCard(A, ed, el.getAttribute('data-file'))));
    article.querySelectorAll('.md-perf-table').forEach(el => el.replaceWith(perfTableCard(A, ed)));
    return article;
  });
}

function timingLine(t) {
  if (!t) return null;
  const bits = [fmtMs(t.ms)];
  const b = t.benches && t.benches.length === 1 ? t.benches[0] : null;
  if (b && b.gbps != null) bits.push(b.gbps.toFixed(0) + ' GB/s'); else if (b && b.gflops != null) bits.push(b.gflops.toFixed(0) + ' GFLOP/s');
  return h('span', { class: 'timing' }, h('span', { class: 'mono', text: bits.join(' · ') }), ' ', tierBadge(t.tier));
}

function codeCard(A, ed, base, opts) {
  const code = ed.approaches[base];
  const copy = inlineConfirm({ label: 'Copy into editor', prompt: 'This overwrites your code.', yes: 'Yes, overwrite', onYes: () => A.copyCode(code, ed.language) });
  return h('div', { class: 'code-card' },
    h('div', { class: 'cc-head' },
      h('span', { class: 'cc-title', text: (opts && opts.heading) || ed.titles[base] || base }), h('span', { class: 'cc-file mono muted', text: base }),
      h('span', { class: 'spacer' }), timingLine(ed.timings[base]), copy),
    h('pre', { class: 'code' }, h('code', { html: highlightCode(code, A.lang) })));
}

function includeCard(A, ed, path) {
  const base = String(path).split('/').pop();
  if (!(base in ed.approaches)) return h('div', { class: 'banner banner-err', text: 'Editorial references a missing file: ' + path });
  return codeCard(A, ed, base);
}

const TIMING_ORDER = f => f.startsWith('naive') ? 0 : f.startsWith('solution') ? 1 : 2;
function perfTableCard(A, ed) {
  const holder = h('div', { class: 'perf-card' });
  const draw = () => {
    const rows = Object.keys(ed.timings || {}).sort((a, b) => TIMING_ORDER(a) - TIMING_ORDER(b) || a.localeCompare(b));
    const btn = h('button', { class: 'btn small', onclick: async () => {
      btn.disabled = true; btn.replaceChildren(h('span', { class: 'spinner small' }), ' Measuring…');
      try { const r = await post('/api/arena/problem/' + A.slug + '/benchmark', { lang: A.lang }); ed.timings = r.timings; ed.device = r.device || ed.device; draw(); }
      catch (e) { btn.disabled = false; btn.textContent = 'Measure on my GPU'; holder.append(h('div', { class: 'banner banner-err', text: 'Benchmark failed: ' + e.message })); }
    } }, rows.length ? 'Re-measure on my GPU' : 'Measure on my GPU');
    if (!rows.length) { holder.replaceChildren(h('p', { class: 'muted', text: 'No measurements for this GPU yet. This compiles and times every approach (about a minute).' }), btn); return; }
    holder.replaceChildren(
      h('div', { class: 'table-wrap' }, h('table', { class: 'perf' },
        h('thead', {}, h('tr', {}, ['Approach', 'Runtime', 'Throughput', 'vs reference', 'Tier'].map(x => h('th', { text: x })))),
        h('tbody', {}, rows.map(f => {
          const t = ed.timings[f], b = t.benches && t.benches.length === 1 ? t.benches[0] : null;
          return h('tr', {}, h('td', { text: ed.titles[f] || f }), h('td', { class: 'mono', text: fmtMs(t.ms) }),
            h('td', { class: 'mono', text: b ? (b.gbps != null ? b.gbps.toFixed(1) + ' GB/s' : b.gflops != null ? b.gflops.toFixed(1) + ' GFLOP/s' : '–') : '–' }),
            h('td', { class: 'mono', text: t.ratio_ref != null ? t.ratio_ref.toFixed(2) + '×' : '–' }), h('td', {}, tierBadge(t.tier) || '–'));
        })))),
      h('div', { class: 'perf-foot' }, h('span', { class: 'muted small', text: 'Measured on ' + (ed.device || 'this GPU') + '. "vs reference" is runtime divided by the reference solution\'s runtime.' }), ' ', btn));
  };
  draw();
  return holder;
}

// ---------------------------------------------------------------- Solutions
function buildSolutions(A) {
  return spoilerGate(A, 'solutions', async () => {
    const ed = await A.loadEditorial();
    const files = Object.keys(ed.approaches).sort((a, b) => TIMING_ORDER(a) - TIMING_ORDER(b) || a.localeCompare(b));
    return h('div', { class: 'ar-solutions' },
      h('p', { class: 'muted', text: 'Every approach below is verified: it passes all tests on this machine.' }),
      perfTableCard(A, ed),
      files.map(f => codeCard(A, ed, f)));
  });
}

// ---------------------------------------------------------------- Submissions
function buildSubmissions(A) {
  const root = h('div', { class: 'ar-subs' });
  A.renderSubmissions = async () => {
    let list;
    try { list = (await api('/api/arena/problem/' + A.slug + '/submissions')).submissions; }
    catch (e) { root.replaceChildren(h('div', { class: 'banner banner-err', text: 'Could not load submissions: ' + e.message })); return; }
    A.submissions = list;
    if (!list.length) { root.replaceChildren(h('p', { class: 'muted pad', text: 'No submissions yet. Press Submit to run every test, the sanitizers and the benchmark.' })); return; }
    const langName = id => ((A.data.languages.find(l => l.id === id) || {}).name) || id;
    const tbody = h('tbody');
    for (const s of list) {
      const detail = h('tr', { class: 'sub-detail', hidden: true }, h('td', { colspan: 7 }));
      const row = h('tr', { class: 'sub-row', tabindex: '0', title: 'Show the code' },
        h('td', { class: 'mono muted', text: '#' + s.id }),
        h('td', {}, h('span', { class: 'verdict-text ' + verdictClass(s.verdict), text: verdictName(s.verdict) })),
        h('td', { class: 'mono', text: s.total ? s.passed + '/' + s.total : '–' }),
        h('td', { class: 'mono', text: s.runtime_ms != null ? fmtMs(s.runtime_ms) : '–' }),
        h('td', {}, tierBadge(s.tier) || ''),
        h('td', { text: langName(s.language) }),
        h('td', { class: 'muted', title: new Date(s.time * 1000).toLocaleString(), text: relTime(s.time) }));
      const toggle = async () => {
        if (!detail.hidden) { detail.hidden = true; return; }
        detail.hidden = false;
        const cell = detail.firstChild;
        if (cell.childNodes.length) return;
        cell.append(h('span', { class: 'muted', text: 'Loading…' }));
        try {
          const full = await api('/api/arena/problem/' + A.slug + '/submission/' + s.id);
          cell.replaceChildren(h('div', { class: 'detail-box' },
            h('div', { class: 'sub-actions' }, h('span', { class: 'muted small', text: 'Read-only' }),
              inlineConfirm({ label: 'Load into editor', prompt: 'This overwrites your code.', yes: 'Yes, overwrite', onYes: () => A.copyCode(full.code, full.language) })),
            h('pre', { class: 'code solution' }, h('code', { html: highlightCode(full.code, full.language) }))));
        } catch (e) { cell.replaceChildren(h('span', { class: 'banner banner-err', text: e.message })); }
      };
      row.addEventListener('click', toggle);
      row.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
      tbody.append(row, detail);
    }
    root.replaceChildren(h('div', { class: 'table-wrap' }, h('table', { class: 'subs-table' },
      h('thead', {}, h('tr', {}, ['#', 'Verdict', 'Passed', 'Runtime', 'Tier', 'Language', 'Submitted'].map(x => h('th', { text: x })))), tbody)));
  };
  A.renderSubmissions();
  return root;
}
