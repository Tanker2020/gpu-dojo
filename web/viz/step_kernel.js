'use strict';
// step-kernel: code and data side by side. Each step highlights a line and shows the values it changes.
// Spec: { type, title, code: "..." | { cuda: "...", triton: "..." }, state: { name: value | [..] | [[..],[..]] },
//         steps: [{ line: 3 | { cuda: 3 }, who?: "all threads", note: "...", set?: { "tile[2]": 5, "acc": 0 }, read?: ["a[2]"] }] }
// Names in `set`/`read` are `name` or `name[i]` or `name[i][j]`. Unset cells show "?". Notes may use {thread}, {barrier}, {block}.
vizRegister('step-kernel', (spec, ctx) => {
  const lang = ctx.lang;
  const code = typeof spec.code === 'object' ? (spec.code[lang] || spec.code.cuda || Object.values(spec.code)[0]) : spec.code;
  if (typeof code !== 'string' || !Array.isArray(spec.steps) || !spec.steps.length) throw new Error('step-kernel needs "code" and a non-empty "steps" list.');
  if (!spec.state || typeof spec.state !== 'object') throw new Error('step-kernel needs a "state" object.');
  const lines = code.replace(/\n$/, '').split('\n');
  const lineOf = s => (typeof s.line === 'object' && s.line !== null ? s.line[lang] : s.line);
  for (const s of spec.steps) {
    const ln = lineOf(s);
    if (ln != null && !(Number.isInteger(ln) && ln >= 1 && ln <= lines.length)) throw new Error('A step points at line ' + ln + ' but the code has ' + lines.length + ' lines.');
  }
  const parsePath = name => {
    const m = /^([A-Za-z_]\w*)((?:\[\d+\])*)$/.exec(name);
    if (!m) throw new Error('Bad name "' + name + '" in set/read.');
    return [m[1], (m[2].match(/\d+/g) || []).map(Number)];
  };
  const clone = v => JSON.parse(JSON.stringify(v));
  const setAt = (state, name, val) => {
    const [base, idx] = parsePath(name);
    if (!(base in state)) throw new Error('"' + name + '" is not in "state".');
    if (!idx.length) { state[base] = val; return; }
    let cur = state[base];
    for (let k = 0; k < idx.length - 1; k++) cur = cur[idx[k]];
    if (!Array.isArray(cur) || idx[idx.length - 1] >= cur.length) throw new Error('"' + name + '" is outside its array.');
    cur[idx[idx.length - 1]] = val;
  };
  // pre-compute the state after each step (and check names) so Back is exact
  const states = [clone(spec.state)], changed = [[]];
  for (const s of spec.steps) {
    const st = clone(states[states.length - 1]);
    const ch = [];
    for (const [k, v] of Object.entries(s.set || {})) { setAt(st, k, v); ch.push(k); }
    for (const r of s.read || []) parsePath(r);
    states.push(st); changed.push(ch);
  }

  const codeEl = h('div', { class: 'sk-code', role: 'group', 'aria-label': 'Code' });
  const lineEls = lines.map((ln, k) => {
    const row = h('div', { class: 'sk-line' }, h('span', { class: 'sk-no', text: String(k + 1) }),
      h('span', { class: 'sk-src', html: (typeof highlightCode === 'function' ? highlightCode(ln, lang) : esc(ln)) || '&nbsp;' }));
    codeEl.append(row); return row;
  });
  const stateEl = h('div', { class: 'sk-state', role: 'group', 'aria-label': 'Values' });
  const whoEl = h('div', { class: 'sk-who' });
  const body = h('div', { class: 'viz-body sk-body' }, codeEl, h('div', { class: 'sk-right' }, whoEl, stateEl));
  const frame = vizFrame(spec, body, { hint: 'Keys: Left and Right arrows step, Space plays, Home restarts.' });

  const cellText = v => (v === null || v === undefined ? '?' : String(v));
  function render(i) {
    const st = states[i], ch = new Set(changed[i]);
    const step = i > 0 ? spec.steps[i - 1] : null;
    const reads = new Set(step && step.read || []);
    lineEls.forEach(r => r.classList.remove('sk-cur'));
    const ln = step ? lineOf(step) : null;
    if (ln != null) { lineEls[ln - 1].classList.add('sk-cur'); lineEls[ln - 1].setAttribute('aria-current', 'step'); }
    lineEls.forEach((r, k) => { if (k + 1 !== ln) r.removeAttribute('aria-current'); });
    whoEl.textContent = step && step.who ? 'Running: ' + vizL(step.who, lang) : (i === 0 ? 'Before the first step' : '');
    const mk = (name, val, path) => {
      const full = name + path.map(p => '[' + p + ']').join('');
      const isCh = ch.has(full), isRd = reads.has(full);
      return h('div', { class: 'sk-cell' + (val === null || val === undefined ? ' vz-unset' : '') + (isCh ? ' vz-changed' : '') + (isRd ? ' vz-read' : ''), 'data-name': full,
        title: full + ' = ' + cellText(val) }, h('span', { class: 'sk-idx', text: path.length ? String(path[path.length - 1]) : '' }), h('span', { class: 'sk-val', text: cellText(val) }));
    };
    stateEl.replaceChildren(...Object.entries(st).map(([name, val]) => {
      let content;
      if (Array.isArray(val) && val.length && Array.isArray(val[0])) content = h('div', { class: 'sk-2d' }, val.map((row, r) => h('div', { class: 'sk-row' }, row.map((v, c) => mk(name, v, [r, c])))));
      else if (Array.isArray(val)) content = h('div', { class: 'sk-row' }, val.map((v, k) => mk(name, v, [k])));
      else content = h('div', { class: 'sk-row' }, mk(name, val, []));
      return h('div', { class: 'sk-var' }, h('div', { class: 'sk-name', text: name }), content);
    }));
  }
  const describe = i => {
    if (i === 0) return 'Start: nothing has run yet. Press Step to run the first line.';
    const s = spec.steps[i - 1], ch = changed[i];
    const ln = lineOf(s);
    return 'Step ' + i + ' of ' + spec.steps.length + (ln ? ', line ' + ln : '') + (s.who ? ' (' + vizL(s.who, lang) + ')' : '') + ': ' + vizL(s.note || '', lang) +
      (ch.length ? ' Changed: ' + ch.map(k => k + ' = ' + cellText(vizEvalPath(spec.steps[i - 1].set[k]))).join(', ') + '.' : '');
  };
  const vizEvalPath = v => v;
  vizPlayer(frame, { steps: spec.steps.length, onChange: render, text: describe });
  return frame;
});
