'use strict';
// Visual kit core: the ```viz block registry, a tiny expression evaluator, per-language labels, the player controls
// (play / pause / step / back / reset) and the frame every component sits in.
// A lesson author writes only JSON:   ```viz  {"type": "thread-grid", "threads": 32, "blockSize": 8}  ```
// A component is  vizRegister(type, (spec, ctx) => ({ body: Element, controls?: Element, caption?: Element|string }))
// ctx = { lang: 'cuda'|'triton'|'metal', data: <measurements of the lesson>, root: Element }.
// Any error while building a component is shown in its place; the rest of the lesson keeps working.

const VIZ = { types: {}, uid: 0 };
function vizRegister(type, build) { VIZ.types[type] = build; }

// ---------------------------------------------------------------- neutral labels per language
const VIZ_LABELS = {
  cuda: { thread: 'threadIdx.x', block: 'blockIdx.x', blockSize: 'blockDim.x', barrier: '__syncthreads()', shared: '__shared__ memory',
          group: 'block', unit: 'thread', globalIndex: 'blockIdx.x * blockDim.x + threadIdx.x' },
  triton: { thread: 'tl.arange(0, BLOCK)', block: 'tl.program_id(0)', blockSize: 'BLOCK', barrier: '(Triton has no barrier call: one program does the whole step)',
            shared: 'on-chip block memory', group: 'program', unit: 'lane', globalIndex: 'tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)' },
  metal: { thread: 'thread_position_in_threadgroup', block: 'threadgroup_position_in_grid', blockSize: 'threads_per_threadgroup',
           barrier: 'threadgroup_barrier(mem_flags::mem_threadgroup)', shared: 'threadgroup memory', group: 'threadgroup', unit: 'thread',
           globalIndex: 'thread_position_in_grid' },
};
/** Replace {thread} {block} {blockSize} {barrier} {shared} {group} {unit} {globalIndex} in a string with the language's names. */
function vizL(str, lang) {
  const L = VIZ_LABELS[lang] || VIZ_LABELS.cuda;
  return String(str).replace(/\{(\w+)\}/g, (m, k) => (k in L ? L[k] : m));
}

// ---------------------------------------------------------------- expression evaluator (integers and booleans; no eval)
// Grammar: || && == != < <= > >= + - * / % unary - and !, parentheses, numbers, identifiers (letters, digits, _ and dots).
// `lookup(name)` returns a number, boolean, null (unset) or undefined (unknown name: error).
function vizEval(src, lookup) {
  const toks = [];
  const re = /\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][\w.]*)|(\|\||&&|==|!=|<=|>=|[-+*/%<>!()]))/y;
  let pos = 0;
  src = String(src);
  while (pos < src.length) {
    re.lastIndex = pos;
    const m = re.exec(src);
    if (!m) { if (/^\s*$/.test(src.slice(pos))) break; throw new Error('cannot read "' + src.slice(pos, pos + 12) + '" in expression "' + src + '"'); }
    toks.push(m[1] !== undefined ? { n: parseFloat(m[1]) } : m[2] !== undefined ? { id: m[2] } : { op: m[3] });
    pos = re.lastIndex;
  }
  let k = 0;
  const peek = () => toks[k], isOp = (o) => toks[k] && toks[k].op === o;
  const num = (v) => (v === null || v === undefined ? NaN : typeof v === 'boolean' ? (v ? 1 : 0) : v);
  const bin = (sub, ops) => () => {
    let v = sub();
    while (toks[k] && ops.includes(toks[k].op)) { const op = toks[k++].op; v = apply(op, v, sub()); }
    return v;
  };
  function apply(op, a, b) {
    switch (op) {
      case '||': return !!num(a) || !!num(b);
      case '&&': return !!num(a) && !!num(b);
      case '==': return a === b || num(a) === num(b);
      case '!=': return !(a === b || num(a) === num(b));
      case '<': return num(a) < num(b);
      case '<=': return num(a) <= num(b);
      case '>': return num(a) > num(b);
      case '>=': return num(a) >= num(b);
      case '+': return num(a) + num(b);
      case '-': return num(a) - num(b);
      case '*': return num(a) * num(b);
      case '/': { const x = num(a), y = num(b); return Number.isInteger(x) && Number.isInteger(y) && y !== 0 ? Math.trunc(x / y) : x / y; }
      case '%': return num(a) % num(b);
    }
    throw new Error('bad operator ' + op);
  }
  function unary() {
    if (isOp('-')) { k++; return -num(unary()); }
    if (isOp('!')) { k++; return !num(unary()); }
    const t = peek();
    if (!t) throw new Error('expression "' + src + '" ends too early');
    k++;
    if (t.n !== undefined) return t.n;
    if (t.id !== undefined) {
      const v = lookup(t.id);
      if (v === undefined) throw new Error('unknown name "' + t.id + '" in "' + src + '"');
      return v;
    }
    if (t.op === '(') { const v = or(); if (!isOp(')')) throw new Error('missing ) in "' + src + '"'); k++; return v; }
    throw new Error('unexpected "' + t.op + '" in "' + src + '"');
  }
  const mul = bin(unary, ['*', '/', '%']), add = bin(mul, ['+', '-']), cmp = bin(add, ['<', '<=', '>', '>=']),
        eq = bin(cmp, ['==', '!=']), and = bin(eq, ['&&']), or = bin(and, ['||']);
  const v = or();
  if (k < toks.length) throw new Error('unexpected "' + (toks[k].op || toks[k].id || toks[k].n) + '" in "' + src + '"');
  return v;
}

// ---------------------------------------------------------------- small helpers
const vizReduced = () => !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
const vizFmt = (v, digits) => {
  if (v === null || v === undefined) return '?';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toFixed(digits == null ? 2 : digits));
  return String(v);
};
/** Resolve "a.b.c" in the lesson data. Arrays of objects are searched by their `key` field, so "times.series.naive.value" works. */
function vizPath(obj, path) {
  let cur = obj;
  for (const part of String(path).split('.')) {
    if (cur == null) return undefined;
    if (Array.isArray(cur)) cur = cur.find(x => x && (x.key === part || x.n === +part)) || cur[+part];
    else cur = cur[part];
  }
  return cur;
}

// ---------------------------------------------------------------- the frame around every component
/** Build the common frame.  opts: { badge (e.g. 'Simulated'), hint, caption }. frame.slots.controls / .status receive the player. */
function vizFrame(spec, body, opts) {
  opts = opts || {};
  const id = 'viz' + (++VIZ.uid);
  const frame = h('figure', { class: 'viz-box viz-' + spec.type, role: 'group', 'aria-label': (spec.title || spec.type) + ' (interactive)', id });
  if (spec.title) frame.append(h('div', { class: 'viz-title', text: spec.title }));
  // A title may hold {name} placeholders (for example {rows} x {cols}). A component that has sliders calls frame.setTitleVars({...}) on every
  // redraw, so the title stays true whatever the sliders say. Placeholders that were not given stay as written.
  frame.dataset.titleTemplate = spec.title || '';
  frame.setTitleVars = vars => {
    const t = String(spec.title || spec.type).replace(/\{(\w+)\}/g, (m, k) => (vars && k in vars ? String(vars[k]) : m));
    const el = frame.querySelector('.viz-title');
    if (el) el.textContent = t;
    frame.setAttribute('aria-label', t + ' (interactive)');
  };
  if (opts.badge) frame.append(h('div', { class: 'viz-badge', text: opts.badge }));
  frame.append(body);
  frame.slots = { controls: h('div', { class: 'viz-slot' }), status: h('div', { class: 'viz-slot' }) };   // vizPlayer fills these
  frame.append(frame.slots.controls, frame.slots.status);
  if (opts.hint) frame.append(h('div', { class: 'viz-hint', text: opts.hint }));
  if (opts.caption) frame.append(h('figcaption', { class: 'viz-caption' }, opts.caption));
  return frame;
}

/** Player: Reset / Back / Play-Pause / Step, speed, and a live text status.  Starts paused. Returns { el, status, goto, get index }.
 *  cfg: { steps: n or () => n (positions 0..n), onChange(index), text(index) -> string, speeds?: [[label, ms]], stepBy?: fn, autoplay: false } */
function vizPlayer(frame, cfg) {
  const total = () => (typeof cfg.steps === 'function' ? cfg.steps() : cfg.steps);
  const amt = () => (cfg.stepBy ? Math.max(1, cfg.stepBy()) : 1);
  let idx = 0, timer = null, speed = (cfg.speeds || [['Slow', 1400], ['Normal', 800], ['Fast', 300]])[1][1];
  const speeds = cfg.speeds || [['Slow', 1400], ['Normal', 800], ['Fast', 300]];
  const status = h('div', { class: 'viz-status', role: 'status', 'aria-live': 'polite' });
  const reducedNote = h('div', { class: 'viz-note', text: 'Autoplay is off because your system asks for reduced motion. Use Step.', hidden: true });
  const btn = (label, title, fn) => h('button', { type: 'button', class: 'btn small viz-btn', title, onclick: fn }, label);
  const bReset = btn('↺ Reset', 'Back to the start (Home)', () => { stop(); go(0); });
  const bBack = btn('◀ Back', 'One step back (Left arrow)', () => { stop(); go(idx - amt()); });
  const bPlay = btn('▶ Play', 'Play / pause (Space)', () => toggle());
  const bNext = btn('Step ▶', 'One step forward (Right arrow)', () => { stop(); go(idx + amt()); });
  const sel = h('select', { class: 'viz-speed', 'aria-label': 'Animation speed', onchange: () => { speed = +sel.value; if (timer) { stop(); play(); } } },
    speeds.map(([l, ms]) => h('option', { value: ms, selected: ms === speed }, l)));
  const extra = cfg.extraControls || [];
  const el = h('div', { class: 'viz-controls' }, bReset, bBack, bPlay, bNext, h('label', { class: 'viz-speedlbl' }, 'Speed ', sel), ...extra, reducedNote);
  function update() {
    const last = total();
    bBack.disabled = idx <= 0; bReset.disabled = idx <= 0; bNext.disabled = idx >= last;
    bPlay.textContent = timer ? '⏸ Pause' : (idx >= last ? '▶ Replay' : '▶ Play');
    const rm = vizReduced();
    bPlay.disabled = rm; reducedNote.hidden = !rm;
    bPlay.title = rm ? 'Autoplay is off (reduced motion)' : 'Play / pause (Space)';
    status.setAttribute('aria-live', timer ? 'off' : 'polite');
    status.textContent = cfg.text(idx);
    frame.dataset.step = String(idx);
  }
  function go(i) { idx = clamp(i, 0, total()); cfg.onChange(idx); update(); }
  function stop() { if (timer) { clearInterval(timer); timer = null; } update(); }
  function play() {
    if (vizReduced()) { update(); return; }
    if (idx >= total()) go(0);
    timer = setInterval(() => {
      if (!frame.isConnected) { clearInterval(timer); timer = null; return; }
      if (idx >= total()) { stop(); return; }
      go(idx + amt());
      if (idx >= total()) stop();
    }, speed);
    update();
  }
  function toggle() { if (timer) stop(); else play(); }
  if (window.matchMedia) {
    const mq = matchMedia('(prefers-reduced-motion: reduce)');
    const onmq = () => { if (mq.matches) stop(); else update(); };
    if (mq.addEventListener) mq.addEventListener('change', onmq);
  }
  // keyboard: arrows, Space, Home anywhere in the frame except in sliders / selects / text fields
  frame.addEventListener('keydown', e => {
    const t = e.target;
    if (t.closest && t.closest('input, select, textarea')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); stop(); go(idx + amt()); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stop(); go(idx - amt()); }
    else if (e.key === 'Home') { e.preventDefault(); stop(); go(0); }
    else if (e.key === ' ' && !(t.tagName === 'BUTTON')) { e.preventDefault(); toggle(); }
  });
  frame.slots.controls.replaceWith(el);
  frame.slots.status.replaceWith(status);
  go(0);
  /** Set the position without running onChange (the component already did the work). */
  function sync(i) { idx = i; update(); }
  return { el, status, go, stop, sync, get index() { return idx; }, update };
}

// ---------------------------------------------------------------- hydrate
function vizError(msg, raw) {
  return h('div', { class: 'viz-err', role: 'alert' }, h('strong', { text: 'This visual could not be shown. ' }), msg,
    raw ? h('details', {}, h('summary', { text: 'Show the block' }), h('pre', { class: 'code' }, h('code', { text: raw }))) : null);
}

/** Replace every `.viz[data-spec]` under root with its component. ctx = { lang, data }. */
function hydrateViz(root, ctx) {
  root.querySelectorAll('.viz[data-spec]').forEach(el => {
    const raw = el.getAttribute('data-spec');
    el.removeAttribute('data-spec');
    try {
      let spec;
      try { spec = JSON.parse(raw); } catch (e) { throw new Error('The JSON is not valid (' + e.message + ').'); }
      if (!spec || typeof spec !== 'object') throw new Error('The block must be a JSON object.');
      const build = VIZ.types[spec.type];
      if (!build) throw new Error('Unknown visual type "' + spec.type + '". Known types: ' + Object.keys(VIZ.types).join(', ') + '.');
      const c = { lang: spec.lang || (ctx && ctx.lang) || 'cuda', data: (ctx && ctx.data) || {}, root: el };
      el.replaceChildren(build(spec, c));
    } catch (e) {
      el.replaceChildren(vizError(e.message, raw));
    }
  });
}
