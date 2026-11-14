'use strict';
// thread-grid: which thread owns which element. Select a thread (click, tap, focus or arrow keys) to see its index arithmetic.
// Spec: { type, threads: N (elements to cover), blockSize, size?: N, values?: [..], op?: "x + 10", highlight?: "i % 2 == 0",
//         controls?: ["blockSize", "threads"], values2?: [..] (a second input b; the op may then use x for a[i] and y for b[i]),
//         guardToggle?: true (a checkbox "guard": with it off, threads past the end write to memory that is not the array's), title }
// The launch rounds up to whole blocks; threads past the last element are marked out of range and need a guard.
vizRegister('thread-grid', (spec, ctx) => {
  const LIM = 128;
  let N = int(spec.threads, 'threads', 1, LIM);
  let BS = int(spec.blockSize != null ? spec.blockSize : N, 'blockSize', 1, LIM);
  const values = Array.isArray(spec.values) ? spec.values : null;
  if (values) N = values.length;
  const values2 = Array.isArray(spec.values2) ? spec.values2 : null;
  if (values2 && (!values || values2.length !== values.length)) throw new Error('"values2" needs "values" of the same length.');
  let guardOn = true;
  const ctl = new Set(spec.controls || []);
  if (spec.highlight) vizEval(spec.highlight, () => 0);       // report a bad expression now, not on first draw
  if (spec.op) vizEval(spec.op, () => 0);
  let sel = 0;
  const L = lang => VIZ_LABELS[lang] || VIZ_LABELS.cuda;

  function int(v, name, lo, hi) {
    if (!Number.isInteger(v) || v < lo || v > hi) throw new Error('"' + name + '" must be a whole number from ' + lo + ' to ' + hi + '.');
    return v;
  }
  const grid = h('div', { class: 'tg-blocks' });
  const dataRow = h('div', { class: 'tg-data', 'aria-label': 'Data' });
  const dataRow2 = values2 ? h('div', { class: 'tg-data', 'aria-label': 'Second input' }) : null;
  const outRow = spec.op ? h('div', { class: 'tg-data tg-out', 'aria-label': 'Result' }) : null;
  const pastRow = spec.guardToggle ? h('div', { class: 'tg-data tg-past', 'aria-label': 'Memory after the array' }) : null;
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  const body = h('div', { class: 'viz-body' });
  const sliders = h('div', { class: 'tg-sliders' });
  let thrCells = [];

  function slider(label, get, set, lo, hi) {
    const out = h('output', { class: 'tg-val', text: String(get()) });
    const inp = h('input', { type: 'range', min: lo, max: hi, value: get(), 'aria-label': label,
      oninput: () => { set(+inp.value); out.textContent = inp.value; draw(); } });
    return h('label', { class: 'tg-slider' }, h('span', { text: label }), inp, out);
  }
  if (ctl.has('threads')) sliders.append(slider('Elements', () => N, v => { N = v; if (sel >= N) sel = N - 1; }, 1, Math.min(LIM, 64)));
  if (ctl.has('blockSize')) sliders.append(slider('Block size', () => BS, v => { BS = v; }, 1, Math.min(LIM, 32)));

  const lookupFor = (i, t, b) => name => ({ i, t, b, n: N, bs: BS }[name]);

  function draw() {
    const blocks = Math.ceil(N / BS), total = blocks * BS;
    const lang = ctx.lang, lab = L(lang);
    thrCells = [];
    grid.replaceChildren(...Array.from({ length: blocks }, (_, b) => h('div', { class: 'tg-block' },
      h('div', { class: 'tg-blabel', text: lab.group + ' ' + b }),
      h('div', { class: 'tg-threads' }, Array.from({ length: BS }, (_, t) => {
        const i = b * BS + t, ok = i < N;
        let mark = false;
        if (spec.highlight && ok) mark = !!vizEval(spec.highlight, lookupFor(i, t, b));
        const c = h('button', { type: 'button', class: 'tg-thread' + (ok ? '' : ' vz-out') + (mark ? ' vz-mark' : '') + (i === sel ? ' vz-sel' : ''),
          tabindex: i === sel ? 0 : -1, 'data-i': i,
          'aria-label': lab.unit + ' ' + t + ' of ' + lab.group + ' ' + b + ', ' + (ctx.lang === 'triton' ? 'element ' : 'global index ') + i + (ok ? '' : ', out of range'),
          'aria-pressed': i === sel ? 'true' : 'false' },
          h('span', { class: 'tg-t', text: String(t) }), h('span', { class: 'tg-i', text: 'i' + i }));
        c.addEventListener('click', () => select(i));
        c.addEventListener('focus', () => { if (i !== sel) select(i, true); });
        c.addEventListener('keydown', e => {
          const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
          if (e.key === 'Home') { e.preventDefault(); select(0, true); }
          else if (e.key === 'End') { e.preventDefault(); select(total - 1, true); }
          else if (d) { e.preventDefault(); select(clamp(i + d, 0, total - 1), true); }
        });
        thrCells[i] = c;
        return c;
      })))));
    dataRow.replaceChildren(...Array.from({ length: N }, (_, i) => h('div', { class: 'tg-cell', 'data-i': i }, h('span', { class: 'tg-ci', text: String(i) }), values ? h('span', { class: 'tg-cv', text: String(values[i]) }) : null)));
    if (dataRow2) dataRow2.replaceChildren(...Array.from({ length: N }, (_, i) => h('div', { class: 'tg-cell', 'data-i': i }, h('span', { class: 'tg-ci', text: String(i) }), h('span', { class: 'tg-cv', text: String(values2[i]) }))));
    if (outRow) outRow.replaceChildren(...Array.from({ length: N }, (_, i) => h('div', { class: 'tg-cell', 'data-i': i }, h('span', { class: 'tg-ci', text: String(i) }), h('span', { class: 'tg-cv', text: String(outVal(i)) }))));
    if (pastRow) pastRow.replaceChildren(...Array.from({ length: total - N }, (_, k) => {
      const i = N + k;
      return h('div', { class: 'tg-cell tg-pcell' + (guardOn ? ' tg-safe' : ' vz-bad'), 'data-i': i, title: guardOn ? 'untouched' : 'overwritten by ' + (ctx.lang === 'triton' ? 'the lane for element ' : 'thread ') + i },
        h('span', { class: 'tg-ci', text: String(i) }), h('span', { class: 'tg-cv', text: guardOn ? 'safe' : 'written' }));
    }));
    if (sel >= total) sel = total - 1;
    refresh(false);
  }
  function outVal(i) { return vizEval(spec.op, n => (n === 'x' ? values ? values[i] : i : n === 'y' && values2 ? values2[i] : n === 'i' ? i : undefined)); }

  function select(i, focus) {
    sel = i; refresh(true);
    if (focus && thrCells[i]) thrCells[i].focus({ preventScroll: true });
  }
  function refresh() {
    const blocks = Math.ceil(N / BS), lab = L(ctx.lang), i = sel, b = Math.floor(i / BS), t = i % BS, ok = i < N;
    thrCells.forEach((c, k) => {
      const on = k === i;
      c.classList.toggle('vz-sel', on); c.tabIndex = on ? 0 : -1; c.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    for (const row of [dataRow, outRow]) if (row) row.querySelectorAll('.tg-cell').forEach(c => c.classList.toggle('vz-hit', ok && +c.dataset.i === i));
    const lines = [], tri = ctx.lang === 'triton';
    if (tri) {
      // Triton: a program (tl.program_id) owns a whole block of BLOCK elements; tl.arange numbers the lanes inside the block.
      lines.push('tl.program_id(0) = ' + b + ', so this program owns elements ' + (b * BS) + ' to ' + (b * BS + BS - 1) + ' as one block of ' + BS + '.',
        'offsets[' + t + '] = ' + b + ' * ' + BS + ' + ' + t + ' = ' + i);
    } else if (blocks === 1) lines.push('i = ' + lab.thread + ' = ' + t);
    else lines.push('i = ' + lab.globalIndex, '  = ' + b + ' * ' + BS + ' + ' + t + ' = ' + i);
    if (ok) {
      lines.push(tri ? 'Lane ' + t + ' of program ' + b + ' is element ' + i + '. The program handles all its lanes in one step.' : 'This ' + lab.unit + ' owns element ' + i + '.');
      if (values) lines.push('reads a[' + i + '] = ' + values[i] + (values2 ? ' and b[' + i + '] = ' + values2[i] : '') + (spec.op ? ', writes out[' + i + '] = ' + outVal(i) : ''));
    } else if (tri && spec.guardToggle && guardOn) {
      lines.push('offsets[' + t + '] = ' + i + ' is past the end (there are ' + N + ' elements).', 'The mask "offsets < ' + N + '" is False for this lane, so tl.load and tl.store skip it.');
    } else if (tri && spec.guardToggle) {
      lines.push('offsets[' + t + '] = ' + i + ' is past the end (there are ' + N + ' elements).', 'No mask: this lane loads a[' + i + '] and stores out[' + i + '], memory that is not part of the arrays.');
    } else if (tri) {
      lines.push('offsets[' + t + '] = ' + i + ' is past the end (there are ' + N + ' elements).', 'Without a mask such as "offsets < ' + N + '" this lane would touch memory it does not own.');
    } else if (spec.guardToggle && guardOn) {
      lines.push('i = ' + i + ' is past the end (there are ' + N + ' elements).', 'The guard "if (i < ' + N + ')" is false, so this ' + lab.unit + ' does nothing.');
    } else if (spec.guardToggle) {
      lines.push('i = ' + i + ' is past the end (there are ' + N + ' elements).', 'No guard: this ' + lab.unit + ' reads a[' + i + '] and writes out[' + i + '], memory that is not part of the arrays.');
    } else {
      lines.push('i = ' + i + ' is past the end (there are ' + N + ' elements).', 'Without a guard such as "if (i < ' + N + ')" this ' + lab.unit + ' would touch memory it does not own.');
    }
    const marked = spec.highlight ? thrCells.filter((c, k) => c && c.classList.contains('vz-mark')).length : null;
    if (marked !== null) lines.push('Marked ' + lab.unit + 's (' + spec.highlight + '): ' + marked + ' of ' + N);
    info.textContent = lines.join('\n');
    legend.textContent = ctx.lang === 'triton'
      ? 'grid = ' + blocks + ' program' + (blocks > 1 ? 's' : '') + ', BLOCK = ' + BS + ': ' + (blocks * BS) + ' lanes for ' + N + ' elements' + (blocks * BS > N ? ' (' + (blocks * BS - N) + ' past the end, shown hatched)' : '') + '.' +
        (spec.guardToggle && blocks * BS > N ? (guardOn ? ' Mask on: those lanes are skipped.' : ' Mask off: ' + (blocks * BS - N) + ' lanes write past the end of out.') : '')
      : (blocks * BS) + ' ' + lab.unit + 's launched in ' + blocks + ' ' + lab.group + (blocks > 1 ? 's' : '') + ' of ' + BS +
      ' for ' + N + ' elements' + (blocks * BS > N ? ' (' + (blocks * BS - N) + ' out of range, shown hatched)' : '') + '.' +
      (spec.guardToggle && blocks * BS > N ? (guardOn ? ' Guard on: the extra ' + lab.unit + 's do nothing.' : ' Guard off: ' + (blocks * BS - N) + ' ' + lab.unit + 's write past the end of out.') : '');
  }
  const legend = h('div', { class: 'viz-legend' });
  const guardBox = spec.guardToggle ? h('label', { class: 'tg-tog' }, h('input', { type: 'checkbox', checked: true, 'aria-label': 'Guard on', onchange: e => { guardOn = e.target.checked; draw(); } }),
    h('span', { text: ctx.lang === 'triton' ? ' Mask: offsets < ' + N : ' Guard: if (i < ' + N + ')' })) : null;
  body.append(sliders.childNodes.length ? sliders : '', guardBox || '', legend, h('div', { class: 'viz-cap', text: ctx.lang === 'triton' ? 'Programs (each box is one program; the small number is the lane, its position in the block; i is the element number)' : 'Threads (blocks are the boxes; the small number is the index inside the block, i is the global index)' }), grid,
    h('div', { class: 'viz-cap', text: values ? 'Input a' : 'Data elements' }), dataRow, dataRow2 ? h('div', { class: 'viz-cap', text: 'Input b' }) : '', dataRow2 || '', outRow ? h('div', { class: 'viz-cap', text: 'Result out = ' + spec.op.replace(/\bx\b/g, 'a[i]').replace(/\by\b/g, 'b[i]') }) : '', outRow || '',
    pastRow ? h('div', { class: 'viz-cap', text: 'Memory right after out (not yours); "written" means a ' + (ctx.lang === 'triton' ? 'lane' : 'thread') + ' wrote there' }) : '', pastRow || '', info);
  let frameRef = null;
  const retitle = () => { if (frameRef) frameRef.setTitleVars({ elements: N, blockSize: BS, blocks: Math.ceil(N / BS), threads: Math.ceil(N / BS) * BS }); };
  const draw0 = draw;
  draw = function () { draw0(); retitle(); };
  draw();
  frameRef = vizFrame(spec, body, { hint: 'Click a ' + L(ctx.lang).unit + ', or Tab to the ' + L(ctx.lang).unit + 's and use the arrow keys.' });
  retitle();
  return frameRef;
});
