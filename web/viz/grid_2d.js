'use strict';
// grid-2d: a 2D grid of 2D blocks laid over a rows x cols matrix. Each thread shows the memory index it works on.
// Spec: { type, title, rows, cols, block: [bx, by], controls?: ["blockX","blockY","rows","cols"],
//         mode?: "map" (default) | "broadcast" (needs a: [cols numbers], b: [rows numbers]; each thread shows a[col] + b[row]),
//         variants?: ["correct","flat-rows","swap-xy","guard-col","guard-row"] (adds a choice of code, and shows which memory cells get written how often) }
// The grid is rounded up to whole blocks in each direction. Threads outside the matrix are hatched. x is the column and y is the row.
// Nothing here is measured or timed: it evaluates the index formulas of the chosen code for every thread, exactly.
vizRegister('grid-2d', (spec, ctx) => {
  const CAP = 12;                                   // most threads drawn per direction
  const int = (v, name, lo, hi) => { if (!Number.isInteger(v) || v < lo || v > hi) throw new Error('"' + name + '" must be a whole number from ' + lo + ' to ' + hi + '.'); return v; };
  const mode = spec.mode === 'broadcast' ? 'broadcast' : 'map';
  let rows = int(spec.rows, 'rows', 1, CAP), cols = int(spec.cols, 'cols', 1, CAP);
  if (!Array.isArray(spec.block) || spec.block.length !== 2) throw new Error('"block" must be [x, y].');
  let BX = int(spec.block[0], 'block[0]', 1, CAP), BY = int(spec.block[1], 'block[1]', 1, CAP);
  const ctl = new Set(spec.controls || []);
  const A = spec.a, Bv = spec.b;
  if (mode === 'broadcast') {
    if (!Array.isArray(A) || A.length !== cols || !Array.isArray(Bv) || Bv.length !== rows) throw new Error('broadcast mode needs "a" with one number per column and "b" with one per row.');
    if (ctl.has('rows') || ctl.has('cols')) throw new Error('broadcast mode cannot change rows or cols.');
  }
  const VARS = {
    correct: { label: 'Correct', code: ['col = x-index', 'row = y-index', 'index = row * cols + col', 'guard: row < rows and col < cols'] },
    'flat-rows': { label: 'Flatten with rows', code: ['col = x-index', 'row = y-index', 'index = row * ROWS + col   (wrong width)', 'guard: row < rows and col < cols'] },
    'swap-xy': { label: 'x and y swapped', code: ['row = x-index', 'col = y-index   (x and y swapped)', 'index = row * cols + col', 'guard: row < rows and col < cols'] },
    'guard-col': { label: 'Guard checks only col', code: ['col = x-index', 'row = y-index', 'index = row * cols + col', 'guard: col < cols only'] },
    'guard-row': { label: 'Guard checks only row', code: ['col = x-index', 'row = y-index', 'index = row * cols + col', 'guard: row < rows only'] },
  };
  const variants = Array.isArray(spec.variants) ? spec.variants : null;
  if (variants) for (const v of variants) if (!VARS[v]) throw new Error('Unknown variant "' + v + '". Known: ' + Object.keys(VARS).join(', ') + '.');
  if (variants && mode === 'broadcast') throw new Error('broadcast mode has no variants.');
  let vk = variants ? variants[0] : 'correct';
  const dims = () => ({ gx: Math.ceil(cols / BX), gy: Math.ceil(rows / BY) });
  { const d = dims(); if (d.gx * BX > CAP || d.gy * BY > CAP) throw new Error('The launch would have more than ' + CAP + ' threads in one direction; the picture draws at most ' + CAP + '.'); }
  let sel = { x: 0, y: 0 };
  const NAMES = {
    cuda: { bx: 'blockIdx.x', by: 'blockIdx.y', tx: 'threadIdx.x', ty: 'threadIdx.y', dx: 'blockDim.x', dy: 'blockDim.y', group: 'block', unit: 'thread', guard: 'guard' },
    triton: { bx: 'tl.program_id(0)', by: 'tl.program_id(1)', tx: 'lane x', ty: 'lane y', dx: 'BLOCK_X', dy: 'BLOCK_Y', group: 'program', unit: 'lane', guard: 'mask' },
    metal: { bx: 'threadgroup_position_in_grid.x', by: 'threadgroup_position_in_grid.y', tx: 'thread_position_in_threadgroup.x', ty: 'thread_position_in_threadgroup.y',
             dx: 'threads_per_threadgroup.x', dy: 'threads_per_threadgroup.y', group: 'threadgroup', unit: 'thread', guard: 'guard' },
  };
  const nm = () => NAMES[ctx.lang] || NAMES.cuda;

  function thread(cx, cy) {
    const gx = Math.floor(cx / BX), gy = Math.floor(cy / BY), tx = cx % BX, ty = cy % BY;
    let col = gx * BX + tx, row = gy * BY + ty;
    if (vk === 'swap-xy') { row = gx * BX + tx; col = gy * BY + ty; }
    const pass = vk === 'guard-col' ? col < cols : vk === 'guard-row' ? row < rows : (row < rows && col < cols);
    const idx = vk === 'flat-rows' ? row * rows + col : row * cols + col;
    return { gx, gy, tx, ty, row, col, pass, idx };
  }

  const sliders = h('div', { class: 'tg-sliders' });
  const slider = (label, get, set, lo, hi) => {
    const out = h('output', { class: 'tg-val', text: String(get()) });
    const inp = h('input', { type: 'range', min: lo, max: hi, value: get(), 'aria-label': label, oninput: () => { set(+inp.value); out.textContent = inp.value; draw(); } });
    return h('label', { class: 'tg-slider' }, h('span', { text: label }), inp, out);
  };
  if (ctl.has('rows')) sliders.append(slider('Rows', () => rows, v => { rows = v; }, 1, 9));
  if (ctl.has('cols')) sliders.append(slider('Columns', () => cols, v => { cols = v; }, 1, 9));
  if (ctl.has('blockX')) sliders.append(slider('Block width', () => BX, v => { BX = v; }, 1, 6));
  if (ctl.has('blockY')) sliders.append(slider('Block height', () => BY, v => { BY = v; }, 1, 6));
  const picker = variants ? h('label', { class: 'tg-slider g2-pick' }, h('span', { text: 'Code' }),
    h('select', { class: 'viz-speed', 'aria-label': 'Which version of the code', onchange: e => { vk = e.target.value; draw(); } },
      variants.map(v => h('option', { value: v, selected: v === vk }, VARS[v].label.replace('Guard', nm().guard === 'mask' ? 'Mask' : 'Guard'))))) : null;

  const legend = h('div', { class: 'viz-legend' });
  const grid = h('div', { class: 'g2-blocks' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  const sum = h('div', { class: 'g2-sum', role: 'status' });
  const codeBox = variants ? h('pre', { class: 'g2-code' }) : null;
  const strip = mode === 'map' ? h('div', { class: 'g2-strip', 'aria-label': 'Memory, one cell per matrix element' }) : null;
  const past = mode === 'map' && variants ? h('div', { class: 'g2-strip g2-past', 'aria-label': 'Memory after the end of the array' }) : null;
  const aRow = mode === 'broadcast' ? h('div', { class: 'tg-data', 'aria-label': 'Input a' }) : null;
  const bRow = mode === 'broadcast' ? h('div', { class: 'tg-data', 'aria-label': 'Input b' }) : null;
  let cells = [];

  function draw() {
    const { gx, gy } = dims(), LC = gx * BX, LR = gy * BY, N = rows * cols;
    const nn = nm();
    if (sel.x >= LC) sel.x = LC - 1;
    if (sel.y >= LR) sel.y = LR - 1;
    // writes per memory cell
    const written = new Array(N).fill(0), pastW = {};
    const th = [];
    for (let cy = 0; cy < LR; cy++) for (let cx = 0; cx < LC; cx++) {
      const t = thread(cx, cy); th[cy * LC + cx] = t;
      if (t.pass) { if (t.idx < N) written[t.idx]++; else pastW[t.idx] = (pastW[t.idx] || 0) + 1; }
    }
    cells = [];
    grid.style.gridTemplateColumns = 'repeat(' + gx + ', minmax(0, auto))';
    grid.replaceChildren(...Array.from({ length: gx * gy }, (_, k) => {
      const bgx = k % gx, bgy = Math.floor(k / gx);
      return h('div', { class: 'tg-block g2-block' }, h('div', { class: 'tg-blabel', text: nn.group + ' (' + bgx + ', ' + bgy + ')' }),
        h('div', { class: 'g2-threads', style: 'grid-template-columns: repeat(' + BX + ', minmax(0, 1fr))' },
          Array.from({ length: BX * BY }, (_, m) => {
            const cx = bgx * BX + (m % BX), cy = bgy * BY + Math.floor(m / BX), t = th[cy * LC + cx];
            const dup = mode === 'map' && t.pass && t.idx < N && written[t.idx] > 1, over = mode === 'map' && t.pass && t.idx >= N;
            const state = !t.pass ? 'stopped' : over ? 'past the end' : dup ? 'shared with another ' + nn.unit : 'ok';
            const txt = !t.pass ? '–' : mode === 'broadcast' ? String(A[t.col] + Bv[t.row]) : String(t.idx);
            const c = h('button', { type: 'button', class: 'g2-thread' + (!t.pass ? ' vz-out' : '') + (over ? ' vz-bad' : '') + (dup ? ' vz-mark' : '') + (cx === sel.x && cy === sel.y ? ' vz-sel' : ''),
              tabindex: cx === sel.x && cy === sel.y ? 0 : -1, 'data-x': cx, 'data-y': cy, 'data-state': state,
              'aria-pressed': cx === sel.x && cy === sel.y ? 'true' : 'false',
              'aria-label': nn.unit + ' (' + t.tx + ', ' + t.ty + ') of ' + nn.group + ' (' + t.gx + ', ' + t.gy + '): ' + (t.pass ? (mode === 'broadcast' ? 'value ' + txt : 'index ' + t.idx) : 'stopped by the ' + nn.guard) + (state === 'ok' || state === 'stopped' ? '' : ', ' + state) },
              h('span', { class: 'g2-xy', text: t.tx + ',' + t.ty }), h('span', { class: 'g2-v', text: txt }));
            c.addEventListener('click', () => select(cx, cy));
            c.addEventListener('focus', () => { if (cx !== sel.x || cy !== sel.y) select(cx, cy, true); });
            c.addEventListener('keydown', e => {
              const mv = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key];
              if (e.key === 'Home') { e.preventDefault(); select(0, 0, true); }
              else if (e.key === 'End') { e.preventDefault(); select(LC - 1, LR - 1, true); }
              else if (mv) { e.preventDefault(); select(clamp(cx + mv[0], 0, LC - 1), clamp(cy + mv[1], 0, LR - 1), true); }
            });
            cells[cy * LC + cx] = c;
            return c;
          })));
    }));
    if (strip) {
      strip.replaceChildren(...Array.from({ length: N }, (_, i) => {
        const w = written[i], odd = variants && w !== 1;
        return h('div', { class: 'g2-mcell' + (i % cols === 0 ? ' g2-rowstart' : '') + (w === 0 && variants ? ' vz-out' : '') + (w > 1 ? ' vz-mark' : ''), 'data-i': i, 'data-w': w,
          title: 'index ' + i + ' (row ' + Math.floor(i / cols) + ', column ' + (i % cols) + '), written ' + w + (w === 1 ? ' time' : ' times') },
          h('span', { class: 'g2-mi', text: String(i) }), odd ? h('span', { class: 'g2-mw', text: '×' + w }) : null);
      }));
    }
    if (past) {
      const keys = Object.keys(pastW).map(Number).sort((a, b) => a - b);
      past.replaceChildren(...keys.slice(0, 12).map(i => h('div', { class: 'g2-mcell vz-bad', title: 'index ' + i + ' is past the end of the array, written ' + pastW[i] + ' times' },
        h('span', { class: 'g2-mi', text: String(i) }), h('span', { class: 'g2-mw', text: '×' + pastW[i] }))));
      past.hidden = !keys.length;
    }
    if (aRow) {
      aRow.replaceChildren(...A.map((v, i) => h('div', { class: 'tg-cell', 'data-i': i }, h('span', { class: 'tg-ci', text: String(i) }), h('span', { class: 'tg-cv', text: String(v) }))));
      bRow.replaceChildren(...Bv.map((v, i) => h('div', { class: 'tg-cell', 'data-i': i }, h('span', { class: 'tg-ci', text: String(i) }), h('span', { class: 'tg-cv', text: String(v) }))));
    }
    const stopped = th.filter(t => !t.pass).length;
    legend.textContent = (LC * LR) + ' ' + nn.unit + 's launched: ' + gx + ' x ' + gy + ' ' + nn.group + 's of ' + BX + ' x ' + BY + ', for a ' + rows + ' x ' + cols + ' matrix (' + N + ' elements). ' +
      stopped + ' stopped by the ' + nn.guard + ' (hatched).';
    if (mode === 'map') {
      const once = written.filter(w => w === 1).length, none = written.filter(w => w === 0).length, multi = written.filter(w => w > 1).length;
      const pw = Object.values(pastW).reduce((s, v) => s + v, 0);
      sum.textContent = 'Memory: ' + N + ' cells. Written once: ' + once + '. Never written: ' + none + '. Written more than once: ' + multi + '. Writes past the end of the array: ' + pw + '.';
      sum.className = 'g2-sum ' + (once === N && !pw ? 'g2-ok' : 'g2-wrong');
    } else sum.textContent = '';
    if (codeBox) codeBox.textContent = VARS[vk].code.map(l => l.replace('x-index', nn.bx + ' * ' + nn.dx + ' + ' + nn.tx).replace('y-index', nn.by + ' * ' + nn.dy + ' + ' + nn.ty).replace('ROWS', 'rows').replace('guard:', nn.guard + ':')).join('\n');
    refresh();
  }

  function select(x, y, focus) {
    sel = { x, y }; refresh();
    const { gx } = dims(); const LC = gx * BX;
    if (focus && cells[y * LC + x]) cells[y * LC + x].focus({ preventScroll: true });
  }
  function refresh() {
    const { gx } = dims(), LC = gx * BX, N = rows * cols, nn = nm();
    const t = thread(sel.x, sel.y);
    cells.forEach((c, k) => {
      if (!c) return;
      const on = k === sel.y * LC + sel.x; c.classList.toggle('vz-sel', on); c.tabIndex = on ? 0 : -1; c.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (mode === 'broadcast' && t.pass && !c.classList.contains('vz-out')) {
        const u = thread(k % LC, Math.floor(k / LC));
        c.classList.toggle('g2-sc', u.col === t.col && u.row !== t.row); c.classList.toggle('g2-sr', u.row === t.row && u.col !== t.col);
      } else { c.classList.remove('g2-sc', 'g2-sr'); }
    });
    if (strip) strip.querySelectorAll('.g2-mcell').forEach(c => c.classList.toggle('vz-hit', t.pass && +c.dataset.i === t.idx));
    if (aRow) {
      aRow.querySelectorAll('.tg-cell').forEach(c => c.classList.toggle('vz-hit', t.col < cols && +c.dataset.i === t.col));
      bRow.querySelectorAll('.tg-cell').forEach(c => c.classList.toggle('vz-hit', t.row < rows && +c.dataset.i === t.row));
    }
    const colSrc = vk === 'swap-xy' ? nn.by + ' * ' + nn.dy + ' + ' + nn.ty : nn.bx + ' * ' + nn.dx + ' + ' + nn.tx;
    const rowSrc = vk === 'swap-xy' ? nn.bx + ' * ' + nn.dx + ' + ' + nn.tx : nn.by + ' * ' + nn.dy + ' + ' + nn.ty;
    const colNum = vk === 'swap-xy' ? t.gy + ' * ' + BY + ' + ' + t.ty : t.gx + ' * ' + BX + ' + ' + t.tx;
    const rowNum = vk === 'swap-xy' ? t.gx + ' * ' + BX + ' + ' + t.tx : t.gy + ' * ' + BY + ' + ' + t.ty;
    const L = [nn.group + ' (' + t.gx + ', ' + t.gy + '), ' + nn.unit + ' (' + t.tx + ', ' + t.ty + ')',
      'col = ' + colSrc, '    = ' + colNum + ' = ' + t.col,
      'row = ' + rowSrc, '    = ' + rowNum + ' = ' + t.row];
    if (mode === 'broadcast') {
      if (t.pass) {
        L.push('reads a[' + t.col + '] = ' + A[t.col] + ' and b[' + t.row + '] = ' + Bv[t.row], 'writes out[' + t.row + '][' + t.col + '] = ' + (A[t.col] + Bv[t.row]) + ', at index ' + t.idx,
          'a[' + t.col + '] is read by ' + rows + ' ' + nn.unit + 's (one per row; the same column, dashed). b[' + t.row + '] is read by ' + cols + ' ' + nn.unit + 's (one per column; the same row, solid).');
      } else L.push('row ' + t.row + ' or column ' + t.col + ' is outside the ' + rows + ' x ' + cols + ' matrix: the ' + nn.guard + ' is false and this ' + nn.unit + ' does nothing.');
    } else {
      L.push('index = ' + (vk === 'flat-rows' ? 'row * rows + col = ' + t.row + ' * ' + rows : 'row * cols + col = ' + t.row + ' * ' + cols) + ' + ' + t.col + ' = ' + t.idx);
      if (!t.pass) L.push('The ' + nn.guard + ' is false (' + (vk === 'guard-col' ? 'col ' + t.col + ' is not below ' + cols : vk === 'guard-row' ? 'row ' + t.row + ' is not below ' + rows : 'row ' + t.row + ' < ' + rows + ' and col ' + t.col + ' < ' + cols + ' is not both true') + '), so this ' + nn.unit + ' does nothing.');
      else if (t.idx >= N) L.push('Writes out[' + t.idx + '], which is past the end of the array (' + N + ' elements).');
      else {
        let n = 0; for (let cy = 0, LR = dims().gy * BY; cy < LR; cy++) for (let cx = 0; cx < LC; cx++) { const u = thread(cx, cy); if (u.pass && u.idx === t.idx) n++; }
        L.push('Writes out[' + t.idx + ']' + (n > 1 ? ', which ' + (n - 1) + ' other ' + nn.unit + (n > 2 ? 's' : '') + ' also write' + (n > 2 ? '' : 's') + '.' : '.'));
      }
    }
    info.textContent = L.join('\n');
  }

  const body = h('div', { class: 'viz-body' }, sliders.childNodes.length ? sliders : '', picker || '', codeBox || '', legend,
    h('div', { class: 'viz-cap', text: (nm().guard === 'mask' ? 'Programs (each box is one program; each lane shows ' : 'Threads (boxes are blocks; each thread shows ') + (mode === 'broadcast' ? 'the value it writes' : 'the memory index it writes') + ', small numbers are its x,y in the block)' }), grid,
    aRow ? h('div', { class: 'viz-cap', text: 'Input a, one number per column' }) : '', aRow || '', bRow ? h('div', { class: 'viz-cap', text: 'Input b, one number per row' }) : '', bRow || '',
    strip ? h('div', { class: 'viz-cap', text: 'Memory (row-major: row 0 first, a gap marks the start of each row)' }) : '', strip || '', past ? h('div', { class: 'viz-cap', text: 'Memory right after the array (not yours)' }) : '', past || '', sum, info);
  let frameRef = null;
  const retitle = () => { if (frameRef) frameRef.setTitleVars({ rows, cols, blockX: BX, blockY: BY, blocksX: dims().gx, blocksY: dims().gy, elements: rows * cols }); };
  const draw0 = draw;
  draw = function () { draw0(); retitle(); };
  draw();
  frameRef = vizFrame(spec, body, { hint: 'Click a ' + nm().unit + ', or Tab to the ' + nm().unit + 's and use the arrow keys.' });
  retitle();
  return frameRef;
});
