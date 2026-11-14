'use strict';
// fragment-layout: which element of a 16 x 16 tile each of the 32 lanes of a warp holds in a wmma fragment.
// The layout is NOT part of the CUDA specification. This page shows the layout that was read back from the GPU named in the caption
// (the lesson's data.json: a 16 x 16 matrix whose element (r, c) holds 16 r + c, loaded with load_matrix_sync; each lane then wrote fragment.x[i]).
// Spec: { type, title, data: "layout", matrix?: "a" | "b" | "acc", controls?: ["matrix"] }.  Step moves to the next lane; click a lane button to follow it.
vizRegister('fragment-layout', (spec, ctx) => {
  const m = ctx.data[spec.data];
  if (!m || !m.a || !m.b || !m.acc) throw new Error('fragment-layout needs "data" naming a measurement with "a", "b" and "acc"; "' + spec.data + '" was not found in this lesson\'s data.json.');
  const ctl = new Set(spec.controls || []);
  let which = ['a', 'b', 'acc'].includes(spec.matrix) ? spec.matrix : 'acc', sel = 0;
  const NAMES = { a: 'matrix_a (half)', b: 'matrix_b (half)', acc: 'accumulator (float)' };
  const owners = () => {
    const o = Array(256).fill(-1), per = which === 'acc' ? 8 : 8;      // matrix_a and matrix_b repeat x[0..7] in x[8..15]
    m[which].forEach((nums, L) => nums.slice(0, per).forEach(v => { if (o[v] !== -1) throw new Error('element ' + v + ' held by two lanes'); o[v] = L; }));
    if (o.some(v => v < 0)) throw new Error('some elements are held by no lane');
    return o;
  };
  const check = () => { owners(); };
  check();
  const controls = h('div', { class: 'tg-sliders wl-ctl' });
  if (ctl.has('matrix')) controls.append(h('label', { class: 'tg-slider' }, h('span', { text: 'Fragment' }), h('select', { class: 'wl-select', 'aria-label': 'Fragment',
    onchange: e => { which = e.target.value; render(player.index); } }, Object.entries(NAMES).map(([v, t]) => h('option', { value: v, selected: v === which }, t)))));
  const legend = h('div', { class: 'viz-legend' });
  const grid = h('div', { class: 'fl-grid', role: 'group', 'aria-label': 'The 16 by 16 tile; each cell shows the lane that holds the element' });
  const picker = h('div', { class: 'fl-picker', role: 'group', 'aria-label': 'Choose a lane' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  let player = null, frameRef = null;

  function render(i) {
    sel = i;
    const o = owners(), nums = m[which][sel].slice(0, 8);
    const mc = m.machine || {};
    legend.textContent = 'Read back from the GPU (' + (mc.gpu || 'GPU') + ', ' + (mc.date || '') + '), not a rule of CUDA: another GPU or CUDA version may use another layout. Each cell shows the lane that holds that element.';
    const cells = [h('div', { class: 'fl-corner' })];
    for (let c = 0; c < 16; c++) cells.push(h('div', { class: 'fl-ax', text: String(c) }));
    for (let r = 0; r < 16; r++) {
      cells.push(h('div', { class: 'fl-ax', text: String(r) }));
      for (let c = 0; c < 16; c++) { const L = o[r * 16 + c]; cells.push(h('div', { class: 'fl-cell' + (L === sel ? ' vz-hit' : ''), 'data-r': r, 'data-c': c, 'data-lane': L, role: 'img', 'aria-label': 'row ' + r + ', column ' + c + ' is held by lane ' + L + (L === sel ? ' (selected)' : '') }, String(L))); }
    }
    grid.replaceChildren(...cells);
    picker.replaceChildren(...Array.from({ length: 32 }, (_, L) => h('button', { type: 'button', class: 'fl-lane' + (L === sel ? ' vz-hit' : ''), 'aria-pressed': L === sel ? 'true' : 'false', 'data-lane': L, text: String(L), onclick: () => { player.stop(); player.go(L); } })));
    const rc = v => '(' + Math.floor(v / 16) + ', ' + (v % 16) + ')';
    info.textContent = 'Lane ' + sel + ' holds ' + nums.length + ' elements of the ' + NAMES[which] + ' fragment, as (row, column):\n' + nums.map((v, k) => 'x[' + k + '] = ' + rc(v)).join('   ') +
      (which !== 'acc' ? '\nOn this GPU num_elements is 16, but x[8] to x[15] repeat x[0] to x[7].' : '');
    if (frameRef) { frameRef.dataset.lane = String(sel); frameRef.dataset.matrix = which; frameRef.dataset.owners = JSON.stringify(o); frameRef.dataset.held = JSON.stringify(nums); }
  }
  const body = h('div', { class: 'viz-body' }, controls.childNodes.length ? controls : '', legend, picker, grid, info);
  frameRef = vizFrame(spec, body, { badge: 'Measured' });
  frameRef.dataset.vizSpec = JSON.stringify(spec);
  player = vizPlayer(frameRef, { steps: 31, onChange: render, text: i => 'Lane ' + i + ' of 31 (' + NAMES[which] + ')' });
  return frameRef;
});
