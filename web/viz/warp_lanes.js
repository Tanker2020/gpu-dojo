'use strict';
// warp-lanes: the 32 lanes of one warp summing their values with shuffles. Each step is one shuffle: v += __shfl_down_sync(mask, v, offset).
// The page computes every value from the rules of the shuffle (it does not run on a GPU, and nothing is timed). It says "Simulated".
// Spec: { type, title, values: [32 whole numbers], valid?: 32 (how many lanes have data),
//         controls?: ["valid", "shuffle", "order", "variant"] (the sliders and choices to show) }
//   shuffle: "down" (lane L gets the value of lane L + offset; if that lane does not exist it gets its own value) or "xor" (lane L gets the value of lane L ^ offset).
//   order:   "down" = offsets 16, 8, 4, 2, 1 ; "up" = 1, 2, 4, 8, 16.
//   variant: "zero" = lanes without data load 0 and stay in the warp ; "early" = lanes without data return before the shuffle (the mask still names them: undefined in CUDA).
// A value shown as ? is one that CUDA does not define. A title may use {valid}.
vizRegister('warp-lanes', (spec, ctx) => {
  const W = 32;
  const vals = spec.values;
  if (!Array.isArray(vals) || vals.length !== W || !vals.every(Number.isInteger)) throw new Error('warp-lanes needs "values": a list of exactly 32 whole numbers.');
  const ctl = new Set(spec.controls || []);
  let valid = spec.valid != null ? spec.valid : W;
  if (!Number.isInteger(valid) || valid < 1 || valid > W) throw new Error('"valid" must be a whole number from 1 to 32.');
  let shuffle = spec.shuffle === 'xor' ? 'xor' : 'down', order = spec.order === 'up' ? 'up' : 'down', variant = spec.variant === 'early' ? 'early' : 'zero';
  let sel = 0;

  const offsets = () => (order === 'down' ? [16, 8, 4, 2, 1] : [1, 2, 4, 8, 16]);
  // frames[0] = start; frames[k] = after the k-th shuffle. Each lane: { v: number | null (? = undefined), gone: bool, from: lane it received from | null, changed: bool }
  function compute() {
    const gone = Array.from({ length: W }, (_, L) => variant === 'early' && L >= valid);
    let cur = Array.from({ length: W }, (_, L) => ({ v: gone[L] ? null : (L < valid ? vals[L] : 0), gone: gone[L], from: null, changed: false, bad: false }));
    const frames = [{ lanes: cur, off: null }];
    for (const off of offsets()) {
      const next = cur.map((c, L) => {
        if (c.gone) return { ...c, from: null, changed: false };
        const src = shuffle === 'down' ? (L + off < W ? L + off : L) : (L ^ off);
        const s = cur[src];
        // a lane that reads a lane that has left gets a value CUDA does not define; so does anything computed from that
        const undefinedRead = s.gone || s.v === null || c.v === null;
        return { v: undefinedRead ? null : c.v + s.v, gone: false, from: src, changed: true, bad: s.gone };
      });
      frames.push({ lanes: next, off });
      cur = next;
    }
    return frames;
  }
  let frames = compute();
  const expected = () => vals.slice(0, valid).reduce((s, x) => s + x, 0);

  const legend = h('div', { class: 'viz-legend' });
  const grid = h('div', { class: 'wl-lanes', role: 'group', 'aria-label': 'The 32 lanes of the warp' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  const warn = h('div', { class: 'wl-warn', role: 'status' });
  const controls = h('div', { class: 'tg-sliders wl-ctl' });
  let player = null, frameRef = null, cells = [];

  function mk(label, el) { return h('label', { class: 'tg-slider' }, h('span', { text: label }), el); }
  if (ctl.has('valid')) {
    const out = h('output', { class: 'tg-val', text: String(valid) });
    const inp = h('input', { type: 'range', min: 1, max: W, value: valid, 'aria-label': 'Lanes that have data', oninput: () => { valid = +inp.value; out.textContent = inp.value; changed(); } });
    controls.append(h('label', { class: 'tg-slider' }, h('span', { text: 'Elements in this warp' }), inp, out));
  }
  const choose = (label, opts, get, set) => {
    const s = h('select', { class: 'wl-select', 'aria-label': label, onchange: e => { set(e.target.value); changed(); } }, opts.map(([v, t]) => h('option', { value: v, selected: v === get() }, t)));
    controls.append(mk(label, s));
  };
  if (ctl.has('shuffle')) choose('Shuffle', [['down', 'shfl_down'], ['xor', 'shfl_xor']], () => shuffle, v => { shuffle = v; });
  if (ctl.has('order')) choose('Offsets', [['down', '16, 8, 4, 2, 1'], ['up', '1, 2, 4, 8, 16']], () => order, v => { order = v; });
  if (ctl.has('variant')) choose('Lanes without data', [['zero', 'load 0 and stay'], ['early', 'return early']], () => variant, v => { variant = v; });

  function changed() { frames = compute(); if (player) player.go(player.index); retitle(); }
  const retitle = () => { if (frameRef) frameRef.setTitleVars({ valid, empty: W - valid }); };

  function render(i) {
    const f = frames[i];
    const shuf = shuffle === 'down' ? 'shfl_down' : 'shfl_xor';
    const src = f.lanes[sel] && f.lanes[sel].from;
    cells = f.lanes.map((c, L) => {
      const cls = 'wl-lane' + (c.gone ? ' vz-out' : '') + (!c.gone && L >= valid ? ' st-idle' : '') + (c.changed ? ' vz-changed' : '') + (c.bad || c.v === null && !c.gone ? ' wl-undef' : '') +
        (L === sel ? ' vz-sel' : '') + (src === L && i > 0 && L !== sel ? ' vz-read' : '');
      const el = h('button', { type: 'button', class: cls, tabindex: L === sel ? 0 : -1, 'data-lane': L, 'data-v': c.v === null ? '?' : String(c.v), 'aria-pressed': L === sel ? 'true' : 'false',
        'aria-label': 'lane ' + L + ': ' + (c.gone ? 'has left the kernel' : c.v === null ? 'value not defined by CUDA' : 'value ' + c.v) + (c.changed && c.from != null ? ', received from lane ' + c.from : '') },
        h('span', { class: 'wl-i', text: String(L) }), h('span', { class: 'wl-v', text: c.gone ? '–' : c.v === null ? '?' : String(c.v) }),
        h('span', { class: 'wl-t', text: c.changed && c.from != null && i > 0 ? (shuffle === 'down' ? '←' : '↔') + c.from : '' }));
      el.addEventListener('click', () => { sel = L; render(player.index); });
      el.addEventListener('focus', () => { if (sel !== L) { sel = L; render(player.index); cells[L].focus({ preventScroll: true }); } });
      el.addEventListener('keydown', e => {
        const mv = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 8, ArrowUp: -8 }[e.key];
        if (mv && !e.shiftKey) { e.preventDefault(); e.stopPropagation(); sel = clamp(L + mv, 0, W - 1); render(player.index); cells[sel].focus({ preventScroll: true }); }
      });
      return el;
    });
    grid.replaceChildren(...cells);
    const goneN = f.lanes.filter(c => c.gone).length;
    legend.textContent = 'Simulated: this page computes the shuffles from the rules of CUDA. No GPU runs here. mask = 0xffffffff (all 32 lanes named). ' + valid + ' lane' + (valid === 1 ? ' has' : 's have') + ' data' +
      (valid < W ? (variant === 'zero' ? '; the other ' + (W - valid) + ' load 0 (dotted) and stay in the warp.' : '; the other ' + goneN + ' returned before the shuffles (hatched).') : '.');
    warn.textContent = goneN ? 'Undefined: the mask names ' + goneN + ' lanes that have left. CUDA does not say what any lane receives, so none of the values below can be relied on. A ? marks a lane that read directly from a lane that left, or from a ? value.' : '';
    warn.hidden = !goneN;
    // text for the selected lane
    const L = sel, c = f.lanes[L], lines = ['lane ' + L + (L < valid ? ' holds element ' + L + ' of the warp' : ' has no data')];
    if (i === 0) lines.push(c.gone ? 'It returned early and takes no part.' : 'v = ' + c.v + (L < valid ? '' : ' (loaded 0)'));
    else if (c.gone) lines.push('It returned early: it does not run the shuffle.');
    else {
      const prev = frames[i - 1].lanes[L], s = frames[i - 1].lanes[c.from];
      lines.push(shuf + '(mask, v, ' + f.off + '): lane ' + L + ' receives the v of lane ' + c.from + (shuffle === 'down' && c.from === L ? ' (its own: lane ' + (L + f.off) + ' does not exist)' : '') + '.',
        c.v === null ? 'v = ? (CUDA defines no value here)' : 'v = ' + prev.v + ' + ' + s.v + ' = ' + c.v);
    }
    const last = i === frames.length - 1;
    const l0 = frames[frames.length - 1].lanes[0];
    if (last) lines.push('Lane 0 now holds ' + (l0.v === null ? '? (not defined by CUDA)' : l0.v + (l0.v === expected() ? ', the sum of the ' + valid + ' elements. Correct.' : ' but the sum of the ' + valid + ' elements is ' + expected() + '.')));
    info.textContent = lines.join('\n');
    if (frameRef) {
      frameRef.dataset.lane0 = l0.v === null ? '?' : String(l0.v);
      frameRef.dataset.lanes = JSON.stringify(f.lanes.map(c => (c.v === null ? '?' : c.v)));
      frameRef.dataset.expected = String(expected());
    }
  }
  const describe = i => (i === 0 ? 'Start: each lane holds its own value v. Press Step for the first shuffle (offset ' + offsets()[0] + ').'
    : 'Shuffle ' + i + ' of 5, offset ' + frames[i].off + ': every lane runs v += ' + (shuffle === 'down' ? '__shfl_down_sync' : '__shfl_xor_sync') + '(0xffffffff, v, ' + frames[i].off + ').');
  const body = h('div', { class: 'viz-body' }, controls.childNodes.length ? controls : '', legend, warn, grid, info);
  frameRef = vizFrame(spec, body, { hint: 'Click a lane to follow it. Left and Right arrows step when no lane is focused; with a lane focused they move the selection.' });
  frameRef.dataset.vizSpec = JSON.stringify(spec);
  player = vizPlayer(frameRef, { steps: 5, onChange: render, text: describe });
  retitle();
  return frameRef;
});
