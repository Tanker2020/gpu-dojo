'use strict';
// softmax-numerics: softmax of a short row of scores in 32-bit float, without and with subtracting the maximum, for a shift s added to every score.
// The page computes every value with Math.fround after each operation (float32 rounding, overflow to inf, underflow to 0, inf / inf = nan). It says "Simulated".
// The measured rows (the same softmax run on the GPU, read back) come from the lesson's data.json: "data": "numerics" -> { rows: [{shift, exp, sum, plain, max, stable}] }.
// When the shift is one of the measured shifts the page shows the GPU values next to its own; the browser test compares them.
// Spec: { type, title, row?: [1, 2, 3], shift?: 0, min?: -200, max?: 200, data?: "numerics" }.  Play steps through the measured shifts.
vizRegister('softmax-numerics', (spec, ctx) => {
  const row = spec.row || [1, 2, 3];
  if (!Array.isArray(row) || row.length < 2 || row.length > 4 || !row.every(Number.isInteger)) throw new Error('"row" must be 2 to 4 whole numbers.');
  const lo = spec.min != null ? spec.min : -200, hi = spec.max != null ? spec.max : 200;
  let shift = spec.shift || 0;
  const meas = spec.data ? (ctx.data[spec.data] || {}).rows : null;
  if (spec.data && !Array.isArray(meas)) throw new Error('softmax-numerics needs "data" naming a measurement with "rows"; "' + spec.data + '" was not found in this lesson\'s data.json.');
  // Step visits the shifts that were run on the GPU: 0 first, then upwards (overflow), then downwards from -10 (underflow)
  const stops = meas ? [...meas.map(r => r.shift).filter(s => s >= 0).sort((a, b) => a - b), ...meas.map(r => r.shift).filter(s => s < 0).sort((a, b) => b - a)] : [shift];
  if (meas) shift = stops[0];
  const f = Math.fround;
  const FLOAT_MAX = 3.4028235e38, MIN_NORMAL = 1.17549435e-38;
  const num = v => (v === 'nan' ? NaN : v === 'inf' ? Infinity : v === '-inf' ? -Infinity : v);
  const fmt = v => (Number.isNaN(v) ? 'nan' : v === Infinity ? 'inf' : v === -Infinity ? '-inf' : v === 0 ? '0' : Math.abs(v) < MIN_NORMAL ? v.toExponential(2) + ' (denormal)' : Math.abs(v) >= 1e6 || Math.abs(v) < 1e-3 ? v.toExponential(5) : String(+v.toPrecision(7)));
  function calc(s) {
    const x = row.map(v => f(v + s));
    const soft = (xs) => { const e = xs.map(v => f(Math.exp(v))); let sum = 0; e.forEach(v => { sum = f(sum + v); }); return { e, sum, out: e.map(v => f(v / sum)) }; };
    const plain = soft(x), m = Math.max(...x), sx = x.map(v => f(v - m)), stable = soft(sx);
    return { x, plain, m, sx, stable };
  }
  const verdict = (out, ref) => {
    if (out.some(v => !Number.isFinite(v))) return 'wrong: ' + out.filter(v => !Number.isFinite(v)).length + ' of ' + out.length + ' outputs are not numbers (' + [...new Set(out.filter(v => !Number.isFinite(v)).map(fmt))].join(', ') + ')';
    const err = Math.max(...out.map((v, k) => Math.abs(v - ref[k]) - 1e-4 * Math.abs(ref[k])));
    return err <= 1e-6 ? 'correct (within the puzzle\'s tolerance)' : 'wrong: the outputs differ from the true softmax by more than the puzzle allows';
  };
  const controls = h('div', { class: 'tg-sliders' });
  const out = h('output', { class: 'tg-val' });
  const slider = h('input', { type: 'range', min: lo, max: hi, value: shift, 'aria-label': 'Shift s added to every score', oninput: () => { shift = +slider.value; redraw(); if (player) player.update(); } });
  controls.append(h('label', { class: 'tg-slider' }, h('span', { text: 'Shift s' }), slider, out));
  const legend = h('div', { class: 'viz-legend' });
  const panelsEl = h('div', { class: 'sn-panels' });
  const gpuEl = h('div', { class: 'sn-gpu', role: 'status' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  let player = null, frameRef = null;

  function table(rows) {
    return h('div', { class: 'sn-table' }, rows.map(([name, vals, cls]) => h('div', { class: 'sn-row' + (cls ? ' ' + cls : '') },
      h('div', { class: 'sn-name', text: name }), h('div', { class: 'sn-vals' }, vals.map(v => h('span', { class: 'sn-v' + (typeof v === 'number' && !Number.isFinite(v) ? ' sn-bad' : ''), text: typeof v === 'string' ? v : fmt(v) }))))));
  }
  function redraw() {
    out.textContent = String(shift);
    const c = calc(shift), ref = calc(0).stable.out;
    const vp = verdict(c.plain.out, ref), vs = verdict(c.stable.out, ref);
    legend.textContent = 'Simulated: this page rounds to 32-bit float after every operation, as the kernel does. The scores are ' + row.join(', ') + ' plus s. Largest float: 3.4e38. Smallest normal float: 1.2e-38.';
    panelsEl.replaceChildren(
      h('div', { class: 'sn-panel' + (vp.startsWith('wrong') ? ' sn-wrong' : ' sn-right') }, h('div', { class: 'sn-title', text: 'Without subtracting the maximum' }),
        table([['score x', c.x.map(v => String(v))], ['exp(x)', c.plain.e], ['sum', [c.plain.sum]], ['exp(x) / sum', c.plain.out]]), h('div', { class: 'sn-verdict', text: vp })),
      h('div', { class: 'sn-panel' + (vs.startsWith('wrong') ? ' sn-wrong' : ' sn-right') }, h('div', { class: 'sn-title', text: 'Subtracting the maximum first' }),
        table([['x - max', c.sx.map(v => String(v))], ['exp(x - max)', c.stable.e], ['sum', [c.stable.sum]], ['exp / sum', c.stable.out]]), h('div', { class: 'sn-verdict', text: vs })));
    const g = meas && meas.find(r => r.shift === shift);
    if (g) {
      gpuEl.hidden = false;
      gpuEl.textContent = 'Same row on the GPU (read back, 32-bit float): without the maximum ' + g.plain.map(v => fmt(num(v))).join(', ') + '; with it ' + g.stable.map(v => fmt(num(v))).join(', ') + '.';
    } else { gpuEl.hidden = false; gpuEl.textContent = meas ? 'No GPU run for s = ' + shift + '. Press Step to visit the shifts that were run on the GPU.' : ''; }
    const notes = [];
    if (c.x.some(v => Math.exp(v) > FLOAT_MAX)) notes.push('exp(x) is larger than 3.4e38 for at least one score, so float arithmetic gives inf. Then inf / inf is nan.');
    if (c.plain.e.some(v => v !== 0 && v < MIN_NORMAL) && c.plain.e.every(v => Number.isFinite(v))) notes.push('exp(x) is smaller than the smallest normal float for at least one score: it keeps fewer digits (denormal), or is 0.');
    if (c.plain.sum === 0) notes.push('Every exp(x) rounded to 0, so the sum is 0 and 0 / 0 is nan.');
    if (!notes.length) notes.push('Nothing overflows or underflows at this shift.');
    info.textContent = notes.join('\n');
    if (frameRef) {
      frameRef.dataset.shift = String(shift);
      const s = v => (Number.isNaN(v) ? 'nan' : v === Infinity ? 'inf' : v === -Infinity ? '-inf' : v);
      frameRef.dataset.plain = JSON.stringify(c.plain.out.map(s)); frameRef.dataset.stable = JSON.stringify(c.stable.out.map(s));
      frameRef.dataset.exp = JSON.stringify(c.plain.e.map(s)); frameRef.dataset.sum = JSON.stringify(s(c.plain.sum));
    }
  }
  const describe = () => 'Shift s = ' + shift + (meas ? (stops.includes(shift) ? ' (run on the GPU: ' + (stops.indexOf(shift) + 1) + ' of ' + stops.length + ' shifts)' : ' (not run on the GPU)') : '');
  const body = h('div', { class: 'viz-body' }, controls, legend, panelsEl, gpuEl, info);
  frameRef = vizFrame(spec, body, { badge: 'Simulated', hint: 'Move the slider, or press Step to visit the shifts that were also run on the GPU.' });
  frameRef.dataset.vizSpec = JSON.stringify(spec);
  player = vizPlayer(frameRef, { steps: Math.max(1, stops.length - 1), onChange: i => { shift = stops[i]; slider.value = String(shift); redraw(); }, text: describe });
  redraw();
  return frameRef;
});
