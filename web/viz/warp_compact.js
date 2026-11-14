'use strict';
// warp-compact: two warps keep their positive numbers and pack them into one output array, with ballot, popcount and an atomic counter.
// The page computes every mask, rank, base and slot from the rules of __ballot_sync and __popc (it does not run on a GPU, nothing is timed). It says "Simulated".
// Spec: { type, title, values: [64 whole numbers] (warp 0 = the first 32, warp 1 = the next 32; a number is kept when it is > 0),
//         level?: "warp" | "block" (how the slots are reserved), first?: 0 | 1 (which warp reaches the counter first, "warp" level only),
//         controls?: ["level", "first"] }
// level "warp":  the lowest kept lane of each warp does base = atomicAdd(count, popc(mask)) and shuffles base to its warp. Two atomics.
// level "block": the two warp counts go to shared memory, one thread turns them into offsets and does ONE atomicAdd for the block. Warp 0 always comes first.
vizRegister('warp-compact', (spec, ctx) => {
  const W = 32;
  const vals = spec.values;
  if (!Array.isArray(vals) || vals.length !== 2 * W || !vals.every(Number.isInteger)) throw new Error('warp-compact needs "values": a list of exactly 64 whole numbers.');
  const ctl = new Set(spec.controls || []);
  let level = spec.level === 'block' ? 'block' : 'warp', first = spec.first === 1 ? 1 : 0;
  const popc = x => { let n = 0; x = x >>> 0; while (x) { n += x & 1; x >>>= 1; } return n; };
  const low = L => (L === 0 ? 0 : (0xffffffff >>> (W - L)));
  const hex = m => '0x' + (m >>> 0).toString(16).padStart(8, '0');

  function compute() {
    const warps = [0, 1].map(w => {
      const a = vals.slice(W * w, W * w + W), keep = a.map(v => v > 0);
      let mask = 0; keep.forEach((k, L) => { if (k) mask |= (1 << L); });
      return { a, keep, mask: mask >>> 0, count: popc(mask), rank: a.map((v, L) => (keep[L] ? popc(mask & low(L)) : null)) };
    });
    let counter = 0; const bases = [0, 0], log = [];
    if (level === 'warp') {
      for (const w of (first === 0 ? [0, 1] : [1, 0])) {
        bases[w] = counter; log.push('warp ' + w + ': base = atomicAdd(count, ' + warps[w].count + ') returns ' + counter + '; count becomes ' + (counter + warps[w].count));
        counter += warps[w].count;
      }
    } else {
      bases[0] = 0; bases[1] = warps[0].count; log.push('thread 0 turns the counts ' + warps[0].count + ' and ' + warps[1].count + ' into offsets 0 and ' + warps[0].count + ', then does ONE atomicAdd(count, ' + (warps[0].count + warps[1].count) + ') that returns 0');
      counter = warps[0].count + warps[1].count;
    }
    const out = Array(2 * W).fill(null);
    warps.forEach((wp, w) => wp.rank.forEach((r, L) => { if (r !== null) { wp.slot = wp.slot || []; wp.slot[L] = bases[w] + r; out[bases[w] + r] = { v: wp.a[L], w, L }; } }));
    return { warps, bases, counter, out, log, atomics: level === 'warp' ? 2 : 1 };
  }
  let R = compute();

  const controls = h('div', { class: 'tg-sliders wl-ctl' });
  const mk = (label, el) => h('label', { class: 'tg-slider' }, h('span', { text: label }), el);
  const choose = (label, opts, get, set) => controls.append(mk(label, h('select', { class: 'wl-select', 'aria-label': label,
    onchange: e => { set(e.target.value); R = compute(); player.go(player.index); } }, opts.map(([v, t]) => h('option', { value: v, selected: String(v) === String(get()) }, t)))));
  if (ctl.has('level')) choose('Reserve slots with', [['warp', 'one atomic per warp'], ['block', 'one atomic per block']], () => level, v => { level = v; });
  if (ctl.has('first')) choose('Warp that reaches the counter first', [[0, 'warp 0'], [1, 'warp 1']], () => first, v => { first = +v; });

  const legend = h('div', { class: 'viz-legend' });
  const panels = [0, 1].map(w => ({ head: h('div', { class: 'wc-head' }), cells: h('div', { class: 'wc-lanes', role: 'group', 'aria-label': 'The 32 lanes of warp ' + w }) }));
  const outEl = h('div', { class: 'wc-out', role: 'group', 'aria-label': 'The output array' });
  const outHead = h('div', { class: 'viz-cap' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  let player = null, frameRef = null;

  function render(i) {
    const st = ['Start', 'Ballot', 'Rank', 'Reserve', 'Write'][i];
    legend.textContent = 'Simulated: this page computes the masks, ranks and slots from the rules of __ballot_sync and __popc. No GPU runs here. A number is kept when it is greater than 0.';
    panels.forEach((p, w) => {
      const wp = R.warps[w];
      p.head.textContent = 'Warp ' + w + (i >= 1 ? '   mask = ' + hex(wp.mask) + '   popc(mask) = ' + wp.count : '') + (i >= 3 ? '   base = ' + R.bases[w] : '');
      p.cells.replaceChildren(...wp.a.map((v, L) => {
        const k = wp.keep[L];
        const note = i === 0 ? (k ? 'keep' : 'drop') : i === 1 ? 'bit ' + (k ? 1 : 0) : i === 2 ? (k ? 'r=' + wp.rank[L] : '-') : i === 3 ? (k ? 'r=' + wp.rank[L] : '-') : (k ? 'slot ' + wp.slot[L] : '-');
        const cls = 'wl-lane wc-lane' + (k ? '' : ' st-idle') + (i >= 2 && k ? ' vz-changed' : '');
        return h('div', { class: cls, 'data-lane': L, 'data-warp': w, role: 'img', 'aria-label': 'warp ' + w + ' lane ' + L + ' holds ' + v + ', ' + (k ? 'kept' : 'dropped') + ', ' + note },
          h('span', { class: 'wl-i', text: String(L) }), h('span', { class: 'wl-v', text: String(v) }), h('span', { class: 'wl-t', text: note }));
      }));
    });
    outHead.textContent = 'Output array, ' + (i >= 4 ? R.counter + ' slots written (count = ' + R.counter + ')' : 'not written yet');
    outEl.replaceChildren(...R.out.map((o, s) => {
      const filled = i >= 4 && o && s < R.counter;
      return h('div', { class: 'wl-lane wc-slot' + (filled ? ' vz-changed' : ' st-idle'), role: 'img', 'aria-label': 'slot ' + s + (filled ? ' holds ' + o.v + ' from warp ' + o.w + ' lane ' + o.L : ' empty') },
        h('span', { class: 'wl-i', text: String(s) }), h('span', { class: 'wl-v', text: filled ? String(o.v) : '·' }), h('span', { class: 'wl-t', text: filled ? 'w' + o.w + ' l' + o.L : '' }));
    }));
    const lines = [];
    if (i === 0) lines.push('Each of the 64 threads holds one number and decides keep = (number > 0).');
    if (i === 1) lines.push('__ballot_sync(0xffffffff, keep) gives every lane of a warp the same 32-bit word: bit L is lane L\'s vote.', ...R.warps.map((wp, w) => 'warp ' + w + ': mask ' + hex(wp.mask) + ', popc = ' + wp.count + ' numbers kept'));
    if (i === 2) lines.push('rank = popc(mask & ((1 << lane) - 1)): how many lower lanes of the same warp keep their number. No memory is touched.');
    if (i === 3) lines.push(level === 'warp' ? 'Each warp reserves its slots with one atomicAdd; the order in which the warps reach the counter decides who comes first.' : 'One atomicAdd for the whole block. The warp offsets come from the two counts, so warp 0 is always first.', ...R.log);
    if (i === 4) lines.push('Every kept lane writes out[base + rank]. Slots written: ' + R.counter + ', atomics used: ' + R.atomics + '.', 'Order: ' + R.out.slice(0, R.counter).map(o => o.v + '(w' + o.w + ')').join(' '));
    info.textContent = lines.join('\n');
    if (frameRef) {
      frameRef.dataset.masks = JSON.stringify(R.warps.map(wp => hex(wp.mask)));
      frameRef.dataset.ranks = JSON.stringify(R.warps.flatMap(wp => wp.rank));
      frameRef.dataset.bases = JSON.stringify(R.bases);
      frameRef.dataset.out = JSON.stringify(R.out.slice(0, R.counter).map(o => o.v));
      frameRef.dataset.counter = String(R.counter);
      frameRef.dataset.atomics = String(R.atomics);
      frameRef.dataset.phase = st;
    }
  }
  const describe = i => ['Start: each thread holds one number. Press Step for the ballot.', 'Step 1 of 4, ballot: every warp turns its votes into one mask.', 'Step 2 of 4, rank: each kept lane counts the kept lanes below it.',
    'Step 3 of 4, reserve: ' + (level === 'warp' ? 'one atomic per warp.' : 'one atomic for the block.'), 'Step 4 of 4, write: every kept lane stores its number at base + rank.'][i];
  const body = h('div', { class: 'viz-body' }, controls.childNodes.length ? controls : '', legend,
    ...panels.map(p => h('div', { class: 'wc-panel' }, p.head, p.cells)), outHead, outEl, info);
  frameRef = vizFrame(spec, body, { badge: 'Simulated' });
  frameRef.dataset.vizSpec = JSON.stringify(spec);
  player = vizPlayer(frameRef, { steps: 4, onChange: render, text: describe });
  return frameRef;
});
