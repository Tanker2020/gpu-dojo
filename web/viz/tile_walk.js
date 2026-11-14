'use strict';
// tile-walk: cache hits and misses for a naive and a tiled matrix multiply, from a SIMULATED cache.
// Spec: { type, title, n: 8, tile: 4, line: 4, cacheLines: [2, 4, 8, 16, 32], defaultLines: 4 }
// The model is the one in learning/measure/cache_model.py (the browser test compares the two):
//   C = A*B with n x n floats; (n/tile)^2 blocks of tile x tile threads run one after another on one core with one cache.
//   Every thread-level load of A or B is one request. The cache is fully associative with LRU replacement; a line holds `line` floats.
//   naive: for each k every thread loads A[row][k] then B[k][col].  tiled: for each tile step every thread loads one A and one B element
//   into shared memory (later reads of the tile are not requests).
function tileWalkTrace(n, tile, mode) {
  const out = [], bb = n * n, nb = n / tile;
  for (let by = 0; by < nb; by++) for (let bx = 0; bx < nb; bx++) {
    const rounds = mode === 'naive' ? n : n / tile;
    for (let r = 0; r < rounds; r++) for (let ty = 0; ty < tile; ty++) for (let tx = 0; tx < tile; tx++) {
      const row = by * tile + ty, col = bx * tile + tx;
      const aCol = mode === 'naive' ? r : r * tile + tx, bRow = mode === 'naive' ? r : r * tile + ty;
      out.push({ m: 'A', row, col: aCol, addr: row * n + aCol, blk: by * nb + bx, round: r });
      out.push({ m: 'B', row: bRow, col, addr: bb + bRow * n + col, blk: by * nb + bx, round: r });
    }
  }
  return out;
}
/** LRU simulation of a trace. Returns per-request results [{hit, line}] and the cache contents (MRU first) after each request. */
function tileWalkSim(trace, line, capacity) {
  const lru = [];                        // most recent last
  const res = [];
  let hits = 0, misses = 0;
  for (const q of trace) {
    const ln = Math.floor(q.addr / line);
    const at = lru.indexOf(ln);
    const hit = at >= 0;
    if (hit) { lru.splice(at, 1); hits++; } else { misses++; }
    lru.push(ln);
    if (lru.length > capacity) lru.shift();
    res.push({ hit, line: ln, hits, misses, cache: lru.slice().reverse() });
  }
  return res;
}

vizRegister('tile-walk', (spec, ctx) => {
  const n = spec.n || 8, tile = spec.tile || 4, line = spec.line || 4;
  if (!Number.isInteger(n) || n < 2 || n > 16 || !Number.isInteger(tile) || tile < 1 || n % tile) throw new Error('tile-walk: "n" must be 2..16 and divisible by "tile".');
  // Wording per language. CUDA keeps its original text. Triton has programs and lanes, and where a tile of tl.dot
  // lives is the compiler's choice, so its tiled title names the tiles and tl.dot instead of shared memory.
  const NAMES = {
    cuda: { groups: 'blocks', tiled: 'Tiled: one load per tile element, reused from shared memory' },
    triton: { groups: 'programs', tiled: 'Tiled: each program loads a BLOCK_M x BLOCK_K tile of A and a BLOCK_K x BLOCK_N tile of B once per K step and reuses them inside tl.dot' },
    metal: { groups: 'threadgroups', tiled: 'Tiled: one load per tile element, reused from threadgroup memory' },
  };
  const L = NAMES[ctx.lang] || NAMES.cuda;
  const options = spec.cacheLines || [2, 4, 8, 16, 32];
  let cap = spec.defaultLines || options[1] || options[0];
  const modes = ['naive', 'tiled'];
  const traces = {}, sims = {};
  function simulate() { for (const md of modes) { traces[md] = tileWalkTrace(n, tile, md); sims[md] = tileWalkSim(traces[md], line, cap); } }
  simulate();
  const perRound = 2 * tile * tile;

  const panels = {};
  for (const md of modes) {
    const mat = (name) => {
      const g = h('div', { class: 'tw-mat', style: 'grid-template-columns: repeat(' + n + ', 1fr)', role: 'img', 'aria-label': 'Matrix ' + name });
      const cells = [];
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const e = h('div', { class: 'tw-cell' }); cells.push(e); g.append(e); }
      return { el: h('div', { class: 'tw-matbox' }, h('div', { class: 'tw-matname', text: name }), g), cells };
    };
    const A = mat('A'), B = mat('B');
    const cacheEl = h('div', { class: 'tw-cache', role: 'img' });
    const stats = h('div', { class: 'tw-stats' });
    panels[md] = { A, B, cacheEl, stats, el: h('div', { class: 'tw-panel ' + md }, h('div', { class: 'tw-ptitle', text: md === 'naive' ? 'Naive: every load goes to the cache' : L.tiled }),
      h('div', { class: 'tw-mats' }, A.el, B.el), h('div', { class: 'tw-cap', text: 'Boxed H = last request was a hit, boxed M = a miss. Cache (most recently used line first):' }), cacheEl, stats) };
  }
  const select = h('select', { class: 'viz-speed', 'aria-label': 'Cache size in lines', onchange: () => { cap = +select.value; simulate(); player.stop(); player.go(0); } },
    options.map(o => h('option', { value: o, selected: o === cap }, o + ' lines (' + o * line + ' floats)')));
  const stepSel = h('select', { class: 'viz-speed', 'aria-label': 'Step size', onchange: () => { player.stop(); player.update(); } },
    h('option', { value: 1 }, 'Step: small'), h('option', { value: perRound }, 'Step: large'));
  const extra = [h('label', { class: 'viz-speedlbl' }, 'Cache ', select), h('label', { class: 'viz-speedlbl' }, stepSel)];

  // Both kernels advance through the SAME share of their work, so they finish together and the totals can be compared:
  // one step = one request of the tiled kernel = `ratio` requests of the naive kernel.
  const ratio = traces.naive.length / traces.tiled.length;
  const maxLen = traces.tiled.length;
  const pos = { naive: 0, tiled: 0 };
  const body = h('div', { class: 'viz-body tw-body' }, h('div', { class: 'tw-sim', text: 'SIMULATED: ' + n + 'x' + n + ' matrices, ' + tile + 'x' + tile + ' tiles, cache of LRU lines holding ' + line + ' floats each, fully associative, one core runs the ' + L.groups + ' in order. Counts come from this model, not from the GPU.' }),
    h('div', { class: 'tw-panels' }, panels.naive.el, panels.tiled.el));

  const frame = vizFrame(spec, body, { badge: 'Simulated', hint: 'Keys: Left and Right arrows step, Space plays, Home restarts.',
    caption: 'Cache model: ' + n + 'x' + n + ' floats, ' + line + ' floats per line, LRU. Source: learning/measure/cache_model.py.' });
  const stepBy = () => +stepSel.value;

  function lineLabel(ln) {
    const base = ln * line, bb = n * n, m = base >= bb ? 'B' : 'A', off = m === 'B' ? base - bb : base;
    return n % line === 0 ? m + ' r' + Math.floor(off / n) + ' c' + (off % n) + '-' + (off % n + line - 1) : m + ' #' + ln;
  }
  function draw(md, upto) {      // upto = number of requests done
    const P = panels[md], tr = traces[md], sm = sims[md];
    for (const M of [P.A, P.B]) M.cells.forEach(c => { c.className = 'tw-cell'; c.textContent = ''; });
    const last = upto > 0 ? tr[upto - 1] : null, lastRes = upto > 0 ? sm[upto - 1] : null;
    if (last) {
      const blk = last.blk;
      for (let k = Math.max(0, upto - perRound * 1); k < upto; k++) {          // the current round's requests
        const q = tr[k], cell = (q.m === 'A' ? P.A : P.B).cells[q.row * n + q.col];
        cell.classList.add(sm[k].hit ? 'tw-hit' : 'tw-miss');
      }
      const lc = (last.m === 'A' ? P.A : P.B).cells[last.row * n + last.col];
      lc.classList.add('tw-last'); lc.textContent = lastRes.hit ? 'H' : 'M';
      void blk;
    }
    const cacheNow = lastRes ? lastRes.cache : [];
    P.cacheEl.setAttribute('aria-label', 'Cache holds ' + cacheNow.length + ' of ' + cap + ' lines');
    P.cacheEl.replaceChildren(...Array.from({ length: cap }, (_, k) => h('div', { class: 'tw-line' + (k < cacheNow.length ? '' : ' tw-empty'), text: k < cacheNow.length ? lineLabel(cacheNow[k]) : '-' })));
    const hits = lastRes ? lastRes.hits : 0, misses = lastRes ? lastRes.misses : 0;
    P.stats.replaceChildren(h('span', { class: 'tw-stat', text: 'Requests ' + upto + ' of ' + tr.length }), h('span', { class: 'tw-stat tw-s-hit', text: 'Hits ' + hits }), h('span', { class: 'tw-stat tw-s-miss', text: 'Misses ' + misses }),
      h('span', { class: 'tw-stat', text: upto ? 'Hit rate ' + Math.round(100 * hits / upto) + '%' : 'Hit rate -' }));
    P.el.classList.toggle('tw-done', upto >= tr.length);
  }
  const player = vizPlayer(frame, {
    steps: () => maxLen,
    extraControls: extra,
    stepBy,
    onChange: i => { pos.tiled = i; pos.naive = Math.round(i * ratio); for (const md of modes) draw(md, pos[md]); },
    text: i => {
      if (i === 0) return 'Nothing requested yet. Step to watch both kernels read A and B through a cache of ' + cap + ' lines. Both advance through the same share of their work.';
      const parts = modes.map(md => { const p = pos[md], r = sims[md][p - 1]; return md + ': ' + p + ' of ' + traces[md].length + ' requests, ' + (r ? r.hits : 0) + ' hits, ' + (r ? r.misses : 0) + ' misses'; });
      return 'Simulated, ' + Math.round(100 * i / maxLen) + '% of the work done. ' + parts.join('; ') + (i >= maxLen ? '. Both finished.' : '.');
    },
  });
  frame.tileWalk = { totals: () => Object.fromEntries(modes.map(md => [md, { requests: traces[md].length, hits: sims[md][traces[md].length - 1].hits, misses: sims[md][traces[md].length - 1].misses }])), setCache: v => { select.value = String(v); select.dispatchEvent(new Event('change')); } };
  return frame;
});
