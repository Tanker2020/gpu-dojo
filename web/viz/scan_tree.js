'use strict';
// scan-tree: how a reduction or a prefix sum combines values in rounds. Step forward and the next row appears under the others.
// Every value is computed exactly by this page from the numbers in the spec. No GPU is involved and nothing is timed.
// Spec: { type, title, mode: "reduce" | "scan" | "blocks", ... }
//   reduce: { values: [..] } or { a: [..], b: [..] } (the page multiplies them, as a dot product does),
//           slots?: 8   (a power of two; slots past the end of the data hold 0, the identity of addition),
//           threads?: 4 (adds a first phase: a block-stride loop where thread t adds columns t, t + threads, t + 2 * threads ...; then slots = threads)
//           Each round: stride = slots/2, slots/4 ... 1. Slots below the stride add the slot "stride" places to their right.
//   scan:   { values: [..] }  Hillis-Steele. Each round has a READ step (every thread reads into a register) and a WRITE step, with a barrier between them.
//   blocks: { values: [..], chunk: 4 }  Scan each chunk, take the chunk totals, scan the totals, add each total to the chunks after it.
// Labels in notes follow the language ({barrier}, {unit}).
vizRegister('scan-tree', (spec, ctx) => {
  const lang = ctx.lang;
  const mode = spec.mode;
  if (!['reduce', 'scan', 'blocks'].includes(mode)) throw new Error('scan-tree "mode" must be "reduce", "scan" or "blocks".');
  // Wording per language. CUDA keeps its original text. Triton has lanes and programs, no shared memory the user
  // manages and no barrier calls: tl.sum and tl.cumsum do the whole tree inside one call. Metal keeps the CUDA
  // wording with threadgroup names.
  const NAMES = {
    cuda: { unit: 'thread', units: 'threads', Unit: 'Thread', Units: 'Threads', group: 'block', groups: 'blocks', Group: 'Block',
            shared: 'shared memory', pos: 'slot', poss: 'slots' },
    triton: { unit: 'lane', units: 'lanes', Unit: 'Lane', Units: 'Lanes', group: 'program', groups: 'programs', Group: 'Program',
              shared: 'values', pos: 'index', poss: 'indices' },
    metal: { unit: 'thread', units: 'threads', Unit: 'Thread', Units: 'Threads', group: 'threadgroup', groups: 'threadgroups', Group: 'Threadgroup',
             shared: 'threadgroup memory', pos: 'slot', poss: 'slots' },
  };
  const L = NAMES[lang] || NAMES.cuda, isT = lang === 'triton';
  const unit = L.unit, units = L.units, Unit = L.Unit, Units = L.Units;
  const grp = L.group, grps = L.groups, Grp = L.Group;
  const pos = L.pos, poss = L.poss;
  const nums = (arr, name) => {
    if (!Array.isArray(arr) || arr.length < 2 || arr.length > 24 || !arr.every(Number.isInteger)) throw new Error('"' + name + '" must be a list of 2 to 24 whole numbers.');
    return arr;
  };
  const isPow2 = n => n >= 2 && (n & (n - 1)) === 0;
  const R = (label, cells, extra) => Object.assign({ label, cells }, extra || {});
  const C = (i, v, cls, tag, col) => ({ i, v, cls: cls || '', tag: tag || '', col: col == null ? i : col });
  const clone = rows => rows.map(r => ({ ...r, cells: r.cells.map(c => ({ ...c })) }));
  const frames = [];              // { rows, status, final? }
  let rows = [];                  // the rows that stay on screen
  const sumTo = v => v.reduce((s, x) => s + x, 0);
  /** Show the rows so far (the first frame). */
  const first = status => frames.push({ rows: clone(rows), status });
  /** Show `cur` as a new row. `marks` = { row, idxs }: outline those cells of an earlier row (the cells that are read) in this frame only. Then keep `cur`. */
  const step = (status, cur, marks) => {
    const fr = clone(rows);
    if (marks) mark(fr[marks.row], marks.idxs, 'vz-read');
    frames.push({ rows: fr.concat(clone([cur])), status });
    rows.push(cur);
    return frames[frames.length - 1];
  };
  const mark = (row, idxs, cls) => { for (const c of row.cells) if (idxs.includes(c.i)) c.cls = (c.cls + ' ' + cls).trim(); };
  const plain = row => R(row.label, row.cells.map(c => ({ ...c, cls: c.cls.replace(/vz-changed|vz-read/g, '').trim(), tag: '' })), { groups: row.groups });
  let addsTotal = 0;

  if (mode === 'reduce') {
    let vals, aRow = null, bRow = null;
    if (spec.a || spec.b) {
      const a = nums(spec.a, 'a'), b = nums(spec.b, 'b');
      if (a.length !== b.length) throw new Error('"a" and "b" must have the same length.');
      aRow = R('a', a.map((v, i) => C(i, v))); bRow = R('b', b.map((v, i) => C(i, v)));
      vals = a.map((v, i) => v * b[i]);
    } else vals = nums(spec.values, 'values');
    const T = spec.threads != null ? spec.threads : null;
    let S = spec.slots != null ? spec.slots : (T != null ? T : vals.length);
    if (T != null) { if (!isPow2(T) || T > 16) throw new Error('"threads" must be a power of two up to 16.'); S = T; }
    if (!isPow2(S) || S > 16) throw new Error('The number of slots must be a power of two up to 16 (it is ' + S + ').');
    if (T == null && vals.length > S) throw new Error('There are more values than slots.');
    const n = vals.length;
    let x;
    if (aRow) rows.push(aRow, bRow);
    if (T == null) {
      const slot = (i, changed) => (i < n ? C(i, vals[i], changed ? 'vz-changed' : '', changed ? '×' : '') : C(i, 0, 'vz-out', 'pad'));
      const padNote = n < S ? ' The ' + (S - n) + ' ' + units + ' without data (' + poss + ' ' + n + ' to ' + (S - 1) + ')' + (isT ? ' hold ' : ' store ') + '0, the identity of addition (hatched).' : '';
      if (aRow) {
        first(isT ? 'Start: there is no result yet. ' + Unit + ' t has a[t] and b[t].'
                  : 'Start: ' + pos + ' t of ' + L.shared + ' is empty. ' + Unit + ' t has a[t] and b[t].');
        step(Unit + ' t multiplies a[t] * b[t] and stores the product ' + (isT ? 'as its value.' : 'in ' + pos + ' t.') + padNote +
          (isT ? ' tl.sum does all the rounds inside one call; you do not write them.' : ' Then {barrier}: every ' + unit + ' waits until all products are stored.'),
          R('products' + (isT ? '' : ' (' + L.shared + ')'), Array.from({ length: S }, (_, i) => slot(i, true))));
      } else {
        rows.push(R('values' + (isT ? '' : ' (' + L.shared + ')'), Array.from({ length: S }, (_, i) => slot(i, false))));
        first(isT ? 'Start: ' + pos + ' t holds the value for lane t.' + padNote
                  : 'Start: ' + pos + ' t of ' + L.shared + ' holds the value of ' + unit + ' t.' + padNote);
      }
      x = Array.from({ length: S }, (_, i) => (i < n ? vals[i] : 0));
    } else {
      const inpIdx = rows.length;
      rows.push(R('columns', vals.map((v, i) => C(i, v, '', 't' + (i % T)))));
      first('Start: ' + n + ' numbers and ' + T + ' ' + units + '. ' + Unit + ' t takes columns t, t + ' + T + ', t + ' + 2 * T + ' and so on. Each column is labelled with the ' + unit + ' that takes it.');
      const priv = Array.from({ length: T }, () => 0);
      const passes = Math.ceil(n / T);
      for (let g = 0; g < passes; g++) {
        const taken = Array.from({ length: T }, (_, t) => g * T + t).filter(c => c < n);
        taken.forEach((c, t) => { priv[t] += vals[c]; });
        const cur = R((isT ? 'lane sums after pass ' : 'private sums after pass ') + (g + 1), priv.map((v, t) => C(t, v, t < taken.length ? 'vz-changed' : 'st-idle', t < taken.length ? '+c' + (g * T + t) : '')));
        const all = taken.length === T;
        step('Pass ' + (g + 1) + ' of ' + passes + ': ' + (all ? 'every ' + unit : units + ' 0 to ' + (taken.length - 1)) + (isT && !all ? ' add their' : ' adds its') + ' next column to a ' +
          (isT ? 'lane sum, a value only that lane holds' : 'private sum, a variable only that thread can see') + ' (columns ' + taken[0] + ' to ' + taken[taken.length - 1] + ').' +
          (taken.length < T ? ' ' + Units + ' ' + taken.length + ' to ' + (T - 1) + ' have no column left and add nothing.' : '') +
          (isT ? ' Lanes run together, so nothing needs to line up in this phase.' : ' No {barrier} is needed in this phase.'), cur, { row: inpIdx, idxs: taken });
      }
      x = priv.slice();
      step(isT ? 'Each lane keeps its sum as one value. tl.sum combines the values in one call; you do not write the tree.'
               : 'Each ' + unit + ' stores its private sum in its ' + pos + ' of ' + L.shared + '. Then {barrier}. From here the tree is the one from puzzle 10.',
           R(isT ? 'values' : L.shared, x.map((v, t) => C(t, v, 'vz-changed', ''))));
    }
    let rd = 0;
    for (let stride = S / 2; stride >= 1; stride /= 2) {
      rd++;
      const prev = x.slice();
      x = x.map((v, t) => (t < stride ? v + prev[t + stride] : v));
      addsTotal += stride;
      const cur = R('after stride ' + stride, x.map((v, t) => C(t, v, t < stride ? 'vz-changed' : 'st-idle', t < stride ? '+x' + (t + stride) : '')));
      const f = step('Round ' + rd + ' of ' + Math.log2(S) + ', stride ' + stride + ': ' + (stride === 1 ? unit + ' 0 adds the ' + (isT ? 'value' : pos) + ' 1 place' : units + ' 0 to ' + (stride - 1) + ' each add the ' + (isT ? 'value' : pos) + ' ' + stride + ' places') + ' to the right (' + unit + ' 0: ' + x[0] + ' = ' + prev[0] + ' + ' + prev[stride] + '). The other ' + (S - stride) + (S - stride === 1 ? ' ' + unit + ' does' : ' ' + units + ' do') + ' nothing (dimmed). ' +
        (isT ? 'This round happens inside tl.sum; you do not write it.' : 'Then {barrier}: all ' + units + ' wait before the next round.') + ' Additions so far: ' + addsTotal + '.',
        cur, { row: rows.length - 1, idxs: Array.from({ length: stride }, (_, t) => t + stride) });
      f.final = x.slice();
    }
    const last = frames[frames.length - 1];
    last.status += ' Done: ' + pos + ' 0 holds ' + x[0] + ', the sum of ' + (T != null ? 'all ' + n + ' numbers' : aRow ? 'all the products' : 'all the values') + '. ' +
      (isT ? 'tl.sum returns that one value to the program, which writes it to out[0].' : Unit + ' 0 writes it to out[0].') + ' The tree took ' + Math.log2(S) + ' rounds and ' + addsTotal + ' additions.';
  }

  if (mode === 'scan') {
    const vals = nums(spec.values, 'values'), S = vals.length;
    let x = vals.slice();
    rows.push(R('x (start)', x.map((v, i) => C(i, v))));
    first(isT ? 'Start: x holds the input, one value per lane. The goal: index t ends up holding x[0] + ... + x[t].'
              : 'Start: x holds the input in ' + L.shared + ', one ' + pos + ' per ' + unit + '. The goal: ' + pos + ' t ends up holding x[0] + ... + x[t].');
    let rd = 0;
    for (let off = 1; off < S; off *= 2) {
      rd++;
      const add = x.map((v, t) => (t >= off ? x[t - off] : 0));
      const regRow = R('read: add = x[t - ' + off + ']', x.map((v, t) => (t >= off ? C(t, add[t], 'vz-read', 'reg') : C(t, '–', 'st-idle', ''))));
      const fr = clone(rows); mark(fr[fr.length - 1], Array.from({ length: S - off }, (_, t) => t), 'vz-read');
      frames.push({ rows: fr.concat(clone([regRow])), status: 'Round ' + rd + ', offset ' + off + ', READ: ' + units + ' ' + off + ' to ' + (S - 1) + ' each read the ' +
        (isT ? 'value ' + off + (off === 1 ? ' place' : ' places') : pos + ' ' + off + ' places') + ' to their left into ' +
        (isT ? 'a temporary variable. No value is written yet.' : 'a register. No ' + pos + ' is written yet.') +
        (isT ? ' tl.cumsum does all the rounds inside one call; you do not write them.' : ' Then {barrier}: nobody may write before everybody has read.') });
      const nx = x.map((v, t) => (t >= off ? v + add[t] : v));
      addsTotal += S - off;
      const cur = R('x after offset ' + off, nx.map((v, t) => C(t, v, t >= off ? 'vz-changed' : 'st-idle', t >= off ? '+' + add[t] : '')));
      const f = step('Round ' + rd + ', offset ' + off + ', WRITE: ' + units + ' ' + off + ' to ' + (S - 1) + ' each add their ' + (isT ? 'saved value' : 'register') + ' to their own ' + pos + ' (' + unit + ' ' + off + ': ' + nx[off] + ' = ' + x[off] + ' + ' + add[off] + '). ' +
        (isT ? 'tl.cumsum does all the rounds inside one call; you do not write them.' : 'Then {barrier}: the next round reads these new values.') + ' Additions so far: ' + addsTotal + '.', cur);
      f.final = nx.slice();
      x = nx;
    }
    frames[frames.length - 1].status += isT
      ? ' Done: every ' + pos + ' holds its prefix sum. tl.cumsum did its ' + rd + ' rounds and ' + addsTotal + ' additions inside one call. One lane looping over the array needs ' + (S - 1) + ' additions, one after the other.'
      : ' Done: every ' + pos + ' holds its prefix sum. ' + rd + ' rounds, ' + (2 * rd) + ' barriers and ' + addsTotal + ' additions. One ' + unit + ' looping over the array needs ' + (S - 1) + ' additions, one after the other.';
  }

  if (mode === 'blocks') {
    const vals = nums(spec.values, 'values');
    const CH = spec.chunk;
    if (!Number.isInteger(CH) || CH < 2 || CH > 8) throw new Error('"chunk" must be a whole number from 2 to 8.');
    const nb = Math.ceil(vals.length / CH), N = nb * CH;
    const padded = Array.from({ length: N }, (_, i) => (i < vals.length ? vals[i] : 0));
    const chunkOf = i => Math.floor(i / CH);
    const cellsOf = (arr, cls, tagf) => arr.map((v, i) => C(i, v, (i >= vals.length ? 'vz-out ' : '') + (typeof cls === 'function' ? cls(i) : cls || ''), tagf ? tagf(i) : ''));
    rows.push(R('input', cellsOf(padded), { groups: CH }));
    first('Start: ' + vals.length + ' numbers split into ' + nb + ' chunks of ' + CH + (N > vals.length ? ' (the last chunk is padded with 0, hatched)' : '') +
      (isT ? '. One program handles each chunk, and a program cannot see the other programs\' results while they run.'
           : '. One ' + grp + ' handles each chunk, and a ' + grp + ' cannot see the other ' + grps + '.'));
    const scanned = [];
    for (let b = 0; b < nb; b++) { let s = 0; for (let k = 0; k < CH; k++) { s += padded[b * CH + k]; scanned.push(s); } }
    step('Kernel 1 (' + nb + ' ' + grps + '): every ' + grp + ' scans its own chunk' + (isT ? ' with tl.cumsum.' : ', as in puzzle 12.') + ' Its last value is the total of its chunk.', R('1. scan each chunk', cellsOf(scanned, 'vz-changed'), { groups: CH }));
    const ends = Array.from({ length: nb }, (_, b) => b * CH + CH - 1);
    const totals = ends.map(i => scanned[i]);
    step('Kernel 1 also writes the last value of each chunk to an array of chunk totals (the dashed cells in the row above). The array has one entry per ' + grp + ', so it is short.',
      R('2. chunk totals', totals.map((v, b) => C(b, v, 'vz-changed', '', ends[b])), { groups: CH }), { row: 1, idxs: ends });
    const scTot = []; { let s = 0; for (const t of totals) { s += t; scTot.push(s); } }
    step('Kernel 2 (one ' + grp + '): scan the ' + nb + ' totals with the same kernel. Entry b is now the sum of everything up to the end of chunk b.',
      R('3. scan the totals', scTot.map((v, b) => C(b, v, 'vz-changed', '', ends[b])), { groups: CH }));
    const out = padded.map((_, i) => scanned[i] + (chunkOf(i) > 0 ? scTot[chunkOf(i) - 1] : 0));
    const f = step('Kernel 3 (add_offsets): ' + grp + ' b > 0 adds entry b - 1 of the scanned totals (dashed) to every number of its chunk. ' + Grp + ' 0 adds nothing.',
      R('4. add the total before it', cellsOf(out, i => (chunkOf(i) > 0 ? 'vz-changed' : 'st-idle'), i => (chunkOf(i) > 0 ? '+' + scTot[chunkOf(i) - 1] : '')), { groups: CH }),
      { row: 3, idxs: Array.from({ length: nb - 1 }, (_, b) => b) });
    const ok = out.slice(0, vals.length).every((v, i) => v === sumTo(vals.slice(0, i + 1)));
    f.status += ' Check: the result ' + (ok ? 'equals' : 'does NOT equal') + ' a plain running sum of the input, computed separately by the page.';
    f.final = out.slice(0, vals.length);
  }

  // ---------------------------------------------------------------- drawing
  const note = 'Simulated: this page computes the values step by step from the algorithm. No GPU is involved and nothing is timed.' +
    (isT ? (mode === 'reduce' ? ' tl.sum does all the rounds inside one call; you do not write them.'
                             : mode === 'scan' ? ' tl.cumsum does all the rounds inside one call; you do not write them.'
                                               : ' Each kernel is one launch; inside a program, tl.cumsum does its rounds in one call.')
         : (mode === 'reduce' ? ' The order of the additions inside one round does not matter, because a barrier separates the rounds.' : ''));
  const holder = h('div', { class: 'st-rows', role: 'group', 'aria-label': 'Rows of values, one row per step' });
  const body = h('div', { class: 'viz-body' }, h('div', { class: 'viz-legend', text: note }), holder);
  const frame = vizFrame(spec, body, { hint: 'Keys: Left and Right arrows step, Space plays, Home restarts.' });
  frame.dataset.vizSpec = JSON.stringify(spec);

  const ALLCOLS = Math.max(...frames.map(f => Math.max(...f.rows.map(r => Math.max(...r.cells.map(c => c.col + 1))))));
  function render(i) {
    const f = frames[i];
    const cols = ALLCOLS;
    holder.replaceChildren(...f.rows.map((r, ri) => {
      const isCur = i > 0 && ri === f.rows.length - 1;
      const grid = h('div', { class: 'st-cells', style: 'grid-template-columns: repeat(' + cols + ', minmax(0, 1fr))' });
      const g = r.groups || 0;
      for (const c of r.cells) {
        const el = h('div', { class: 'st-cell ' + c.cls + (g && c.col % g === 0 && c.col > 0 ? ' st-chunk' : ''), 'data-i': c.i, 'data-v': String(c.v), style: 'grid-column: ' + (c.col + 1),
          title: r.label + ', ' + (r.cells.length > 1 ? pos + ' ' + c.i + ': ' : '') + c.v + (c.tag ? ' (' + c.tag + ')' : '') },
          h('span', { class: 'st-i', text: String(c.i) }), h('span', { class: 'st-v', text: String(c.v) }), h('span', { class: 'st-t', text: c.tag }));
        grid.append(el);
      }
      return h('div', { class: 'st-row' + (isCur ? ' st-cur' : ''), 'data-row': ri }, h('div', { class: 'st-label', text: r.label }), grid);
    }));
    frame.dataset.lastRow = JSON.stringify(f.rows[f.rows.length - 1].cells.map(c => c.v));
    frame.dataset.rowCount = String(f.rows.length);
    frame.dataset.adds = i === frames.length - 1 ? String(addsTotal) : '';
  }
  const describe = i => (i === 0 ? '' : 'Step ' + i + ' of ' + (frames.length - 1) + '. ') + vizL(frames[i].status, lang);
  vizPlayer(frame, { steps: frames.length - 1, onChange: render, text: describe });
  return frame;
});
