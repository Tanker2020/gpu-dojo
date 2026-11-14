'use strict';
// memory-access: the addresses that the 32 lanes of ONE warp use for each memory instruction of a matrix transpose, and what they cost.
// Global memory is served in 32-byte sectors; shared memory has 32 banks of 4 bytes. The page computes the addresses from the formulas of the three
// kernels and counts sectors and bank passes exactly. Nothing is timed and nothing is simulated: it is address arithmetic.
// Spec: { type, title, n?: 4096 (the matrix is n x n floats, a power of two >= 64), kernel?: "naive" | "tiled" | "padded", controls?: ["kernel"] }
// The warp shown is threadIdx.y = 0, loop step j = 0, block (blockIdx.x, blockIdx.y) = (2, 3). Steps: one instruction at a time.
vizRegister('memory-access', (spec, ctx) => {
  const n = spec.n || 4096, T = 32, BX = 2, BY = 3, TY = 0, J = 0;
  if (!Number.isInteger(n) || n < 64 || (n & (n - 1)) !== 0) throw new Error('"n" must be a power of two of at least 64.');
  const ctl = new Set(spec.controls || []);
  let kernel = ['naive', 'tiled', 'padded'].includes(spec.kernel) ? spec.kernel : 'naive';
  const lanes = [...Array(T).keys()];
  const KCODE = {
    naive: ['out[col * rows + row] = in[row * cols + col];'],
    tiled: ['tile[ty + j][tx] = in[row * cols + col];', 'out[out_row * rows + out_col] = tile[tx][ty + j];'],
  };
  function instrs() {
    const row = BY * T + TY + J, col = lane => BX * T + lane;
    const W = kernel === 'padded' ? T + 1 : T;
    const gl = (idx, label, code) => ({ space: 'global', label, code, addrs: lanes.map(idx) });
    const sh = (idx, label, code) => ({ space: 'shared', label, code, addrs: lanes.map(idx) });
    const load = gl(L => row * n + col(L), 'Global load', 'in[row * cols + col]');
    if (kernel === 'naive') return [load, gl(L => col(L) * n + row, 'Global store', 'out[col * rows + row]')];
    const outRow = BX * T + TY + J, outCol = L => BY * T + L;
    return [load, sh(L => (TY + J) * W + L, 'Shared store', 'tile[ty + j][tx]'), sh(L => L * W + (TY + J), 'Shared load', 'tile[tx][ty + j]'), gl(L => outRow * n + outCol(L), 'Global store', 'out[out_row * rows + out_col]')];
  }
  function analyse(ins) {
    if (ins.space === 'global') {
      const sec = ins.addrs.map(a => Math.floor(a * 4 / 32)), distinct = [...new Set(sec)].sort((a, b) => a - b);
      const boxes = distinct.map(s => ({ label: String(sec.filter(x => x === s).length), title: 'sector ' + s + ': ' + sec.filter(x => x === s).length + ' lanes' }));
      return { sectors: distinct.length, groups: sec.map(s => distinct.indexOf(s)), boxes, passes: null };
    }
    const bank = ins.addrs.map(a => a % 32), cnt = Array(32).fill(0); bank.forEach(b => { cnt[b]++; });
    return { sectors: null, groups: bank, boxes: cnt.map((c, b) => ({ label: String(c), title: 'bank ' + b + ': ' + c + ' lanes', busy: c > 1 })), passes: Math.max(...cnt) };
  }
  let list = instrs();
  const controls = h('div', { class: 'tg-sliders wl-ctl' });
  if (ctl.has('kernel')) controls.append(h('label', { class: 'tg-slider' }, h('span', { text: 'Kernel' }), h('select', { class: 'wl-select', 'aria-label': 'Kernel',
    onchange: e => { kernel = e.target.value; list = instrs(); player.go(Math.min(player.index, list.length)); } },
    [['naive', 'naive: write straight to out'], ['tiled', 'tiled: tile[32][32]'], ['padded', 'tiled: tile[32][33]']].map(([v, t]) => h('option', { value: v, selected: v === kernel }, t)))));
  const legend = h('div', { class: 'viz-legend' });
  const code = h('pre', { class: 'g2-code' });
  const lanesEl = h('div', { class: 'wl-lanes ma-lanes', role: 'group', 'aria-label': 'The 32 lanes of the warp' });
  const boxCap = h('div', { class: 'viz-cap' });
  const boxesEl = h('div', { class: 'ma-boxes', role: 'group' });
  const verdict = h('div', { class: 'wl-warn ma-verdict', role: 'status' });
  const info = h('pre', { class: 'viz-info', 'aria-live': 'polite' });
  let player = null, frameRef = null;

  function render(i) {
    legend.textContent = 'Address arithmetic, not a timing: the matrix is ' + n + ' x ' + n + ' floats; this is the warp with threadIdx.y = 0, j = 0 of block (' + BX + ', ' + BY + '). Lane = threadIdx.x.';
    code.textContent = (KCODE[kernel === 'naive' ? 'naive' : 'tiled']).join('\n') + (kernel === 'padded' ? '\n// tile is declared tile[32][33]' : kernel === 'tiled' ? '\n// tile is declared tile[32][32]' : '');
    if (i === 0) {
      lanesEl.replaceChildren(...lanes.map(L => h('div', { class: 'wl-lane ma-lane st-idle', role: 'img', 'aria-label': 'lane ' + L }, h('span', { class: 'wl-i', text: String(L) }), h('span', { class: 'wl-v', text: '' }), h('span', { class: 'wl-t', text: '' }))));
      boxCap.textContent = ''; boxesEl.replaceChildren(); verdict.hidden = true;
      info.textContent = 'This kernel runs ' + list.length + ' memory instruction' + (list.length > 1 ? 's' : '') + ' per warp: ' + list.map(x => x.label.toLowerCase()).join(', ') + '. Press Step to look at them one by one.';
      if (frameRef) { frameRef.dataset.instr = ''; frameRef.dataset.sectors = ''; frameRef.dataset.passes = ''; frameRef.dataset.addrs = '[]'; }
      return;
    }
    const ins = list[i - 1], a = analyse(ins), glob = ins.space === 'global';
    lanesEl.replaceChildren(...lanes.map(L => h('div', { class: 'wl-lane ma-lane ma-g' + (a.groups[L] % 4) + (glob ? '' : (a.boxes[a.groups[L]].busy ? ' wl-undef' : '')), role: 'img',
      'aria-label': 'lane ' + L + (glob ? ' sector group ' + a.groups[L] : ' bank ' + a.groups[L]) },
      h('span', { class: 'wl-i', text: String(L) }), h('span', { class: 'wl-v', text: String(glob ? ins.addrs[L] : ins.addrs[L]) }), h('span', { class: 'wl-t', text: glob ? 's' + a.groups[L] : 'bank ' + a.groups[L] }))));
    boxCap.textContent = glob ? 'The ' + a.sectors + ' sector' + (a.sectors > 1 ? 's' : '') + ' of 32 bytes that this instruction touches (the number is how many lanes use that sector)' : 'The 32 banks of shared memory (the number is how many lanes read or write in that bank)';
    boxesEl.replaceChildren(...a.boxes.map(b => h('div', { class: 'ma-box' + (b.busy ? ' wl-undef' : ''), title: b.title, role: 'img', 'aria-label': b.title }, b.label)));
    verdict.hidden = false;
    verdict.className = 'wl-warn ma-verdict' + ((glob ? a.sectors > 4 : a.passes > 1) ? '' : ' ma-ok');
    verdict.textContent = glob ? (a.sectors === 4 ? 'Coalesced: 128 bytes wanted, 4 sectors = 128 bytes fetched.' : 'Strided: 128 bytes wanted, ' + a.sectors + ' sectors = ' + (a.sectors * 32) + ' bytes fetched (' + (Math.round(1280000 / (a.sectors * 32)) / 100) + ' percent useful).')
      : (a.passes === 1 ? 'No bank conflict: all 32 lanes use different banks, one pass.' : 'Bank conflict: the busiest bank is used by ' + a.passes + ' lanes with different words, so the access takes ' + a.passes + ' passes.');
    info.textContent = ins.label + ': ' + ins.code + '\nLane t uses ' + (glob ? 'element index' : 'word index') + ' ' + ins.addrs[0] + ', ' + ins.addrs[1] + ', ' + ins.addrs[2] + ' ... for t = 0, 1, 2 ...' +
      (glob ? '\nSector = floor(index * 4 / 32).' : '\nBank = word index mod 32.');
    if (frameRef) { frameRef.dataset.instr = ins.label + ' ' + ins.code; frameRef.dataset.sectors = glob ? String(a.sectors) : ''; frameRef.dataset.passes = glob ? '' : String(a.passes); frameRef.dataset.addrs = JSON.stringify(ins.addrs); frameRef.dataset.kernel = kernel; }
  }
  const describe = i => (i === 0 ? 'Start: press Step to look at the first memory instruction.' : 'Instruction ' + i + ' of ' + list.length + ': ' + list[i - 1].label + ', ' + list[i - 1].code);
  const body = h('div', { class: 'viz-body' }, controls.childNodes.length ? controls : '', legend, code, lanesEl, boxCap, boxesEl, verdict, info);
  frameRef = vizFrame(spec, body, {});
  frameRef.dataset.vizSpec = JSON.stringify(spec);
  player = vizPlayer(frameRef, { steps: () => list.length, onChange: render, text: describe });
  return frameRef;
});
