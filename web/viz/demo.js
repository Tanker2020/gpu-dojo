'use strict';
// #/viz-demo: every visual component with the real measurements of the pilot lessons, for review. Not part of any lesson.
const VIZ_DEMO = [
  ['thread-grid', 'Which thread owns which element', 'Sliders change the block size and the element count. Threads past the end are hatched and need a guard. The same picture uses the labels of each language (switch above).',
   { type: 'thread-grid', title: '{elements} elements, {blocks} blocks of {blockSize} threads', threads: 20, blockSize: 8, highlight: 'i % 2 == 0', controls: ['threads', 'blockSize'] }],
  ['thread-grid', 'With input values and a result row', 'One block, as in puzzle 1.',
   { type: 'thread-grid', title: 'Add ten to every element', threads: 6, blockSize: 6, values: [3, 8, 1, 6, 2, 9], op: 'x + 10' }],
  ['thread-grid', 'Two inputs, and a guard you can switch off', 'Two input rows and a result row. With the guard off, the spare threads write into the memory after the array.',
   { type: 'thread-grid', title: 'Add two arrays with spare threads', threads: 4, blockSize: 8, values: [3, 8, 1, 6], values2: [10, 20, 30, 40], op: 'x + y', guardToggle: true }],
  ['grid-2d', 'A 2D grid of 2D blocks over a matrix', 'Every thread shows the memory index it writes. Change the code to see which memory cells end up unwritten, written twice, or past the end. Sliders change the blocks and the matrix.',
   { type: 'grid-2d', title: 'A {rows} x {cols} matrix covered by {blockX} x {blockY} blocks', rows: 5, cols: 7, block: [3, 3], controls: ['blockX', 'blockY', 'rows', 'cols'], variants: ['correct', 'flat-rows', 'swap-xy', 'guard-col', 'guard-row'] }],
  ['grid-2d', 'Broadcast: a row and a column make a matrix', 'The dashed threads share a column (they read the same a[col]); the solid threads share a row (they read the same b[row]).',
   { type: 'grid-2d', title: 'out[row][col] = a[col] + b[row]', mode: 'broadcast', rows: 4, cols: 5, block: [3, 3], a: [1, 2, 3, 4, 5], b: [0, 100, 200, 300] }],
  ['step-kernel', 'Code and data, one line at a time', 'Step through; the changed values are outlined and the line is marked.',
   { type: 'step-kernel', title: 'Reverse four numbers', code: { cuda: '__global__ void rev4(float* out, const float* a) {\n    __shared__ float tile[4];\n    int t = threadIdx.x;\n    tile[t] = a[t];\n    __syncthreads();\n    out[t] = tile[3 - t];\n}',
        triton: 'pid = tl.program_id(0)\noffs = tl.arange(0, 4)\nx = tl.load(a + offs)\ntl.store(out + offs, tl.flip(x))' },
     state: { a: [1, 2, 3, 4], tile: [null, null, null, null], out: [null, null, null, null] },
     steps: [{ line: { cuda: 4, triton: 3 }, who: 'all four {unit}s', note: 'each {unit} loads one number.', set: { 'tile[0]': 1, 'tile[1]': 2, 'tile[2]': 3, 'tile[3]': 4 }, read: ['a[0]', 'a[1]', 'a[2]', 'a[3]'] },
             { line: { cuda: 5, triton: 3 }, who: 'all four {unit}s', note: 'wait here until all four have finished the line above ({barrier}).' },
             { line: { cuda: 6, triton: 4 }, who: 'all four {unit}s', note: 'each {unit} writes the number that sits in the mirrored slot.', set: { 'out[0]': 4, 'out[1]': 3, 'out[2]': 2, 'out[3]': 1 }, read: ['tile[3]', 'tile[2]', 'tile[1]', 'tile[0]'] }] }],
  ['race', 'Two threads, one value (a lost update)', 'Each thread reads the counter, adds one and writes it back. Choose the order and see which updates are lost.',
   { type: 'race', title: 'Two threads add 1 to one counter', vars: { counter: 0 },
     threads: [{ name: 'thread A', steps: [{ text: 'a = counter', do: 'a = counter' }, { text: 'counter = a + 1', do: 'counter = a + 1' }] },
               { name: 'thread B', steps: [{ text: 'b = counter', do: 'b = counter' }, { text: 'counter = b + 1', do: 'counter = b + 1' }] }],
     orders: [{ name: 'A finishes, then B', order: [0, 0, 1, 1] }, { name: 'both read first', order: [0, 1, 0, 1] }],
     check: { expr: 'counter == 2', good: 'two threads added one each and the counter is 2.', bad: 'the counter should be 2 but one update was lost.' } }],
  ['race', 'A missing barrier', 'Thread 7 writes a slot that thread 0 reads. Switch the barrier off and run the reader first.',
   { type: 'race', title: 'Write, barrier, read', vars: { tile7: null, got: null },
     threads: [{ name: 'thread 7', steps: [{ text: 'tile[7] = a[7]  (8)', do: 'tile7 = 8' }, { barrier: true }] },
               { name: 'thread 0', steps: [{ barrier: true }, { text: 'got = tile[7]', do: 'got = tile7' }] }],
     orders: [{ name: 'reader first', order: [1, 1, 0, 0] }, { name: 'writer first', order: [0, 0, 1, 1] }],
     check: { expr: 'got == 8', good: 'thread 0 read the value thread 7 wrote.', bad: 'thread 0 read a slot nobody had written yet.' } }],
  ['scan-tree', 'A reduction in rounds', 'Eight products are added in three rounds. Slots without data hold 0. Each round halves the number of threads that work.',
   { type: 'scan-tree', title: 'Tree reduction of a dot product', mode: 'reduce', a: [3, 1, 4, 1, 5], b: [2, 7, 1, 8, 2], slots: 8 }],
  ['scan-tree', 'A reduction after a block-stride loop', 'Four threads first add their own columns of a row of ten numbers, then combine the four private sums with the tree.',
   { type: 'scan-tree', title: 'Row sum: ten columns, four threads', mode: 'reduce', values: [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], threads: 4 }],
  ['scan-tree', 'A prefix sum in rounds', 'Hillis-Steele. Each round reads first, waits, then writes.',
   { type: 'scan-tree', title: 'Prefix sum of eight numbers', mode: 'scan', values: [3, 1, 4, 1, 5, 9, 2, 6] }],
  ['scan-tree', 'A prefix sum across blocks', 'Scan each chunk, scan the chunk totals, add each total to the chunks after it.',
   { type: 'scan-tree', title: 'Three kernels scan twelve numbers', mode: 'blocks', values: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], chunk: 4 }],
  ['warp-lanes', '32 lanes sum their values with shuffles', 'Change how many lanes have data, the kind of shuffle and the order of the offsets. Lanes that return early make the result undefined.',
   { type: 'warp-lanes', title: 'One warp, {valid} elements', values: [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5], valid: 32, controls: ['valid', 'shuffle', 'order', 'variant'] }],
  ['warp-compact', 'Two warps pack their positive numbers', 'Ballot, popcount, rank and an atomic counter, computed by the page (labelled simulated). Choose one atomic per warp or per block, and which warp reaches the counter first.',
   { type: 'warp-compact', title: 'Warps keep their positive numbers and pack them', values: [-8, 7, -6, 7, -3, 3, 2, 7, 0, 9, -5, -1, -6, -1, 4, 1, -1, -6, 1, 0, -9, 9, -3, -7, -3, -6, 8, 5, 3, -7, -6, 4, -9, -6, 9, 4, 3, 5, 0, 9, 7, -4, 4, -2, 8, 9, -6, -3, 3, -3, -5, -5, 6, -6, 8, 5, -9, 5, 6, -6, 7, 6, 7, 6], controls: ['level', 'first'] }],
  ['memory-access', 'The addresses of one warp, in sectors and banks', 'Address arithmetic for a transpose: how many 32-byte sectors a warp touches in global memory and how many passes a shared-memory access needs.',
   { type: 'memory-access', title: 'The memory accesses of a warp in a transpose', n: 4096, kernel: 'naive', controls: ['kernel'] }],
  ['softmax-numerics', 'Softmax in 32-bit float with and without the maximum', 'Move the shift. The page rounds to float after every operation (labelled simulated); the green line is the same row on the GPU, from puzzles/p22_softmax/data.json.',
   { type: 'softmax-numerics', title: 'Softmax of 1, 2, 3 plus a shift s, in 32-bit float', row: [1, 2, 3], shift: 0, min: -200, max: 200, data: 'numerics' }],
  ['fragment-layout', 'Which lane holds which element of a wmma fragment', 'Read back from the GPU named in the caption (puzzles/p23_wmma_gemm/data.json). The layout is not part of the CUDA specification.',
   { type: 'fragment-layout', title: 'Which lane holds which element of a fragment', data: 'layout', matrix: 'acc', controls: ['matrix'] }],
  ['memory-path', 'Memory levels with measured time', 'The times are from puzzles/p08_shared_reverse/data.json, measured on the GPU named in its caption.',
   { type: 'memory-path', title: 'Where does a load come from?', data: 'latency',
     levels: [{ key: 'dram', label: 'Global memory (DRAM)', note: 'Large and slow. Every thread and the host can reach it.' }, { key: 'l2', label: 'L2 cache', note: 'Shared by the whole GPU.' },
              { key: 'l1', label: 'L1 cache', note: 'One per streaming multiprocessor.' }, { key: 'shared', label: 'Shared memory', note: 'You place data here yourself. One copy per block.' }, { key: 'reg', label: 'Register', note: 'Private to one thread.' }],
     scenarios: [{ name: 'Load from global memory', from: 'dram' }, { name: 'Load from L2', from: 'l2' }, { name: 'Load from shared memory', from: 'shared' }] }],
  ['tile-walk', 'Cache hits and misses, naive against tiled', 'Counts come from a simple cache model, labelled simulated. Change the cache size and step.',
   { type: 'tile-walk', title: 'Matrix multiply and a cache', n: 8, tile: 4, line: 4, cacheLines: [2, 4, 8, 16, 32], defaultLines: 4 }],
  ['chart-measured', 'Measured bars', 'Numbers from puzzles/p16_matmul_tiled/data.json.',
   { type: 'chart-measured', title: 'Matrix multiply 1024 x 1024 x 1024', data: 'times', relativeTo: 'tiled' }],
  ['chart-measured', 'Measured bars: latency', 'Numbers from puzzles/p08_shared_reverse/data.json.',
   { type: 'chart-measured', title: 'Time for one load', data: 'latency' }],
  ['broken', 'Failure handling (deliberate)', 'These blocks are wrong on purpose. Each shows a message and the rest of the page keeps working.', null],
];

async function showVizDemo() {
  await leave();
  setNav(null);
  document.title = pageTitle('Visual kit demo', APP.platform);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  let data = {};
  try {
    const [a, b, c, d] = await Promise.all([api('/api/puzzle/p08_shared_reverse'), api('/api/puzzle/p16_matmul_tiled'), api('/api/puzzle/p22_softmax'), api('/api/puzzle/p23_wmma_gemm')]);
    data = { ...(a.lesson_data || {}), ...(b.lesson_data || {}), numerics: (c.lesson_data || {}).numerics, layout: (d.lesson_data || {}).layout };   // only the keys the demos use: p16, p22 and p23 all have a "times"
  } catch (e) { /* the charts will say what is missing */ }
  let lang = lsGet('pz.demolang', 'cuda');
  const host = h('div', { class: 'viz-demo' });
  const draw = () => {
    host.replaceChildren(...VIZ_DEMO.map(([kind, title, note, spec]) => {
      const sec = h('section', { class: 'vd-sec', 'data-kind': kind }, h('h2', { text: kind + ': ' + title }), h('p', { class: 'muted', text: note }));
      const art = h('div', { class: 'lesson' });
      const specs = spec ? [spec] : [null, null, null];
      if (spec) art.innerHTML = '<div class="viz" data-spec="' + esc(JSON.stringify(spec)) + '"></div>';
      else {
        art.innerHTML = ['{"type": "thread-grid", "threads": 8, ', '{"type": "nope"}', '{"type": "chart-measured", "data": "does-not-exist"}']
          .map(t => '<div class="viz" data-spec="' + esc(t) + '"></div>').join('');
      }
      void specs;
      hydrateViz(art, { lang, data });
      sec.append(art);
      return sec;
    }));
  };
  const langBtns = ['cuda', 'triton', 'metal'].map(l => h('button', { class: 'btn small' + (l === lang ? ' primary' : ''), type: 'button', 'data-lang': l, onclick: () => {
    lang = l; lsSet('pz.demolang', l); langBtns.forEach(b => b.classList.toggle('primary', b.dataset.lang === l)); draw(); } }, l));
  view.replaceChildren(h('div', { class: 'home-inner' }, h('h1', { text: 'Visual kit demo' }),
    h('p', { class: 'lead', text: 'Every component of the visual kit, as a lesson author would write it (a JSON block). Labels follow the language you choose.' }),
    h('div', { class: 'vd-lang' }, h('span', { class: 'muted', text: 'Language labels: ' }), langBtns), host));
  draw();
  window.scrollTo(0, 0);
}
