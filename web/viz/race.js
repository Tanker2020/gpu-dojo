'use strict';
// race: threads that share a value, run in an order YOU choose. Shows lost updates and missing barriers.
// Spec: { type, title,
//   vars: { counter: 0, tile7: null },                      shared values; null = not written yet, shown as "?"
//   threads: [{ name: "thread 7", steps: [ { text: "tile[7] = a[7]", do: "tile7 = 8" }, { barrier: true } ] }, ...],
//   barrier: true,                                          show the "barrier on/off" checkbox (only if a step has barrier: true)
//   orders: [{ name: "writer first", order: [0, 0, 1, 1] }],   thread indexes in the order they run one step each (blocked picks are skipped)
//   check: { expr: "out0 == 8", good: "...", bad: "..." } }   evaluated when every thread is done
// A step runs `do` ("name = expression") on the shared values and the thread's own values (any name not in vars is private to
// that thread by being set in `do`). A barrier step makes a thread wait until every thread has reached its barrier.
vizRegister('race', (spec, ctx) => {
  const lang = ctx.lang;
  // Wording per language. CUDA keeps its original text. In Triton a race is between whole programs
  // (each program moves its lanes together); Metal keeps the CUDA words.
  const NAMES = {
    cuda: { unit: 'thread', units: 'threads' },
    triton: { unit: 'program', units: 'programs' },
    metal: { unit: 'thread', units: 'threads' },
  };
  const L = NAMES[lang] || NAMES.cuda;
  const unit = L.unit, units = L.units;
  if (!Array.isArray(spec.threads) || spec.threads.length < 2 || spec.threads.length > 4) throw new Error('race needs 2 to 4 "threads".');
  const T = spec.threads;
  const hasBarrier = T.some(t => (t.steps || []).some(s => s.barrier));
  for (const t of T) {
    if (!Array.isArray(t.steps) || !t.steps.length) throw new Error('Every thread in race needs "steps".');
    for (const s of t.steps) if (s.do) { parseDo(s.do); vizEval(s.do.split('=').slice(1).join('='), () => 0); }
  }
  if (spec.check) vizEval(spec.check.expr, () => 0);
  let barrierOn = true;
  const initial = () => ({ vars: JSON.parse(JSON.stringify(spec.vars || {})), pc: T.map(() => 0), arrived: T.map(() => false), log: [] });
  let S = initial();
  const history = [];

  function parseDo(src) {
    const m = /^\s*([A-Za-z_]\w*)\s*=([^=].*)$/.exec(src);
    if (!m) throw new Error('A "do" must look like "name = expression": ' + src);
    return [m[1], m[2]];
  }
  const stepOf = (ti) => T[ti].steps[S.pc[ti]];
  const done = ti => S.pc[ti] >= T[ti].steps.length;
  const effectiveBarrier = s => s && s.barrier && barrierOn;
  function canRun(ti) {
    if (done(ti)) return false;
    const s = stepOf(ti);
    if (effectiveBarrier(s) && S.arrived[ti]) return false;   // waiting for the others
    return true;
  }
  function run(ti) {
    if (!canRun(ti)) return false;
    history.push(JSON.parse(JSON.stringify(S)));
    const s = stepOf(ti);
    if (effectiveBarrier(s)) {
      S.arrived[ti] = true;
      S.log.push(T[ti].name + ' reaches the barrier and waits');
      // everyone at a barrier step? release all of them
      if (T.every((_, k) => !done(k) && effectiveBarrier(stepOf(k)) && S.arrived[k])) {
        T.forEach((_, k) => { S.pc[k]++; S.arrived[k] = false; });
        S.log.push('every ' + unit + ' has arrived: the barrier opens, all continue');
      }
    } else {
      if (s.do) {
        const [name, expr] = parseDo(s.do);
        const val = vizEval(expr, n => (n in S.vars ? S.vars[n] : undefined));
        const before = S.vars[name];
        S.vars[name] = val;
        S.log.push(T[ti].name + ': ' + vizL(s.text || s.do, lang) + '   (' + name + ': ' + vizFmt(before) + ' -> ' + vizFmt(val) + ')');
      } else S.log.push(T[ti].name + ': ' + vizL(s.text || '', lang));
      S.pc[ti]++;
    }
    return true;
  }
  // private values: names assigned in `do` that are not in spec.vars are created on first use
  function varsInit() {
    const v = JSON.parse(JSON.stringify(spec.vars || {}));
    for (const t of T) for (const s of t.steps) if (s.do) { const [n] = parseDo(s.do); if (!(n in v)) v[n] = null; }
    return v;
  }
  S.vars = varsInit();
  const reset = () => { S = initial(); S.vars = varsInit(); history.length = 0; };

  // ---- drawing
  const cols = T.map((t, ti) => {
    const list = h('ol', { class: 'rc-steps' });
    const btn = h('button', { type: 'button', class: 'btn small rc-run', onclick: () => { player.stop(); run(ti); paint(); player.sync(history.length); } });
    return { list, btn, el: h('div', { class: 'rc-thread' }, h('div', { class: 'rc-name', text: t.name }), list, btn) };
  });
  const varsEl = h('div', { class: 'rc-vars', role: 'group', 'aria-label': 'Shared values' });
  const resultEl = h('div', { class: 'rc-result', role: 'status' });
  const logEl = h('ol', { class: 'rc-log', 'aria-label': 'What happened, in order' });
  const orderBtns = (spec.orders || []).map(o => h('button', { type: 'button', class: 'btn small', onclick: () => { player.stop(); reset(); applyOrder(o.order); paint(); player.sync(history.length); } }, 'Try: ' + o.name));
  const tog = hasBarrier && spec.barrier !== false ? h('label', { class: 'rc-tog' }, h('input', { type: 'checkbox', checked: true, onchange: e => { barrierOn = e.target.checked; player.stop(); reset(); paint(); player.sync(0); } }),
    ' Barrier on (' + vizL('{barrier}', lang) + ')') : null;

  function applyOrder(order) {
    for (const ti of order) run(ti);
    // finish whatever is left, lowest thread first
    let guard = 0;
    while (guard++ < 200 && T.some((_, k) => !done(k))) { let moved = false; for (let k = 0; k < T.length; k++) if (run(k)) { moved = true; break; } if (!moved) break; }
  }
  const allDone = () => T.every((_, k) => done(k));
  function paint() {
    cols.forEach((c, ti) => {
      c.list.replaceChildren(...T[ti].steps.map((s, k) => {
        const isBar = s.barrier, state = k < S.pc[ti] ? 'done' : k === S.pc[ti] ? (S.arrived[ti] ? 'wait' : 'next') : 'todo';
        const txt = isBar ? vizL(s.text || '{barrier}', lang) + (barrierOn ? '' : ' (removed)') : vizL(s.text || s.do || '', lang);
        return h('li', { class: 'rc-step rc-' + state + (isBar ? ' rc-bar' : ''), 'aria-current': state === 'next' ? 'step' : null },
          h('span', { class: 'rc-mark', 'aria-hidden': 'true', text: state === 'done' ? '✓' : state === 'next' ? '▶' : state === 'wait' ? '⏸' : '·' }),
          h('span', { text: txt }), h('span', { class: 'rc-sr', text: ' (' + ({ done: 'done', next: 'next', wait: 'waiting at the barrier', todo: 'not yet' })[state] + ')' }));
      }));
      const ok = canRun(ti);
      c.btn.disabled = !ok;
      c.btn.textContent = done(ti) ? 'Finished' : (S.arrived[ti] && effectiveBarrier(stepOf(ti))) ? 'Waiting at barrier' : 'Run next step of ' + T[ti].name;
    });
    varsEl.replaceChildren(...Object.entries(S.vars).map(([k, v]) => h('span', { class: 'rc-var' + (v === null ? ' vz-unset' : ''), 'data-name': k }, h('span', { class: 'rc-vn', text: k }), h('span', { class: 'rc-vv', text: vizFmt(v) }))));
    logEl.replaceChildren(...S.log.map(l => h('li', { text: l })));
    resultEl.className = 'rc-result';
    if (allDone() && spec.check) {
      const good = !!vizEval(spec.check.expr, n => (n in S.vars ? S.vars[n] : undefined));
      resultEl.classList.add(good ? 'rc-good' : 'rc-bad');
      resultEl.textContent = (good ? 'Correct: ' : 'Wrong: ') + vizL(good ? spec.check.good : spec.check.bad, lang);
    } else if (!allDone() && T.every((_, k) => done(k) || !canRun(k))) {
      resultEl.classList.add('rc-bad'); resultEl.textContent = 'Stuck: every ' + unit + ' is waiting and none can continue.';
    } else resultEl.textContent = allDone() ? 'All ' + units + ' finished.' : 'Choose which ' + unit + ' runs next. The result depends on your order.';
  }
  const body = h('div', { class: 'viz-body rc-body' }, h('div', { class: 'rc-cols' }, cols.map(c => c.el)),
    h('div', { class: 'rc-vlabel', text: 'Values' }), varsEl, tog, orderBtns.length ? h('div', { class: 'rc-orders' }, orderBtns) : '', resultEl, h('details', { class: 'viz-method' }, h('summary', { text: 'What happened, in order' }), logEl));
  const frame = vizFrame(spec, body, { hint: 'Press a ' + unit + '\'s button to run its next step. Step runs a random ' + unit + '; Play keeps going.' });

  const rng = (() => { let s = 12345; return () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff; })();
  const randomStep = () => { const ok = T.map((_, k) => k).filter(canRun); if (!ok.length) return false; run(ok[Math.floor(rng() * ok.length)]); return true; };
  // The player's position is the number of steps taken: Step runs a random runnable thread, Back undoes, Reset starts over.
  const player = vizPlayer(frame, {
    steps: () => history.length + (T.some((_, k) => canRun(k)) ? 1 : 0),
    onChange: i => { while (history.length > i) S = history.pop(); while (history.length < i && randomStep()); paint(); },
    text: () => 'Steps taken: ' + history.length + '. ' + resultEl.textContent,
  });
  paint();
  player.update();
  frame.race = { run: ti => { run(ti); paint(); player.sync(history.length); }, state: () => S };
  return frame;
});
