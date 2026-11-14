'use strict';
// memory-path: the memory levels a load travels through, with the measured time per level.
// Spec: { type, title, data: "latency" (key of a measurement whose series[].key matches the level keys),
//         levels: [{ key: "dram", label: "Global memory", note: "..." }, ..., { key: "reg", label: "Register", note: "..." }]  (far to near),
//         scenarios: [{ name: "Read from global memory", from: "dram" }, { name: "Read from shared memory", from: "shared" }] }
// A scenario animates one load from level `from` to the register, one level per step. Times come only from the measurement.
vizRegister('memory-path', (spec, ctx) => {
  const m = ctx.data[spec.data];
  if (!m || !Array.isArray(m.series)) throw new Error('memory-path needs "data" naming a measurement with a series; "' + spec.data + '" was not found in this lesson\'s data.json.');
  const levels = spec.levels, scen = spec.scenarios;
  if (!Array.isArray(levels) || levels.length < 2 || !Array.isArray(scen) || !scen.length) throw new Error('memory-path needs "levels" (at least 2) and "scenarios".');
  const keys = levels.map(l => l.key);
  const meas = k => m.series.find(s => s.key === k);
  for (const s of scen) if (!keys.includes(s.from)) throw new Error('Scenario "' + s.name + '" starts at unknown level "' + s.from + '".');
  const unit = m.unit || 'ns';
  const maxV = Math.max(...m.series.filter(s => s.reliable !== false).map(s => s.value));
  let cur = 0;

  const rows = levels.map(l => {
    const ms = meas(l.key);
    const unreliable = ms && ms.reliable === false;
    const bar = ms && !unreliable ? h('span', { class: 'mp-bar', style: 'width:' + Math.max(2, 100 * ms.value / maxV).toFixed(1) + '%' }) : null;
    return h('div', { class: 'mp-level', 'data-key': l.key },
      h('div', { class: 'mp-head' }, h('span', { class: 'mp-label', text: l.label }),
        h('span', { class: 'mp-time', text: unreliable ? 'not reliably measured' : ms ? vizFmt(ms.value, 1) + ' ' + unit + (ms.cycles ? ' (' + vizFmt(ms.cycles, 0) + ' cycles)' : '') + (ms.min != null && ms.max != null && ms.max - ms.min > 0.15 * ms.value ? ', varied ' + vizFmt(ms.min, 0) + ' to ' + vizFmt(ms.max, 0) + ' between runs' : '') : 'no load needed' })),
      ms && !unreliable ? h('span', { class: 'mp-track' }, bar) : null,
      l.note ? h('div', { class: 'mp-note', text: l.note }) : null);
  });
  const stack = h('div', { class: 'mp-stack' });
  rows.forEach((r, i) => { stack.append(r); if (i < rows.length - 1) stack.append(h('div', { class: 'mp-arrow', 'aria-hidden': 'true', text: '↓' })); });

  const picker = h('div', { class: 'mp-pick', role: 'radiogroup', 'aria-label': 'Which load to follow' },
    scen.map((s, i) => h('label', { class: 'mp-opt' }, h('input', { type: 'radio', name: 'mp' + (++VIZ.uid), value: i, checked: i === 0, onchange: () => { cur = i; player.stop(); player.go(0); } }), ' ' + s.name)));
  const body = h('div', { class: 'viz-body' }, picker, stack);
  const frame = vizFrame(spec, body, {
    caption: h('span', {}, 'Measured on ', h('strong', { text: m.machine && m.machine.gpu || 'this GPU' }), ', ' + (m.machine && m.machine.date || '') + '. ' + (m.what || '') + '. ',
      h('details', { class: 'viz-method' }, h('summary', { text: 'How it was measured' }), m.method || '')),
    hint: 'Keys: Left and Right arrows step, Space plays, Home restarts.' });
  const path = () => { const i = keys.indexOf(scen[cur].from); return keys.slice(i); };
  const player = vizPlayer(frame, {
    steps: () => path().length - 1,
    onChange: i => {
      const p = path(); const at = p[i];
      rows.forEach((r, k) => { const inPath = p.includes(keys[k]); r.classList.toggle('mp-on', keys[k] === at); r.classList.toggle('mp-dim', !inPath); r.classList.toggle('mp-passed', inPath && p.indexOf(keys[k]) < i); });
    },
    text: i => {
      const p = path(), at = p[i], lv = levels[keys.indexOf(at)], ms = meas(scen[cur].from);
      const okms = ms && ms.reliable !== false;
      if (i === 0) return scen[cur].name + ': the data starts in ' + lv.label + '. Press Step to follow it to the register.';
      const last = i === p.length - 1;
      return 'Step ' + i + ' of ' + (p.length - 1) + ': the data is now in ' + lv.label + '.' + (last ? (okms ? ' The whole load took ' + vizFmt(ms.value, 1) + ' ' + unit + ' (measured, ' + scen[cur].name.toLowerCase() + ').' : ' The time for this load was not reliably measured.') : '');
    },
  });
  return frame;
});
