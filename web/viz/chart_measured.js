'use strict';
// chart-measured: bars from real measurements stored in the lesson's data.json (never typed into the lesson text).
// Spec: { type, title, data: "times" (key in data.json -> measurements), series?: ["naive", "tiled"] (subset and order),
//         relativeTo?: "tiled" (also print "x1.35" against that bar), note?: "..." }
// The caption always says what was measured, on which GPU, when, and how.
vizRegister('chart-measured', (spec, ctx) => {
  const m = ctx.data[spec.data];
  if (!m || !Array.isArray(m.series)) throw new Error('chart-measured needs "data" naming a measurement with a series; "' + spec.data + '" was not found in this lesson\'s data.json.');
  let series = m.series;
  if (spec.series) series = spec.series.map(k => { const s = m.series.find(x => x.key === k); if (!s) throw new Error('No series "' + k + '" in "' + spec.data + '".'); return s; });
  const unit = m.unit || '';
  const maxV = Math.max(...series.filter(s => s.reliable !== false).map(s => (s.max != null ? s.max : s.value)));
  const rel = spec.relativeTo ? (m.series.find(s => s.key === spec.relativeTo) || {}).value : null;
  const dig = maxV >= 100 ? 0 : maxV >= 10 ? 1 : 2;
  const rows = series.map(s => {
    if (s.reliable === false) return h('div', { class: 'cm-row' }, h('div', { class: 'cm-label', text: s.label }), h('div', { class: 'cm-track' }), h('div', { class: 'cm-val', text: 'not reliably measured' }));
    const pct = Math.max(1.5, 100 * s.value / maxV);
    const text = vizFmt(s.value, dig) + ' ' + unit + (rel ? '  (x' + vizFmt(s.value / rel, 2) + ')' : '');
    const spread = s.min != null && s.max != null ? 'range ' + vizFmt(s.min, dig + 1) + ' to ' + vizFmt(s.max, dig + 1) + ' ' + unit : '';
    return h('div', { class: 'cm-row', role: 'img', 'aria-label': s.label + ': ' + text + (spread ? ', ' + spread : '') },
      h('div', { class: 'cm-label', text: s.label }),
      h('div', { class: 'cm-track' }, h('div', { class: 'cm-bar', style: 'width:' + pct.toFixed(1) + '%' }),
        s.min != null && s.max != null ? h('div', { class: 'cm-spread', style: 'left:' + (100 * s.min / maxV).toFixed(1) + '%;width:' + Math.max(0.5, 100 * (s.max - s.min) / maxV).toFixed(1) + '%' }) : null),
      h('div', { class: 'cm-val', text }));
  });
  const mc = m.machine || {};
  const body = h('div', { class: 'viz-body cm-body' }, rows);
  return vizFrame(spec, body, {
    badge: 'Measured',
    caption: h('span', {}, spec.note ? spec.note + ' ' : '', 'Measured on ', h('strong', { text: mc.gpu || 'this machine' }), mc.date ? ', ' + mc.date : '', '. ' + (m.what || '') + '. ',
      h('details', { class: 'viz-method' }, h('summary', { text: 'How it was measured' }), (m.method || '') + (m.source ? ' Source: ' + m.source + '.' : ''))),
  });
});
