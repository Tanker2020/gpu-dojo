'use strict';
// Small helpers shared by all scripts (plain globals, no build step).

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Create a DOM element: h('div', {class:'x', onclick: fn}, child, 'text', [more]) */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k === 'html') el.innerHTML = v;
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : String(kid));
  }
  return el;
}

function lsGet(key, fallback) {
  try { const v = localStorage.getItem(key); return v == null ? fallback : v; } catch (e) { return fallback; }
}
function lsSet(key, value) {
  try { localStorage.setItem(key, value); } catch (e) { /* storage unavailable: fine */ }
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  let data;
  try { data = await r.json(); } catch (e) { data = { error: 'bad response from server (HTTP ' + r.status + ')' }; }
  if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
  return data;
}
function post(path, body) {
  return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
}

/** Number formatting for result grids. Non-finite values arrive as the strings "nan", "inf", "-inf". */
function fmtNum(v) {
  if (typeof v === 'string') return v;
  if (typeof v !== 'number') return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e7)) return v.toExponential(3).replace(/\.?0+e/, 'e');
  return String(parseFloat(v.toPrecision(6)));
}

function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }

// ---------------------------------------------------------------- formatting + small helpers (arena)
function fmtMs(ms) {
  if (ms == null || !isFinite(ms)) return '–';
  if (ms >= 100) return ms.toFixed(0) + ' ms';
  if (ms >= 10) return ms.toFixed(1) + ' ms';
  if (ms >= 1) return ms.toFixed(2) + ' ms';
  if (ms >= 0.01) return ms.toFixed(3) + ' ms';
  return (ms * 1000).toFixed(1) + ' µs';
}
function fmtBytes(b) {
  if (b == null || !isFinite(b)) return '–';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0, v = Math.abs(b);
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (b < 0 ? '-' : '') + (i === 0 ? String(Math.round(v)) : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + ' ' + u[i];
}
function relTime(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 45) return 'just now';
  if (s < 3600) return Math.round(s / 60) + ' min ago';
  if (s < 86400) return Math.round(s / 3600) + ' h ago';
  if (s < 86400 * 30) return Math.round(s / 86400) + ' d ago';
  return new Date(ts * 1000).toLocaleDateString();
}

/** Evaluate a meta.json size expression ("M*N", "(N+1)/2", "max(N,1)") with scalars; "/" is integer division like the engine.
 *  Tiny recursive-descent parser, no eval. Returns null if anything is unknown. */
function evalSize(expr, env) {
  const toks = String(expr).match(/\d+\.?\d*|[A-Za-z_]\w*|\/\/|[-+*/%(),]/g) || [];
  let k = 0;
  const peek = () => toks[k];
  function atom() {
    const t = toks[k++];
    if (t == null) throw 0;
    if (t === '(') { const v = sum(); if (toks[k++] !== ')') throw 0; return v; }
    if (t === '-') return -atom();
    if (/^\d/.test(t)) return parseFloat(t);
    if ((t === 'min' || t === 'max') && peek() === '(') {
      k++; const a = [sum()];
      while (peek() === ',') { k++; a.push(sum()); }
      if (toks[k++] !== ')') throw 0;
      return Math[t](...a);
    }
    if (t in env) return Number(env[t]);
    throw 0;
  }
  function prod() {
    let v = atom();
    while (peek() === '*' || peek() === '/' || peek() === '//' || peek() === '%') {
      const o = toks[k++], r = atom();
      v = o === '*' ? v * r : o === '%' ? v % r : Math.floor(v / r);
    }
    return v;
  }
  function sum() {
    let v = prod();
    while (peek() === '+' || peek() === '-') { const o = toks[k++], r = prod(); v = o === '+' ? v + r : v - r; }
    return v;
  }
  try { const v = sum(); return k === toks.length && isFinite(v) ? v : null; } catch (e) { return null; }
}

/** Format a flat numeric array; with a 2-D `shape` [R, C] it prints nested rows. Long arrays are cut. */
function fmtArray(vals, shape, maxItems) {
  maxItems = maxItems || 24;
  const f = v => fmtNum(v);
  if (shape && shape.length === 2 && shape[0] * shape[1] === vals.length && shape[0] > 1 && vals.length <= 4 * maxItems) {
    const [R, C] = shape, rows = [];
    for (let r = 0; r < R; r++) rows.push('[' + vals.slice(r * C, (r + 1) * C).map(f).join(', ') + ']');
    return '[' + rows.join(', ') + ']';
  }
  if (vals.length <= maxItems) return '[' + vals.map(f).join(', ') + ']';
  return '[' + vals.slice(0, maxItems).map(f).join(', ') + ', … ' + (vals.length - maxItems) + ' more (' + vals.length + ' values)]';
}
