'use strict';
// Markdown renderer + CUDA syntax highlighter + ```diagram, ```explorer and ```viz blocks, :::details sections,
// [[term]] glossary links (glossary.js) and {{path}} measured values (data.json of the lesson).
// Everything from the source is HTML-escaped; only markup generated here is emitted.

// ---------------------------------------------------------------- highlighter
const TYPES = new Set(('void int float double char short long bool unsigned signed size_t ssize_t ptrdiff_t ' +
  'int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t uint dim3 half half2 __half __half2 ' +
  'float2 float3 float4 int2 int3 int4 uint2 uint4 uchar4 char4 auto').split(' '));
const KEYWORDS = new Set(('if else for while do switch case default break continue return goto const constexpr static ' +
  'extern inline volatile struct class union enum typedef using namespace template typename sizeof new delete true false ' +
  'nullptr public private protected operator this').split(' '));
const CUDA_BUILTINS = new Set(['threadIdx', 'blockIdx', 'blockDim', 'gridDim', 'warpSize', 'wmma', 'nvcuda']);

function identClass(t) {
  if (TYPES.has(t)) return 'ty';
  if (KEYWORDS.has(t)) return 'kw';
  if (CUDA_BUILTINS.has(t) || /^__\w+/.test(t) || /^atomic[A-Z]\w*$/.test(t) || /^cuda[A-Z]\w*$/.test(t)) return 'cu';
  return null;
}

const TOKEN_RE = new RegExp([
  '(\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?(?:\\*\\/|$))',                       // 1 comment
  '("(?:\\\\.|[^"\\\\\\n])*"?|\'(?:\\\\.|[^\'\\\\\\n])*\'?)',           // 2 string / char
  '(^[ \\t]*#[ \\t]*\\w+)',                                             // 3 preprocessor
  '(\\b0[xX][0-9a-fA-F]+[uUlL]*\\b|(?:\\b\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?[fFuUlL]*\\b)', // 4 number
  '([A-Za-z_]\\w*)'                                                    // 5 identifier
].join('|'), 'gm');

/** Shared loop: `re` has the groups  1 comment, 2 string, 3 preprocessor/decorator/attribute, 4 number, 5 identifier;
 *  `ident(token)` returns the class of an identifier or null. */
function highlightWith(code, re, ident) {
  let out = '', last = 0, m;
  re.lastIndex = 0;
  while ((m = re.exec(code))) {
    const t = m[0];
    if (!t.length) { re.lastIndex++; continue; }
    out += esc(code.slice(last, m.index));
    let cls = null;
    if (m[1]) cls = 'c'; else if (m[2]) cls = 's'; else if (m[3]) cls = 'pp'; else if (m[4]) cls = 'n'; else cls = ident(t);
    out += cls ? '<span class="tk-' + cls + '">' + esc(t) + '</span>' : esc(t);
    last = m.index + t.length;
  }
  return out + esc(code.slice(last));
}
function highlightCuda(code) { return highlightWith(code, TOKEN_RE, identClass); }

// Python / Triton: '#' comments, triple-quoted strings, @decorators; `tl.` and friends get the CUDA-builtin colour.
const PY_KEYWORDS = new Set(('def class return if elif else for while in not and or is import from as with pass break continue ' +
  'lambda try except finally raise yield assert global nonlocal del None True False async await').split(' '));
const PY_TYPES = new Set(('int float bool str list tuple dict set bytes float16 float32 float64 bfloat16 int8 int16 int32 int64 uint8 ' +
  'uint32 uint64 constexpr').split(' '));
const PY_BUILTINS = new Set(['tl', 'triton', 'torch', 'libdevice', 'language']);
const PY_RE = new RegExp([
  '(#[^\\n]*)',                                                                                  // 1 comment
  '("""[\\s\\S]*?(?:"""|$)|\'\'\'[\\s\\S]*?(?:\'\'\'|$)|"(?:\\\\.|[^"\\\\\\n])*"?|\'(?:\\\\.|[^\'\\\\\\n])*\'?)', // 2 string
  '(^[ \\t]*@[\\w.]+)',                                                                          // 3 decorator
  '(\\b0[xX][0-9a-fA-F]+\\b|(?:\\b\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?[jJ]?\\b)',      // 4 number
  '([A-Za-z_]\\w*)'                                                                               // 5 identifier
].join('|'), 'gm');
function pyIdentClass(t) { return PY_KEYWORDS.has(t) ? 'kw' : PY_TYPES.has(t) ? 'ty' : PY_BUILTINS.has(t) ? 'cu' : null; }
function highlightPython(code) { return highlightWith(code, PY_RE, pyIdentClass); }

// Metal Shading Language: C++ plus address-space keywords, [[attributes]] and the simd / threadgroup functions.
const MSL_KEYWORDS = new Set(['kernel', 'vertex', 'fragment', 'device', 'constant', 'threadgroup', 'thread', 'metal', 'constexpr']);
const MSL_TYPES = new Set(('half half2 half3 half4 float2 float3 float4 int2 int3 int4 uint uint2 uint3 uint4 short ushort uchar ' +
  'uchar4 atomic_int atomic_uint simd_float4 bfloat').split(' '));
const MSL_BUILTINS = new Set(['threadgroup_barrier', 'mem_flags', 'mem_threadgroup', 'mem_device', 'simd_sum', 'simd_max', 'simd_min',
  'simd_shuffle', 'simd_shuffle_down', 'simd_prefix_inclusive_sum', 'simd_broadcast', 'metal', 'memory_order_relaxed']);
const MSL_RE = new RegExp(TOKEN_RE.source.replace('(^[ \\t]*#[ \\t]*\\w+)', '(^[ \\t]*#[ \\t]*\\w+|\\[\\[[^\\]]*\\]\\])'), 'gm');
function mslIdentClass(t) {
  if (MSL_TYPES.has(t)) return 'ty';
  if (MSL_KEYWORDS.has(t)) return 'kw';
  if (MSL_BUILTINS.has(t) || /^(simd_|atomic_|threads?_|thread_position|threadgroup_position|threads_per)/.test(t)) return 'cu';
  return identClass(t);
}
function highlightMetal(code) { return highlightWith(code, MSL_RE, mslIdentClass); }

/** lang: a fenced-block tag or a language id (cuda, triton, metal ...). Unknown languages are shown as plain text. */
function highlightCode(code, lang) {
  lang = String(lang || '').toLowerCase();
  if (lang === 'python' || lang === 'py' || lang === 'triton') return highlightPython(code);
  if (lang === 'metal' || lang === 'msl') return highlightMetal(code);
  if (CODE_LANGS.has(lang) || lang === '') return highlightCuda(code);
  return esc(code);
}
const CODE_LANGS = new Set(['cuda', 'cpp', 'c++', 'c', 'cu', 'cuh', 'h', 'hpp']);

// ---------------------------------------------------------------- inline
function safeUrl(u) { return /^(https?:\/\/|#|\/|\.\.?\/)/i.test(u) || /^[\w.-]+(\/|$)/.test(u) && !/^\w+:/.test(u); }

/** Measurements of the lesson being rendered (puzzle data.json); set by the puzzle page before renderMarkdown. */
let LESSON_DATA = {};
function setLessonData(d) { LESSON_DATA = d || {}; }

/** {{times.series.naive.value / times.series.tiled.value : 2}} -> a number computed from the lesson's measurements, shown with a tooltip. */
function renderMeasured(expr) {
  const [src, dig] = expr.split(':');
  try {
    if (/^\s*[A-Za-z_][\w.]*\s*$/.test(src)) {          // a single path to text, e.g. {{times.machine.gpu}} (the GPU name)
      const sv = vizPath(LESSON_DATA, src.trim());
      if (typeof sv === 'string') return '<span class="mv" title="From the lesson\'s data.json: ' + esc(src.trim()) + '">' + esc(sv) + '</span>';
    }
    const v = vizEval(src, name => { const x = vizPath(LESSON_DATA, name); return typeof x === 'number' ? x : undefined; });
    const txt = typeof v === 'number' ? (dig != null && dig.trim() !== '' ? v.toFixed(+dig) : String(v)) : String(v);
    return '<span class="mv" title="Measured value: ' + esc(src.trim()) + ' (see the chart caption for how it was measured)">' + esc(txt) + '</span>';
  } catch (e) {
    return '<span class="mv-err" title="' + esc(e.message) + '">[missing value: ' + esc(src.trim()) + ']</span>';
  }
}

function renderInline(src) {
  const codes = [], marks = [];
  let s = src.replace(/`([^`]+)`/g, (m, c) => { codes.push(c); return '\u0001' + (codes.length - 1) + '\u0001'; });
  // [[term]] or [[term|shown text]] -> hover/tap definition from the shared glossary; {{path}} -> measured value
  s = s.replace(/\[\[([^\]|]+?)(?:\|([^\]]+?))?\]\]/g, (m, term, shown) => {
    if (!/^[A-Za-z][\w -]*$/.test(term.trim())) return m;
    marks.push('<span class="gl" tabindex="0" role="button" aria-haspopup="true" data-term="' + esc(term.trim().toLowerCase()) + '">' + esc((shown || term).trim()) + '</span>');
    return '\u0002' + (marks.length - 1) + '\u0002';
  });
  if (Object.keys(LESSON_DATA).length) s = s.replace(/\{\{([^}]+?)\}\}/g, (m, expr) => { marks.push(renderMeasured(expr)); return '\u0002' + (marks.length - 1) + '\u0002'; });
  s = esc(s);
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (m, alt, url) => safeUrl(url) ? '<img src="' + url + '" alt="' + alt + '">' : m);
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, text, url) => safeUrl(url)
    ? '<a href="' + url + '"' + (url[0] === '#' ? '' : ' target="_blank" rel="noopener noreferrer"') + '>' + text + '</a>' : m);
  s = s.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?![*\w])/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^\w])_([^_\s][^_]*?)_(?![\w])/g, '$1<em>$2</em>');
  return s.replace(/\u0001(\d+)\u0001/g, (m, i) => '<code>' + esc(codes[+i]) + '</code>').replace(/\u0002(\d+)\u0002/g, (m, i) => marks[+i]);
}

// ---------------------------------------------------------------- blocks
const LIST_RE = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const isBlank = l => /^\s*$/.test(l);
const isHr = l => /^\s*([-*_])(\s*\1){2,}\s*$/.test(l);
const isTableSep = l => /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(l);

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'));
}

function startsBlock(lines, i) {
  const l = lines[i];
  return /^```/.test(l) || /^:::/.test(l) || /^#{1,6}\s/.test(l) || /^\s*>/.test(l) || LIST_RE.test(l) || isHr(l) ||
    (l.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1]));
}

function slugify(text) {
  return text.replace(/`/g, '').toLowerCase().replace(/[^a-z0-9\s-]/g, '').trim().replace(/\s+/g, '-') || 'section';
}

function renderList(lines, i) {
  const items = [];
  let top = null;
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) {
      let j = i + 1;
      while (j < lines.length && isBlank(lines[j])) j++;
      if (j < lines.length && LIST_RE.test(lines[j]) && !isHr(lines[j])) { i = j; continue; }
      break;
    }
    const m = LIST_RE.exec(line);
    if (m && !isHr(line)) {
      const indent = m[1].replace(/\t/g, '    ').length;
      const item = { ordered: /\d/.test(m[2]), text: m[3], kids: [] };
      if (indent < 2 || !top) { top = item; items.push(top); } else top.kids.push(item);
      i++; continue;
    }
    if (/^\s+\S/.test(line) && top) {
      const target = top.kids.length ? top.kids[top.kids.length - 1] : top;
      target.text += ' ' + line.trim();
      i++; continue;
    }
    break;
  }
  const listHtml = (arr) => {
    const tag = arr[0].ordered ? 'ol' : 'ul';
    return '<' + tag + '>' + arr.map(it => '<li>' + renderInline(it.text) + (it.kids.length ? listHtml(it.kids) : '') + '</li>').join('') + '</' + tag + '>';
  };
  return { html: listHtml(items), i };
}

function renderMarkdown(md) {
  const lines = md.replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  const slugs = {};
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) { i++; continue; }

    let m = /^:::details[ \t]+(.+?)\s*$/.exec(line);
    if (m) {                     // :::details Title ... ::: -> a collapsed section (used for "Going deeper")
      const inner = [];
      let fence = false;
      i++;
      while (i < lines.length && (fence || !/^:::\s*$/.test(lines[i]))) { if (/^```/.test(lines[i])) fence = !fence; inner.push(lines[i++]); }
      i++;
      out.push('<details class="going-deeper"><summary>' + renderInline(m[1]) + '</summary>' + renderMarkdown(inner.join('\n')) + '</details>');
      continue;
    }
    m = /^```\s*([\w+#-]*)(?:[ \t]+(\S.*?))?\s*(```)?\s*$/.exec(line);
    if (m) {
      const lang = m[1].toLowerCase();
      let arg = m[2] || '';
      const body = [];
      i++;
      if (m[3]) { /* one-line form: ```include file``` */ }
      else {
        while (i < lines.length && !/^```\s*$/.test(lines[i])) body.push(lines[i++]);
        i++;
      }
      const text = body.join('\n');
      if (lang === 'diagram') out.push(renderDiagram(text));
      else if (lang === 'include') out.push('<div class="md-include" data-file="' + esc(arg || text.trim()) + '"></div>');   // arena editorials
      else if (lang === 'perf-table') out.push('<div class="md-perf-table"></div>');
      else if (lang === 'viz') out.push('<div class="viz" data-spec="' + esc(text) + '"></div>');
      else if (lang === 'explorer') out.push('<div class="explorer" data-spec="' + esc(text) + '"></div>');
      else out.push('<pre class="code"' + (lang ? ' data-lang="' + esc(lang) + '"' : '') + '><code>' +
        (lang ? highlightCode(text, lang) : esc(text)) + '</code></pre>');
      continue;
    }
    m = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line);
    if (m) {
      const level = m[1].length;
      let id = slugify(m[2]);
      slugs[id] = (slugs[id] || 0) + 1;
      if (slugs[id] > 1) id += '-' + slugs[id];
      out.push('<h' + level + ' id="' + esc(id) + '">' + renderInline(m[2]) + '<a class="anchor" href="#' + esc(id) + '" aria-hidden="true"></a></h' + level + '>');
      i++; continue;
    }
    if (isHr(line)) { out.push('<hr>'); i++; continue; }
    if (/^\s*>/.test(line)) {
      const inner = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) inner.push(lines[i++].replace(/^\s*>\s?/, ''));
      out.push('<blockquote>' + renderMarkdown(inner.join('\n')) + '</blockquote>');
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const head = splitRow(line);
      const aligns = splitRow(lines[i + 1]).map(c => c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : '');
      i += 2;
      const rows = [];
      while (i < lines.length && !isBlank(lines[i]) && lines[i].includes('|')) rows.push(splitRow(lines[i++]));
      const cell = (tag, c, k) => '<' + tag + (aligns[k] ? ' style="text-align:' + aligns[k] + '"' : '') + '>' + renderInline(c) + '</' + tag + '>';
      out.push('<div class="table-wrap"><table><thead><tr>' + head.map((c, k) => cell('th', c, k)).join('') + '</tr></thead><tbody>' +
        rows.map(r => '<tr>' + head.map((_, k) => cell('td', r[k] || '', k)).join('') + '</tr>').join('') + '</tbody></table></div>');
      continue;
    }
    if (LIST_RE.test(line)) {
      const r = renderList(lines, i);
      out.push(r.html); i = r.i; continue;
    }
    // paragraph
    const para = [line];
    i++;
    while (i < lines.length && !isBlank(lines[i]) && !startsBlock(lines, i)) para.push(lines[i++]);
    out.push('<p>' + renderInline(para.join(' ')) + '</p>');
  }
  return out.join('\n');
}

// ---------------------------------------------------------------- ```diagram
// "@ caption", "---" (spacer), "label | cell | cell". Cell prefixes: ! accent, ~ dimmed/out of range, # secondary, "." empty.
function renderDiagram(text) {
  const rows = [], captions = [];
  let width = 0;
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd();
    if (!line.trim()) continue;
    if (line.startsWith('@')) { captions.push(line.slice(1).trim()); continue; }
    if (line.trim() === '---') { rows.push(null); continue; }
    const parts = line.split('|').map(p => p.trim());
    rows.push(parts);
    width = Math.max(width, parts.length);
  }
  const cellHtml = (c) => {
    let cls = 'dg-cell', t = c;
    if (t === '.') return '<td class="dg-cell dg-empty"></td>';
    if (t[0] === '!') { cls += ' dg-hi'; t = t.slice(1).trim(); }
    else if (t[0] === '~') { cls += ' dg-dim'; t = t.slice(1).trim(); if (t === 'x' || t === 'X') t = '×'; }
    else if (t[0] === '#') { cls += ' dg-alt'; t = t.slice(1).trim(); }
    return '<td class="' + cls + '">' + renderInline(t) + '</td>';
  };
  let html = '<figure class="diagram">';
  html += '<div class="dg-scroll"><table>';
  for (const r of rows) {
    if (r === null) { html += '<tr class="dg-gap"><td colspan="' + Math.max(width, 1) + '"></td></tr>'; continue; }
    const label = r[0] === '.' ? '' : r[0];
    html += '<tr><th class="dg-label">' + renderInline(label) + '</th>';
    for (let k = 1; k < width; k++) html += k < r.length ? cellHtml(r[k]) : '<td class="dg-cell dg-empty"></td>';
    html += '</tr>';
  }
  html += '</table></div>';
  if (captions.length) html += '<figcaption>' + captions.map(renderInline).join('<br>') + '</figcaption>';
  return html + '</figure>';
}

// ---------------------------------------------------------------- ```explorer
function hydrateExplorers(root) {
  root.querySelectorAll('.explorer[data-spec]').forEach(el => {
    let spec;
    try { spec = JSON.parse(el.getAttribute('data-spec')); }
    catch (e) { el.replaceChildren(h('div', { class: 'explorer-err', text: 'Could not read explorer spec: ' + e.message })); return; }
    el.removeAttribute('data-spec');
    el.replaceChildren(buildExplorer(spec));
  });
}

function buildExplorer(spec) {
  const [gx, gy = 1] = spec.grid || [1, 1];
  const [bx, by = 1] = spec.block || [1, 1];
  const [rows, cols = 1] = spec.data || [1, 1];
  const is2d = gy > 1 || by > 1;
  const total = rows * cols;
  const root = h('div', { class: 'explorer-box' });
  if (spec.title) root.append(h('div', { class: 'ex-title', text: spec.title }));
  if (gx * gy * bx * by > 2048 || total > 2048) {
    root.append(h('div', { class: 'explorer-err', text: 'Too large to draw (' + (gx * gy * bx * by) + ' threads).' }));
    return root;
  }

  const info = h('pre', { class: 'ex-info' }, 'Hover (or tap) a thread to see which element it maps to.');
  const dataCells = new Map();   // flat index -> element
  const threadCells = [];        // for clearing highlights
  let active = null, activeData = null;

  // data grid
  const dataGrid = h('div', { class: 'ex-data', style: 'grid-template-columns: repeat(' + cols + ', var(--ex-cell))' });
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const idx = r * cols + c;
    const cell = h('div', { class: 'ex-dcell', title: 'element [' + r + ', ' + c + '] (flat ' + idx + ')' }, String(idx));
    dataCells.set(idx, cell); dataGrid.append(cell);
  }

  const select = (cellEl, t) => {
    if (active) active.classList.remove('ex-active');
    if (activeData) activeData.classList.remove('ex-hit');
    active = cellEl; cellEl.classList.add('ex-active');
    activeData = t.valid ? dataCells.get(t.flat) : null;
    if (activeData) activeData.classList.add('ex-hit');
    info.textContent = t.text;
  };

  const blocksGrid = h('div', { class: 'ex-blocks', style: 'grid-template-columns: repeat(' + gx + ', auto)' });
  for (let byi = 0; byi < gy; byi++) for (let bxi = 0; bxi < gx; bxi++) {
    const box = h('div', { class: 'ex-block' }, h('div', { class: 'ex-blabel', text: 'block (' + bxi + (gy > 1 ? ', ' + byi : '') + ')' }));
    const tg = h('div', { class: 'ex-threads', style: 'grid-template-columns: repeat(' + bx + ', var(--ex-cell))' });
    for (let ty = 0; ty < by; ty++) for (let tx = 0; tx < bx; tx++) {
      const t = threadInfo(bxi, byi, tx, ty);
      const cell = h('div', { class: 'ex-thread' + (t.valid ? '' : ' ex-warn'), tabindex: '0', role: 'button',
        'aria-label': 'thread ' + tx + ',' + ty + ' of block ' + bxi + ',' + byi }, bx * by <= 64 && !is2d ? String(tx) : '');
      cell.addEventListener('mouseenter', () => select(cell, t));
      cell.addEventListener('focus', () => select(cell, t));
      cell.addEventListener('click', () => select(cell, t));
      threadCells.push(cell); tg.append(cell);
    }
    box.append(tg); blocksGrid.append(box);
  }

  function threadInfo(bxi, byi, tx, ty) {
    const lines = ['blockIdx  = (' + bxi + ', ' + byi + ')', 'threadIdx = (' + tx + ', ' + ty + ')'];
    let flat, valid;
    if (!is2d) {
      const i = bxi * bx + tx;
      lines.push('i = blockIdx.x * blockDim.x + threadIdx.x', '  = ' + bxi + ' * ' + bx + ' + ' + tx + ' = ' + i);
      flat = i; valid = i >= 0 && i < total;
      lines.push(valid ? 'maps to element ' + i + ' (valid)' : 'i = ' + i + ' is past the end (' + total + ' elements): needs a guard');
    } else {
      const col = bxi * bx + tx, row = byi * by + ty;
      lines.push('col = blockIdx.x * blockDim.x + threadIdx.x = ' + bxi + ' * ' + bx + ' + ' + tx + ' = ' + col,
                 'row = blockIdx.y * blockDim.y + threadIdx.y = ' + byi + ' * ' + by + ' + ' + ty + ' = ' + row);
      valid = row < rows && col < cols; flat = row * cols + col;
      if (valid) lines.push('maps to element [' + row + ', ' + col + '] (flat index ' + flat + ', valid)');
      else {
        const why = [];
        if (row >= rows) why.push('row ' + row + ' >= ' + rows);
        if (col >= cols) why.push('col ' + col + ' >= ' + cols);
        lines.push('outside the data (' + why.join(' and ') + '): needs a guard');
      }
    }
    return { valid, flat, text: lines.join('\n') };
  }

  root.append(h('div', { class: 'ex-body' },
    h('div', { class: 'ex-col' }, h('div', { class: 'ex-cap', text: 'launch: grid ' + gx + (gy > 1 ? ' x ' + gy : '') + ' blocks, ' + bx + (by > 1 ? ' x ' + by : '') + ' threads each' }), blocksGrid),
    h('div', { class: 'ex-col' }, h('div', { class: 'ex-cap', text: 'data: ' + rows + ' x ' + cols + (rows === 1 ? ' (' + cols + ' elements)' : '') }), dataGrid)),
    info);
  return root;
}
