'use strict';
// Editor adapter. Same small API whether CodeMirror 5 loaded from the CDN or not:
//   getValue() setValue(s) setMode(mode) markLine(line, severity, msg) clearMarks() jumpTo(line) focus() refresh()
//   `mode` is the language's editor_mode from the API: 'text/x-c++src' (CUDA, Metal) or 'python' (Triton).
//   onChange(fn)   and a `kind` field ('codemirror' | 'textarea').
// handlers = { run(), save(), quote()? } are bound to Ctrl/Cmd+Enter, Ctrl/Cmd+S and (optional) Ctrl/Cmd+'.
// opts = { lint: {kind, id, track?, getLang?}, names: [...] } enables live checks and autocomplete context.
//
// Autocomplete: document words + web/hints_data.js (Triton/CUDA) + page context names, ranked by prefix then
// case-insensitive substring.  The popup opens after two word characters or after `.` / `::`; Ctrl-Space opens it
// manually.  Tab/Enter accept only while the popup is open.  Closebrackets and Ctrl-/ comment toggling are on.

const PZ_LIVE_COMPILE_KEY = 'pz.livecompile';

function editorContextNames(track, id) {
  const c = window.EDITOR_HINTS && window.EDITOR_HINTS.context;
  return (c && c[track] && c[track][id]) || [];
}

function createEditor(host, initial, handlers, mode, opts) {
  opts = opts || {};
  if (window.CodeMirror && window.CodeMirror.modes && window.CodeMirror.modes.clike) {
    try { return createCodeMirrorEditor(host, initial, handlers, mode || 'text/x-c++src', opts); }
    catch (e) { console.warn('CodeMirror failed, using textarea fallback', e); host.replaceChildren(); }
  }
  return createTextareaEditor(host, initial, handlers);   // plain text: no highlighting without CodeMirror
}

// ---------------------------------------------------------------- autocomplete
function pzHintLang(opts, mode) {
  return (opts.getLang && opts.getLang()) || opts.lang || (mode === 'python' ? 'triton' : 'cuda');
}

function pzHintNames(opts) {
  return (opts.names || []).map(x => (typeof x === 'string' ? { name: x } : x)).filter(x => x && x.name);
}

function pzDocWords(cm) {
  const words = new Set();
  for (const m of cm.getValue().matchAll(/[A-Za-z_]\w{1,}/g)) words.add(m[0]);
  return [...words];
}

function pzHintItem(name, sig, doc, text) {
  return { text: text == null ? name : text, displayText: text == null ? name : text, sig: sig || '', doc: doc || '',
           full: name, render: pzRenderHint };
}

function pzHintRank(name, prefix) {
  if (!prefix) return 3;
  if (name.startsWith(prefix)) return 0;
  const n = name.toLowerCase(), p = prefix.toLowerCase();
  if (n.startsWith(p)) return 1;
  return n.includes(p) ? 2 : 99;
}

function pzHintWord(cm) {
  const cur = cm.getCursor();
  const before = cm.getLine(cur.line).slice(0, cur.ch);
  const m = /([A-Za-z_]\w*)$/.exec(before);
  return { word: m ? m[1] : '', ch: cur.ch };
}

function pzHintMember(cm) {
  const cur = cm.getCursor();
  const before = cm.getLine(cur.line).slice(0, cur.ch);
  // A base ending in '.' or '::', optionally followed by the beginning of a member name.
  const m = /((?:[A-Za-z_]\w*(?:::|\.))+)([A-Za-z_]\w*)?$/.exec(before);
  if (!m) return null;
  return { base: m[1], word: m[2] || '' };
}

function pzInCommentOrString(cm) {
  const tok = cm.getTokenAt(cm.getCursor());
  return /comment|string/.test(tok.type || '');
}

function pzHintList(cm, opts) {
  const lang = pzHintLang(opts, cm.getOption('mode'));
  const member = opts.memberPrefix || null;
  const word = pzHintWord(cm);
  const prefix = member ? word.word : word.word;
  const from = CodeMirror.Pos(cm.getCursor().line, word.ch - prefix.length);
  const items = [];
  const seen = new Set();

  if (member) {
    for (const e of (window.EDITOR_HINTS && window.EDITOR_HINTS[lang]) || []) {
      if (!e.name.startsWith(member) || e.name.length === member.length) continue;
      const rest = e.name.slice(member.length);
      if (pzHintRank(rest, prefix) >= 99 || seen.has(rest)) continue;
      seen.add(rest);
      items.push({ ...pzHintItem(e.name, e.sig, e.doc, rest), rank: pzHintRank(rest, prefix) });
    }
  } else {
    const dict = ((window.EDITOR_HINTS && window.EDITOR_HINTS[lang]) || [])
      .map(e => ({ ...pzHintItem(e.name, e.sig, e.doc), rank: pzHintRank(e.name, prefix) }))
      .filter(e => e.rank < 99);
    const context = pzHintNames(opts).map(e => ({ ...pzHintItem(e.name, e.sig, e.doc), rank: pzHintRank(e.name, prefix) }))
      .filter(e => e.rank < 99);
    const docs = pzDocWords(cm).map(e => ({ ...pzHintItem(e, '', '', e), rank: pzHintRank(e, prefix) }))
      .filter(e => e.rank < 99);
    for (const e of [...context, ...dict, ...docs]) {
      if (e.text === prefix || seen.has(e.text)) continue;
      seen.add(e.text);
      items.push(e);
    }
  }
  items.sort((a, b) => (a.rank - b.rank) || a.text.localeCompare(b.text));
  if (!items.length) return null;
  return { list: items.slice(0, 30), from, to: cm.getCursor() };
}

function pzRenderHint(el, self, data) {
  const name = document.createElement('span');
  name.className = 'pz-hint-name';
  name.textContent = data.displayText || data.text;
  el.append(name);
  const meta = data.sig || data.doc;
  if (meta) {
    const doc = document.createElement('span');
    doc.className = 'pz-hint-meta';
    doc.textContent = meta;
    doc.title = [data.sig, data.doc].filter(Boolean).join(' — ');
    el.append(doc);
  }
}

function pzOpenHints(cm, hintFn, memberPrefix) {
  if (cm.state.completionActive) cm.state.completionActive.close();
  cm.showHint({ hint: hintFn, completeSingle: false, memberPrefix: memberPrefix || null });
}

// ---------------------------------------------------------------- live lint
function pzAnnotations(cm, diags) {
  return (diags || []).map(d => {
    const line = clamp((d.line || 1) - 1, 0, cm.lastLine());
    const text = cm.getLine(line) || '';
    const col = d.col ? clamp(d.col - 1, 0, text.length) : 0;
    const endLine = d.end_line ? clamp(d.end_line - 1, line, cm.lastLine()) : line;
    const endText = cm.getLine(endLine) || '';
    const endCol = d.end_col ? clamp(d.end_col - 1, 0, endText.length) : (endLine === line ? text.length : endText.length);
    return {
      from: CodeMirror.Pos(line, col), to: CodeMirror.Pos(endLine, endCol),
      severity: d.severity === 'warning' ? 'warning' : 'error',
      message: d.message || '', source: d.source || '',
    };
  });
}

function pzSetLintStatus(el, diags, skipped) {
  const errs = diags.filter(d => d.severity === 'error').length;
  const warns = diags.length - errs;
  const parts = [];
  if (errs) parts.push(errs + (errs === 1 ? ' problem' : ' problems'));
  else if (warns) parts.push(warns + (warns === 1 ? ' warning' : ' warnings'));
  if (skipped === 'busy') parts.push('compile check skipped while a run is in progress');
  if (!parts.length) parts.push('no problems');
  el.textContent = parts.join(' · ');
  el.className = 'lint-status ' + (skipped === 'busy' ? 'warn' : errs ? 'err' : warns ? 'warn' : 'ok');
}

function pzMakeLint(cm, host, opts) {
  const cfg = opts.lint;
  const getLang = () => (opts.getLang && opts.getLang()) || opts.lang || 'cuda';
  const bar = h('div', { class: 'lint-bar' });
  const status = h('span', { class: 'lint-status ok', 'aria-live': 'polite', text: '' });
  const toggle = h('button', { class: 'btn small lint-toggle', type: 'button' });
  bar.append(status);
  host.append(bar);
  let seq = 0, timer = null, doneCb = null, last = [], compileOn = lsGet(PZ_LIVE_COMPILE_KEY, '1') !== '0';
  const isCuda = () => getLang() === 'cuda';

  const updateToggle = () => {
    toggle.textContent = 'Compile check: ' + (compileOn ? 'on' : 'off');
    toggle.title = compileOn ? 'Turn the nvcc compile check off (static checks stay on)' : 'Turn the nvcc compile check on';
    toggle.setAttribute('aria-pressed', compileOn ? 'true' : 'false');
  };
  if (isCuda()) { updateToggle(); bar.append(toggle); }
  toggle.addEventListener('click', () => {
    compileOn = !compileOn;
    lsSet(PZ_LIVE_COMPILE_KEY, compileOn ? '1' : '0');
    updateToggle();
    seq += 1;
    if (timer) { clearTimeout(timer); timer = null; }
    if (cm.performLint) cm.performLint();
  });

  const payload = (text, compile) => ({
    kind: cfg.kind, id: cfg.id, code: text, compile,
    track: cfg.kind === 'puzzle' ? getLang() : 'arena', lang: getLang(),
  });
  const render = mine => d => {
    if (mine !== seq) return;
    last = d.diagnostics || [];
    if (doneCb) doneCb(pzAnnotations(cm, last));
    pzSetLintStatus(status, last, d.compile_skipped || null);
  };
  const failed = mine => () => {
    if (mine !== seq) return;
    status.textContent = 'checks unavailable';
    status.className = 'lint-status err';
    if (doneCb) doneCb([]);
  };

  const getAnnotations = (text, done) => {
    const mine = ++seq;
    doneCb = done;
    if (timer) { clearTimeout(timer); timer = null; }
    last = [];
    if (isCuda()) {
      if (!toggle.isConnected) bar.append(toggle);
      updateToggle();
      toggle.style.display = '';
    } else {
      toggle.style.display = 'none';
    }
    status.textContent = 'checking…';
    status.className = 'lint-status ok';
    post('/api/lint', payload(text, false)).then(staticRes => {
      if (mine !== seq) return;
      render(mine)(staticRes);
      if (!isCuda() || !compileOn) return;
      timer = setTimeout(() => {
        if (mine !== seq) return;
        post('/api/lint', payload(text, true)).then(compileRes => {
          if (mine !== seq) return;
          render(mine)(compileRes);          // the server includes the static diagnostics too
          timer = null;
        }).catch(failed(mine));
      }, 1000);
    }).catch(failed(mine));
  };
  cm.setOption('lint', { getAnnotations, async: true, delay: 500, highlightLines: true, tooltips: true });
  return {
    getDiagnostics: () => last,
    getStatus: () => status.textContent,
    performLint: () => cm.performLint && cm.performLint(),
    isCompileOn: () => compileOn,
  };
}

// ---------------------------------------------------------------- CodeMirror
function createCodeMirrorEditor(host, initial, handlers, mode, opts) {
  const hintContext = { lang: opts.lang, getLang: opts.getLang, names: opts.names };
  const hintFn = (c, o) => pzHintList(c, Object.assign({}, hintContext, { memberPrefix: (o && o.memberPrefix) || null }));
  const cm = window.CodeMirror(host, {
    value: initial,
    mode,
    theme: 'pz',
    lineNumbers: true,
    indentUnit: 4,
    tabSize: 4,
    indentWithTabs: false,
    matchBrackets: true,
    autoCloseBrackets: true,
    gutters: ['CodeMirror-linenumbers', 'pz-gutter'].concat(opts.lint && opts.lint.kind ? ['CodeMirror-lint-markers'] : []),
    extraKeys: {
      Tab: c => {
        if (c.state.completionActive && c.state.completionActive.widget) { c.state.completionActive.pick(); return; }
        if (c.somethingSelected()) c.indentSelection('add'); else c.replaceSelection('    ', 'end');
      },
      Enter: c => {
        if (c.state.completionActive && c.state.completionActive.widget) { c.state.completionActive.pick(); return; }
        c.execCommand('newlineAndIndent');
      },
      Esc: c => { if (c.state.completionActive && c.state.completionActive.widget) c.state.completionActive.close(); },
      'Ctrl-Space': c => {
        if (c.state.completionActive) c.state.completionActive.close();
        const m = pzHintMember(c);
        pzOpenHints(c, hintFn, m && m.base);
      },
      'Ctrl-/': c => c.execCommand('toggleComment'),
      'Cmd-/': c => c.execCommand('toggleComment'),
      'Ctrl-Enter': () => handlers.run(), 'Cmd-Enter': () => handlers.run(),
      'Ctrl-S': () => handlers.save(), 'Cmd-S': () => handlers.save(),
      ...(handlers.quote ? { "Ctrl-'": () => handlers.quote(), "Cmd-'": () => handlers.quote() } : {}),
    },
  });
  cm.setSize('100%', '100%');

  cm.on('change', (c, change) => {
    if (change.origin !== '+input' || !change.text || !change.text.length) return;
    if (pzInCommentOrString(c)) return;
    const typed = change.text.join('');
    const member = pzHintMember(c);
    // A dot/:: may arrive while a normal word popup is open: switch that popup to member mode.
    if (member && member.base && /[.:]/.test(typed)) { pzOpenHints(c, hintFn, member.base); return; }
    if (c.state.completionActive || c.somethingSelected()) return;
    if (member && member.base) { pzOpenHints(c, hintFn, member.base); return; }
    const w = pzHintWord(c);
    if (w.word.length >= 2) pzOpenHints(c, hintFn, null);
  });

  const lint = opts.lint && opts.lint.kind ? pzMakeLint(cm, host, opts) : null;

  let marks = [];
  return {
    kind: 'codemirror',
    getValue: () => cm.getValue(),
    setValue: s => cm.setValue(s),
    setMode: m => cm.setOption('mode', m),
    onChange: fn => cm.on('change', fn),
    focus: () => cm.focus(),
    refresh: () => cm.refresh(),
    getDiagnostics: () => (lint ? lint.getDiagnostics() : []),
    getLintStatus: () => (lint ? lint.getStatus() : ''),
    lintNow: () => (lint ? lint.performLint() : null),
    clearMarks() {
      for (const m of marks) { cm.removeLineClass(m, 'background', 'pz-line-err'); cm.removeLineClass(m, 'background', 'pz-line-warn'); cm.setGutterMarker(m, 'pz-gutter', null); }
      marks = [];
    },
    markLine(line, severity, msg) {
      const n = clamp(line - 1, 0, cm.lastLine());
      const warn = severity === 'warning';
      cm.addLineClass(n, 'background', warn ? 'pz-line-warn' : 'pz-line-err');
      cm.setGutterMarker(n, 'pz-gutter', h('span', { class: 'pz-mark ' + (warn ? 'warn' : 'err'), title: msg || '', text: warn ? '!' : '●' }));
      marks.push(n);
    },
    jumpTo(line) {
      const n = clamp(line - 1, 0, cm.lastLine());
      cm.setCursor({ line: n, ch: 0 });
      cm.scrollIntoView({ line: n, ch: 0 }, 80);
      cm.focus();
    },
  };
}

function createTextareaEditor(host, initial, handlers) {
  const LH = 20; // line height in px: gutter, highlight layer and textarea must agree
  const ta = h('textarea', { class: 'ta-input', spellcheck: 'false', autocapitalize: 'off', autocomplete: 'off', wrap: 'off', 'aria-label': 'code editor' });
  const gutter = h('div', { class: 'ta-gutter' });
  const gutterInner = h('div', { class: 'ta-gutter-inner' });
  gutter.append(gutterInner);
  const hl = h('div', { class: 'ta-hl' });
  const root = h('div', { class: 'ta-editor', style: '--lh:' + LH + 'px' }, gutter, h('div', { class: 'ta-body' }, hl, ta));
  host.append(root);
  ta.value = initial;
  let listeners = [];
  const marks = new Map(); // line -> {severity, msg}

  function lineCount() { return ta.value.split('\n').length; }
  function drawGutter() {
    const n = lineCount();
    gutterInner.replaceChildren();
    for (let k = 1; k <= n; k++) {
      const m = marks.get(k);
      gutterInner.append(h('div', { class: 'ta-ln' + (m ? ' ' + (m.severity === 'warning' ? 'warn' : 'err') : ''), title: m ? m.msg : null }, String(k)));
    }
  }
  function drawHl() {
    hl.replaceChildren();
    for (const [k, m] of marks) hl.append(h('div', { class: 'ta-hl-line ' + (m.severity === 'warning' ? 'warn' : 'err'), style: 'top:' + ((k - 1) * LH) + 'px' }));
  }
  function syncScroll() {
    gutterInner.style.transform = 'translateY(' + (-ta.scrollTop) + 'px)';
    hl.style.transform = 'translate(' + (-ta.scrollLeft) + 'px,' + (-ta.scrollTop) + 'px)';
  }
  ta.addEventListener('scroll', syncScroll);
  ta.addEventListener('input', () => { drawGutter(); listeners.forEach(f => f()); });
  ta.addEventListener('keydown', e => {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key === 'Enter') { e.preventDefault(); handlers.run(); return; }
    if (mod && (e.key === 's' || e.key === 'S')) { e.preventDefault(); handlers.save(); return; }
    if (mod && e.key === "'" && handlers.quote) { e.preventDefault(); handlers.quote(); return; }
    if (e.key === 'Tab' && !e.altKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const s = ta.selectionStart, t = ta.selectionEnd;
      if (e.shiftKey) {
        // un-indent the current line by up to 4 spaces
        const ls = ta.value.lastIndexOf('\n', s - 1) + 1;
        const m = /^ {1,4}/.exec(ta.value.slice(ls));
        if (m) { ta.setRangeText('', ls, ls + m[0].length, 'preserve'); ta.selectionStart = Math.max(ls, s - m[0].length); ta.selectionEnd = Math.max(ls, t - m[0].length); ta.dispatchEvent(new Event('input')); }
        return;
      }
      ta.setRangeText('    ', s, t, 'end');
      ta.dispatchEvent(new Event('input'));
    }
  });
  drawGutter();
  return {
    kind: 'textarea',
    setMode() { /* the textarea has no syntax mode */ },
    getValue: () => ta.value,
    setValue(s) { ta.value = s; drawGutter(); listeners.forEach(f => f()); },
    onChange: fn => listeners.push(fn),
    focus: () => ta.focus(),
    refresh() { syncScroll(); },
    getDiagnostics: () => [],
    getLintStatus: () => '',
    lintNow: () => null,
    clearMarks() { marks.clear(); drawGutter(); drawHl(); },
    markLine(line, severity, msg) { marks.set(line, { severity, msg }); drawGutter(); drawHl(); },
    jumpTo(line) {
      const lines = ta.value.split('\n');
      const n = clamp(line, 1, lines.length);
      let pos = 0;
      for (let k = 0; k < n - 1; k++) pos += lines[k].length + 1;
      ta.focus();
      ta.setSelectionRange(pos, pos);
      ta.scrollTop = Math.max(0, (n - 1) * LH - ta.clientHeight / 3);
      syncScroll();
    },
  };
}
