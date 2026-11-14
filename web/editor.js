'use strict';
// Editor adapter. Same small API whether CodeMirror 5 loaded from the CDN or not:
//   getValue() setValue(s) setMode(mode) markLine(line, severity, msg) clearMarks() jumpTo(line) focus() refresh()
// `mode` is the language's editor_mode from the API: 'text/x-c++src' (CUDA, Metal) or 'python' (Triton).
//   onChange(fn)   and a `kind` field ('codemirror' | 'textarea').
// handlers = { run(), save(), quote()? } are bound to Ctrl/Cmd+Enter, Ctrl/Cmd+S and (optional) Ctrl/Cmd+'.

function createEditor(host, initial, handlers, mode) {
  if (window.CodeMirror && window.CodeMirror.modes && window.CodeMirror.modes.clike) {
    try { return createCodeMirrorEditor(host, initial, handlers, mode || 'text/x-c++src'); }
    catch (e) { console.warn('CodeMirror failed, using textarea fallback', e); host.replaceChildren(); }
  }
  return createTextareaEditor(host, initial, handlers);   // plain text: no highlighting without CodeMirror
}

function createCodeMirrorEditor(host, initial, handlers, mode) {
  const cm = window.CodeMirror(host, {
    value: initial,
    mode,
    theme: 'pz',
    lineNumbers: true,
    indentUnit: 4,
    tabSize: 4,
    indentWithTabs: false,
    matchBrackets: true,
    gutters: ['CodeMirror-linenumbers', 'pz-gutter'],
    extraKeys: {
      Tab: c => { if (c.somethingSelected()) c.indentSelection('add'); else c.replaceSelection('    ', 'end'); },
      'Shift-Tab': c => c.indentSelection('subtract'),
      'Ctrl-Enter': () => handlers.run(), 'Cmd-Enter': () => handlers.run(),
      'Ctrl-S': () => handlers.save(), 'Cmd-S': () => handlers.save(),
      ...(handlers.quote ? { "Ctrl-'": () => handlers.quote(), "Cmd-'": () => handlers.quote() } : {}),
    },
  });
  cm.setSize('100%', '100%');
  let marks = [];
  return {
    kind: 'codemirror',
    getValue: () => cm.getValue(),
    setValue: s => cm.setValue(s),
    setMode: m => cm.setOption('mode', m),
    onChange: fn => cm.on('change', fn),
    focus: () => cm.focus(),
    refresh: () => cm.refresh(),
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
