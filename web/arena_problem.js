'use strict';
// Problem page (#/arena/<slug>[/editorial|/solutions|/submissions]): LeetCode-style split view.
// Left: Description | Editorial | Solutions | Submissions. Right: toolbar + editor + console (arena_console.js).

const PROBLEM_TABS = ['description', 'editorial', 'solutions', 'submissions'];

async function showArenaProblem(slug, tab) {
  tab = PROBLEM_TABS.includes(tab) ? tab : 'description';
  const cur = state.current;
  if (cur && cur.arena && cur.slug === slug) { cur.setTab(tab); return; }   // only the tab changed
  await leave();
  const token = state.routeToken;
  setNav('arena');
  view.className = 'puzzle arena-problem';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  let data;
  try {
    if (!state.puzzles.length) await loadPuzzles().catch(() => {});
    await loadArenaIndex().catch(() => {});
    await loadSystem();
    data = await api('/api/arena/problem/' + encodeURIComponent(slug));
  } catch (e) {
    if (token !== state.routeToken) return;
    view.className = 'home';
    view.replaceChildren(h('div', { class: 'pad' }, h('div', { class: 'banner banner-err', text: 'Could not load problem "' + slug + '": ' + e.message }),
      h('p', {}, h('a', { href: '#/arena' }, '← Back to all problems'))));
    return;
  }
  if (token !== state.routeToken) return;
  document.title = pageTitle(problemLabel(data), APP.practiceTrack);
  const A = buildArenaPage(data);
  state.current = A;
  view.replaceChildren(A.root);
  A.mountEditor();               // CodeMirror needs the element in the DOM to measure it
  A.setTab(tab);
  showConsoleTab(A, 'testcase');
  pollSystem(() => state.current === A, () => setArenaRunUI(A, 'run', state.running));
}

const langMode = (A, id) => ((A.data.languages.find(l => l.id === id) || {}).editor_mode) || 'text/x-c++src';

function buildArenaPage(data) {
  // Normalise old (pre-A1.4) payloads too: they had only {id,name,ext,editor_mode}
  // and no progress_languages/language_notes.  The owner's server may still be
  // running the old Python until it is restarted, and the app must keep working.
  const rawLangs = data.languages || [];
  const langs = rawLangs.map(l => ({
    ...l,
    available: l.available !== undefined ? !!l.available
      : !!((data.starters && data.starters[l.id] != null) || (data.code && data.code[l.id] != null)),
    solved: l.solved !== undefined ? !!l.solved
      : (l.id === 'cuda' && data.progress && data.progress.status === 'solved'),
    status: l.status || 'full', reason: l.reason || '', note: l.note || '', learner_note: l.learner_note || '',
  }));
  const firstLang = langs.find(l => l.available) || langs[0] || { id: 'cuda' };
  const A = { arena: true, slug: data.slug, data, lang: firstLang.id, codes: { ...data.code }, dirty: false, loading: true,
    saveTimer: null, editor: null, panels: {}, result: null, lsPrefix: 'ar', tab: null };
  initCases(A);

  // ---- left: tabs + panel
  const tabEls = {};
  const tabBar = h('div', { class: 'ptabs', role: 'tablist' },
    h('a', { class: 'ptab back', href: '#/arena', title: 'Back to the problem list' }, '‹ ' + APP.practiceTrack),
    PROBLEM_TABS.map(t => (tabEls[t] = h('a', { class: 'ptab', role: 'tab', href: '#/arena/' + data.slug + (t === 'description' ? '' : '/' + t) }, APP.problemTabs[t]))));
  const panelHost = h('div', { class: 'lesson-scroll ar-panel' });
  const builders = { description: buildDescription, editorial: buildEditorial, solutions: buildSolutions, submissions: buildSubmissions };
  A.setTab = t => {
    A.tab = t;
    for (const [k, el] of Object.entries(tabEls)) { el.classList.toggle('active', k === t); el.setAttribute('aria-selected', k === t ? 'true' : 'false'); }
    if (!A.panels[t]) A.panels[t] = builders[t](A);
    else if (t === 'submissions' && A.renderSubmissions) A.renderSubmissions();
    panelHost.replaceChildren(A.panels[t]);
    panelHost.scrollTop = 0;
  };
  const lessonCol = h('div', { class: 'col-lesson' }, tabBar, panelHost);

  // ---- right: toolbar, editor, console
  A.statusSave = h('span', { class: 'save-status muted', text: 'saved' });
  A.runBtn = h('button', { class: 'btn run', title: "Run the testcases (Ctrl/Cmd+')", onclick: () => arenaExecute(A, 'run') });
  A.submitBtn = h('button', { class: 'btn primary submit', title: 'Submit: all tests, sanitizers, benchmark (Ctrl/Cmd+Enter)', onclick: () => arenaExecute(A, 'submit') });
  const langOptionText = l => {
    let t = l.name || APP.languageFallback;
    if (l.solved) t += ' ✔';
    if (l.status === 'adapted') t += ' · adapted';
    if (!l.available) t += ' — ' + (l.status === 'none' ? APP.languageUnavailable : APP.languageComingSoon);
    return t;
  };
  const adaptedGeneric = 'the task is the same; the CUDA-specific technique in the editorial does not apply.';
  const langOptionTitle = l => {
    if (!l.available) return (l.status === 'none' ? APP.languageUnavailable : APP.languageComingSoon) + (l.reason ? ' — ' + l.reason : '');
    if (l.status === 'adapted') return 'Adapted for Triton: ' + (l.learner_note || adaptedGeneric);
    return '';
  };
  const langSel = h('select', { class: 'lang-select', 'aria-label': 'Language', onchange: e => switchLanguage(A, e.target.value) },
    langs.map(l => h('option', { value: l.id, text: langOptionText(l), disabled: !l.available, title: langOptionTitle(l) })));
  A.langNote = h('span', { class: 'lang-note muted', 'aria-live': 'polite' });
  A.updateLangNote = () => {
    const l = langs.find(x => x.id === A.lang) || {};
    if (!l.available || l.status !== 'adapted') { A.langNote.textContent = ''; A.langNote.title = ''; return; }
    const text = 'Adapted for Triton: ' + (l.learner_note || adaptedGeneric);
    A.langNote.textContent = text;
    A.langNote.title = text;
  };
  A.refreshLangOptions = () => {
    [...langSel.options].forEach((opt, i) => {
      const l = langs[i];
      if (!l) return;
      opt.textContent = langOptionText(l);
      opt.disabled = !l.available;
      opt.title = langOptionTitle(l);
    });
    langSel.value = A.lang;
    A.updateLangNote();
  };
  const resetBtn = inlineConfirm({ label: 'Reset', prompt: 'Reset to the starter code?', yes: 'Yes, reset', onYes: () => resetArenaCode(A) });
  const editorHost = h('div', { class: 'editor-host' });
  const toolbar = h('div', { class: 'toolbar' }, langSel, h('span', { class: 'spacer' }), A.statusSave, resetBtn,
    h('button', { class: 'btn', title: 'Save (Ctrl/Cmd+S)', onclick: () => saveArena(A, true) }, 'Save'), A.runBtn, A.submitBtn);
  A.guardEl = h('div', { class: 'run-guard-host' });
  const colEditor = h('div', { class: 'editor-pane' }, toolbar, A.langNote, A.guardEl, editorHost);
  const colRight = h('div', { class: 'col-right' }, colEditor, h('div', { class: 'divider h', role: 'separator', 'aria-orientation': 'horizontal', title: 'Drag to resize' }), buildConsole(A));
  const root = h('div', { class: 'pz arena' + (lsGet('ar.console', '1') === '0' ? ' con-collapsed' : '') },
    h('div', { class: 'pz-main' }, lessonCol, h('div', { class: 'divider v', role: 'separator', 'aria-orientation': 'vertical', title: 'Drag to resize' }), colRight));
  Object.assign(A, { root, colRight, editorHost, langSel, langs });
  setupDividers(A);
  setArenaRunUI(A, 'run', state.running);

  A.mountEditor = () => {
    A.editor = createEditor(editorHost, A.codes[A.lang], {
      run: () => arenaExecute(A, 'submit'), quote: () => arenaExecute(A, 'run'), save: () => saveArena(A, true) }, langMode(A, A.lang), {
      getLang: () => A.lang,
      lint: { kind: 'arena', id: data.slug },
      names: (data.params || []).map(p => ({ name: p.name, sig: p.type + (p.role === 'out' ? ' (out)' : '') })),
    });
    A.editor.onChange(() => { if (A.loading) return; A.editor.clearMarks(); scheduleArenaSave(A); });
    A.loading = false;
    A.updateLangNote();
    if (window.ResizeObserver) new ResizeObserver(() => A.editor && A.editor.refresh()).observe(editorHost);
  };
  A.setCode = (code, lang) => {
    const target = lang && langs.find(l => l.id === lang);
    if (target && target.id !== A.lang && target.available) {
      A.lang = target.id; langSel.value = target.id; A.editor.setMode(langMode(A, target.id));
      setArenaRunUI(A, 'run', state.running); A.updateLangNote();
      if (A.updateRequirements) A.updateRequirements();
    }
    A.editor.setValue(code);       // onChange marks it dirty and autosaves
    A.editor.focus();
  };
  A.copyCode = async (code, lang) => {
    const target = lang && (A.langs || []).find(l => l.id === lang);
    if (lang && (!target || !target.available)) return false;
    if (lang && lang !== A.lang) await saveArena(A, true);
    A.setCode(code, lang);
    return true;
  };
  const eds = {};
  A.loadEditorial = () => {
    const lang = A.lang;
    if (eds[lang]) return eds[lang];
    return (eds[lang] = api('/api/arena/problem/' + data.slug + '/editorial?lang=' + encodeURIComponent(lang))
      .then(ed => {
        // A server started before A1.4 ignores ?lang and returns the CUDA files.
        if (ed.language && ed.language !== lang) throw new Error('The server is still running the old language API; restart it to load the ' + lang + ' editorial.');
        return ed;
      })
      .catch(e => { delete eds[lang]; throw e; }));
  };
  A.invalidateEditorial = () => { delete eds[A.lang]; };
  A.leave = async () => { if (A.dirty) await saveArena(A); };
  A.onKey = e => {
    if (e.key === 'Enter') { e.preventDefault(); arenaExecute(A, 'submit'); }
    else if (e.key === "'") { e.preventDefault(); arenaExecute(A, 'run'); }
    else if (e.key === 's' || e.key === 'S') { e.preventDefault(); saveArena(A, true); }
  };
  A.beacon = () => { try { fetch('/api/arena/problem/' + A.slug + '/save', { method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lang: A.lang, code: A.editor.getValue() }) }); } catch (e) { /* best effort */ } };
  return A;
}

// ---- saving
function setArenaStatus(A, text, bad) { A.statusSave.textContent = text; A.statusSave.classList.toggle('bad', !!bad); }
function scheduleArenaSave(A) {
  A.dirty = true;
  setArenaStatus(A, 'saving…');
  clearTimeout(A.saveTimer);
  A.saveTimer = setTimeout(() => saveArena(A), 800);
}
async function saveArena(A, force) {
  clearTimeout(A.saveTimer);
  if (!A.dirty && !force) return;
  const code = A.editor.getValue(), lang = A.lang;
  A.dirty = false; A.codes[lang] = code;
  setArenaStatus(A, 'saving…');
  try {
    await post('/api/arena/problem/' + A.slug + '/save', { lang, code });
    if (!A.dirty) setArenaStatus(A, 'saved');
  } catch (e) { A.dirty = true; setArenaStatus(A, 'save failed: ' + e.message, true); }
}
async function resetArenaCode(A) {
  try {
    const d = await post('/api/arena/problem/' + A.slug + '/reset', { lang: A.lang });
    A.loading = true; A.editor.setValue(d.code); A.loading = false;
    A.codes[A.lang] = d.code; A.editor.clearMarks(); A.dirty = false; setArenaStatus(A, 'saved');
  } catch (e) { setArenaStatus(A, 'reset failed: ' + e.message, true); }
}
async function switchLanguage(A, lang) {
  if (lang === A.lang) return;
  const target = (A.langs || []).find(l => l.id === lang);
  if (!target || !target.available) { A.refreshLangOptions(); return; }
  await saveArena(A, true);
  A.lang = lang;
  A.invalidateEditorial();
  A.panels.editorial = A.panels.solutions = null;
  A.editor.setMode(langMode(A, lang));
  setArenaRunUI(A, 'run', state.running);
  A.updateLangNote();
  if (A.updateRequirements) A.updateRequirements();
  A.loading = true; A.editor.setValue(A.codes[lang] != null ? A.codes[lang] : (A.data.starters[lang] || '')); A.loading = false;
  A.editor.clearMarks();
  if (A.tab === 'editorial' || A.tab === 'solutions') A.setTab(A.tab);
}
