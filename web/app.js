'use strict';
// Single-page app shell: hash routing, top nav, the Puzzles track (home + puzzle page).
// Routes: #/ landing (landing.js) · #/puzzles · #/puzzles/<id> (the CUDA track) · #/learn/<track>[/<id>] (Triton, Metal) · #/arena (arena_list.js) · #/arena/lists/<list> ·
//         #/viz-demo (every visual component, web/viz/demo.js) · #/arena/<slug>[/editorial|/solutions|/submissions] (arena_problem.js) · #/p/<id> redirects to #/puzzles/<id>.
// Display names come from config.js (window.APP). Talks only to the API in server.py.

const state = { puzzles: [], trackPuzzles: {}, system: null, gpu: null, running: false, current: null, routeToken: 0, cleanup: null };
const view = document.getElementById('view');

// ---------------------------------------------------------------- data helpers
const byId = id => state.puzzles.find(p => p.id === id);
async function loadPuzzles() {
  const d = await api('/api/puzzles');
  state.puzzles = d.puzzles.slice().sort((a, b) => a.number - b.number);
}
/** Puzzles of a track: the CUDA list is state.puzzles (it feeds the arena links); the others are fetched from /api/track/<t>/puzzles. */
const trackList = track => track === 'cuda' ? state.puzzles : (state.trackPuzzles[track] || []);
async function loadTrack(track) {
  if (track === 'cuda') return loadPuzzles();
  const d = await api('/api/track/' + track + '/puzzles');
  state.trackPuzzles[track] = d.puzzles.slice().sort((a, b) => a.number - b.number);
}
const puzzleHref = (track, id) => (track === 'cuda' ? '#/puzzles/' : '#/learn/' + track + '/') + id;
const puzzleApi = (track, id) => (track === 'cuda' ? '/api/puzzle/' : '/api/track/' + track + '/puzzle/') + encodeURIComponent(id);
const trackName = track => (APP.tracks[track] || {}).name || track;
function chapters(list) {
  const out = [];
  for (const p of (list || state.puzzles)) {
    let c = out.find(c => c.name === p.chapter);
    if (!c) out.push(c = { name: p.chapter, puzzles: [] });
    c.puzzles.push(p);
  }
  return out;
}
function badge(p) {
  const pr = p.progress;
  if (pr && pr.solved) return h('span', { class: 'badge solved', title: 'Solved. Best score ' + pr.best, text: '✔ ' + pr.best });
  if (pr && pr.attempts) return h('span', { class: 'badge tried', title: pr.attempts + ' attempt(s)', text: 'best ' + pr.best });
  return h('span', { class: 'badge new', text: 'new' });
}
const pad2 = n => String(n).padStart(2, '0');

// ---------------------------------------------------------------- routing + nav
function setNav(active) {
  document.querySelectorAll('#topbar .nav-link').forEach(a => {
    const on = a.dataset.nav === active;
    a.classList.toggle('active', on);
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
}
function initTheme() {
  const btn = document.getElementById('theme-toggle');
  const set = light => {
    if (light) document.documentElement.dataset.theme = 'light'; else delete document.documentElement.dataset.theme;
    lsSet('pz.theme', light ? 'light' : 'dark');
    btn.setAttribute('aria-pressed', light ? 'true' : 'false');
    btn.title = light ? 'Light theme on. Click for dark.' : 'Dark theme on. Click for light.';
  };
  btn.addEventListener('click', () => set(document.documentElement.dataset.theme !== 'light'));
  btn.setAttribute('aria-pressed', document.documentElement.dataset.theme === 'light' ? 'true' : 'false');
  btn.title = document.documentElement.dataset.theme === 'light' ? 'Light theme on. Click for dark.' : 'Dark theme on. Click for light.';
}
function initChrome() {
  initTheme();
  document.querySelector('#topbar .brand-text').textContent = APP.platform;
  document.querySelector('#topbar .nav-link[data-nav="puzzles"]').textContent = APP.learnShort;
  for (const t of ['triton', 'metal']) document.querySelector('#topbar .nav-link[data-nav="' + t + '"]').textContent = APP.tracks[t].short;
  document.querySelector('#topbar .nav-link[data-nav="arena"]').textContent = APP.practiceTrack;
}

function route() {
  const hash = location.hash;
  let m;
  if ((m = /^#\/p\/([\w.-]+)/.exec(hash))) { location.replace('#/puzzles/' + m[1]); return; }   // old links; hashchange re-runs route()
  if ((m = /^#\/puzzles\/([\w.-]+)/.exec(hash))) return showPuzzle(m[1]);
  if (/^#\/learn\/cuda\/?$/.test(hash)) { location.replace('#/puzzles'); return; }
  if ((m = /^#\/learn\/(triton|metal)\/([\w.-]+)/.exec(hash))) return showPuzzle(m[2], m[1]);
  if ((m = /^#\/learn\/(triton|metal)\/?$/.exec(hash))) return showTrackHome(m[1]);
  if (/^#\/puzzles\/?$/.test(hash)) return showPuzzlesHome();
  if ((m = /^#\/arena\/lists\/([\w.-]+)/.exec(hash))) return showArenaList(m[1]);
  if (/^#\/arena\/?$/.test(hash)) return showArenaList();
  if ((m = /^#\/arena\/([\w.-]+?)(?:\/(editorial|solutions|submissions))?\/?$/.exec(hash))) return showArenaProblem(m[1], m[2]);
  if (/^#\/viz-demo\/?$/.test(hash)) return showVizDemo();
  if (!hash || hash === '#' || hash === '#/') return showLanding();
  if (hash.startsWith('#/')) return showNotFound();
  // plain "#heading" anchors inside a lesson are handled by the lesson's own click handler
}
window.addEventListener('hashchange', route);

async function showNotFound() {
  await leave();
  setNav(null);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'pad' }, h('div', { class: 'banner banner-err', text: 'There is nothing at ' + location.hash }), h('p', {}, h('a', { href: '#/' }, '← Back to ' + APP.platform))));
}

async function leave() {
  state.routeToken++;
  const p = state.current;
  state.current = null;
  if (state.cleanup) { const c = state.cleanup; state.cleanup = null; c(); }
  if (p && p.leave) await p.leave();
  else if (p && p.dirty) await saveNow(p);
}

// ---------------------------------------------------------------- home
async function showPuzzlesHome() {
  await leave();
  setNav('puzzles');
  const token = state.routeToken;
  document.title = pageTitle(APP.learnTrack, APP.platform);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  try { await Promise.all([loadPuzzles(), loadSystem()]); } catch (e) { view.replaceChildren(h('div', { class: 'banner banner-err pad' }, 'Could not load puzzles: ' + e.message)); return; }
  if (token !== state.routeToken) return;
  if (!state.gpu) { try { state.gpu = await api('/api/gpu'); } catch (e) { state.gpu = { error: e.message }; } }
  if (token !== state.routeToken) return;
  setTopGpu();

  const solved = state.puzzles.filter(p => p.progress && p.progress.solved).length;
  const total = state.puzzles.length;
  const wrap = h('div', { class: 'home-inner' });
  wrap.append(
    h('h1', { text: 'Learn GPU programming by solving puzzles' }),
    h('p', { class: 'lead' }, 'Each puzzle teaches one idea with a short lesson, then asks you to write a real CUDA C++ kernel. Your code is compiled with ',
      h('code', { text: 'nvcc' }), ' and run on this machine’s GPU against a set of tests, so a green result means it genuinely works.'),
    trackStatusEl('cuda'),
    h('div', { class: 'home-grid' },
      h('div', { class: 'panel' },
        h('h2', { text: 'How scoring works' }),
        h('ul', { class: 'plain' },
          h('li', {}, h('strong', { text: 'Tests' }), ' (usually 70 points): your kernel is run on several sizes, including awkward edge cases.'),
          h('li', {}, h('strong', { text: 'Sanitizer' }), ' (30 points): ', h('code', { text: 'compute-sanitizer' }), ' hunts for out-of-bounds accesses and, in later chapters, race conditions. All or nothing, and only awarded once every test passes.'),
          h('li', {}, h('strong', { text: 'Performance' }), ' (some later puzzles): your time is compared with a reference solution on the same GPU: gold, silver, bronze or slow.')),
        h('p', { class: 'muted' }, 'A puzzle is ', h('strong', { text: 'solved' }), ' when all tests pass and the sanitizers are clean.')),
      h('div', { class: 'panel' },
        h('h2', { text: 'Prefer the terminal?' }),
        h('p', {}, 'The editor autosaves to ', h('code', { text: 'workspace/<puzzle>.cu' }), '. You can edit that file in any editor and check it from the command line:'),
        h('pre', { class: 'code' }, h('code', { text: 'python3 pz.py list\npython3 pz.py check 3' })),
        h('p', { class: 'muted' }, 'Both routes share the same files and progress.')),
      gpuCard(),
      h('div', { class: 'panel progress-panel' },
        h('h2', { text: 'Your progress' }),
        h('div', { class: 'big-progress' }, h('span', { class: 'num', text: String(solved) }), h('span', { class: 'of', text: ' / ' + total + ' solved' })),
        h('div', { class: 'progress-bar' }, h('div', { style: 'width:' + (total ? 100 * solved / total : 0) + '%' })),
        state.puzzles.length ? h('a', { class: 'btn primary', href: '#/puzzles/' + nextUnsolved().id }, solved ? 'Continue' : 'Start with puzzle 1') : null)));

  wrap.append(...chapterSections(state.puzzles, 'cuda'));
  view.replaceChildren(wrap);
  window.scrollTo(0, 0);
}

/** The chapter blocks with one card per puzzle (CUDA home and the other tracks' homes). */
function chapterSections(list, track) {
  return chapters(list).map(ch => h('section', { class: 'chapter' },
    h('h2', {}, h('span', { class: 'chap-name', text: ch.name }), h('span', { class: 'muted', text: '  ' + ch.puzzles.filter(p => p.progress && p.progress.solved).length + '/' + ch.puzzles.length })),
    h('div', { class: 'cards' }, ch.puzzles.map(p => h('a', { class: 'card' + (p.progress && p.progress.solved ? ' is-solved' : ''), href: puzzleHref(track, p.id) },
      h('div', { class: 'card-top' }, h('span', { class: 'card-num', text: pad2(p.number) }), badge(p)),
      h('div', { class: 'card-title', text: p.title }),
      h('div', { class: 'card-sum', text: p.summary || '' }),
      h('div', { class: 'tags' }, (p.concepts || []).map(c => h('span', { class: 'tag', text: c }))))))));
}

/** Home of a track other than CUDA (#/learn/triton, #/learn/metal). An empty track says "coming soon"; it never errors. */
async function showTrackHome(track) {
  await leave();
  setNav(track);
  const token = state.routeToken;
  const T = APP.tracks[track];
  document.title = pageTitle(T.name, APP.platform);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  try { await Promise.all([loadTrack(track), loadSystem()]); } catch (e) { view.replaceChildren(h('div', { class: 'banner banner-err pad' }, 'Could not load ' + T.name + ': ' + e.message)); return; }
  if (token !== state.routeToken) return;
  const list = trackList(track);
  const wrap = h('div', { class: 'home-inner' });
  const status = trackStatusEl(track);
  wrap.append(h('h1', { text: T.name }), h('p', { class: 'lead', text: T.blurb }), status);
  if (!list.length) {
    wrap.append(h('section', { class: 'panel coming-soon' }, h('h2', { text: APP.comingSoon }), h('p', { class: 'muted', text: APP.comingSoonText }),
      h('a', { class: 'btn', href: '#/puzzles' }, 'Go to ' + APP.tracks.cuda.name)));
  } else {
    const solved = list.filter(p => p.progress && p.progress.solved).length;
    wrap.append(h('div', { class: 'panel progress-panel' }, h('div', { class: 'big-progress' }, h('span', { class: 'num', text: String(solved) }), h('span', { class: 'of', text: ' / ' + list.length + ' solved' })),
      h('div', { class: 'progress-bar' }, h('div', { style: 'width:' + (100 * solved / list.length) + '%' }))), ...chapterSections(list, track));
  }
  view.replaceChildren(wrap);
  window.scrollTo(0, 0);
}

function nextUnsolved() {
  return state.puzzles.find(p => !(p.progress && p.progress.solved)) || state.puzzles[0];
}

function gpuCard() {
  const g = state.gpu;
  if (!g || g.error || !g.name || g.name === 'unknown') return h('div', { class: 'panel' }, h('h2', { text: 'GPU' }), h('p', { class: 'banner banner-warn' }, 'No GPU information available' + (g && g.error ? ' (' + g.error + ')' : '') + '. Runs will fail without a CUDA device.'));
  return h('div', { class: 'panel gpu' }, h('h2', { text: APP.gpuLabel }),
    h('div', { class: 'gpu-name', text: g.name }),
    h('dl', {}, [['Compute capability', g.cc], ['Memory', g.memory], ['Driver', g.driver]]
      .filter(x => x[1] != null).map(([k, v]) => [h('dt', { text: k }), h('dd', { text: String(v) })])));
}
function setTopGpu() {
  const el = document.getElementById('topbar-gpu');
  el.textContent = state.gpu && state.gpu.name && state.gpu.name !== 'unknown' ? state.gpu.name : '';
}

// ---------------------------------------------------------------- puzzle page
async function showPuzzle(id, track) {
  track = track || 'cuda';
  await leave();
  setNav(track === 'cuda' ? 'puzzles' : track);
  const token = state.routeToken;
  view.className = 'puzzle';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  let data;
  const back = track === 'cuda' ? '#/puzzles' : '#/learn/' + track;
  try {
    if (!trackList(track).length) await loadTrack(track);
    await loadSystem();
    data = await api(puzzleApi(track, id));
  } catch (e) {
    if (token !== state.routeToken) return;
    view.replaceChildren(h('div', { class: 'pad' }, h('div', { class: 'banner banner-err' }, 'Could not load puzzle "' + id + '": ' + e.message), h('p', {}, h('a', { href: back }, '← Back to all puzzles'))));
    return;
  }
  if (token !== state.routeToken) return;
  document.title = pageTitle(pad2(data.number) + ' ' + data.title, trackName(track));
  const P = buildPuzzlePage(data);
  state.current = P;
  view.replaceChildren(P.root);
  // Editor creation needs the element to be in the DOM so CodeMirror can measure it.
  P.mountEditor();
  hydrateExplorers(P.lessonEl);
  hydrateViz(P.lessonEl, { lang: P.track, data: data.lesson_data || {} });
  renderEmptyResults(P.resultsEl);
  setRunUI(P, state.running);
  pollSystem(() => state.current === P, () => setRunUI(P, state.running));
}

function buildPuzzlePage(data) {
  const track = data.track || 'cuda';
  const P = { id: data.id, data, track, lang: data.language || 'cuda', list: trackList(track), dirty: false, loading: true, saveTimer: null, editor: null };
  const idx = P.list.findIndex(p => p.id === data.id);
  const prev = P.list[idx - 1], next = P.list[idx + 1];
  P.next = next ? { href: puzzleHref(track, next.id), title: pad2(next.number) + ' ' + next.title } : null;

  // ---- sidebar
  const sidebar = h('nav', { class: 'sidebar', 'aria-label': 'Puzzles' }, chapters(P.list).map(ch =>
    h('div', { class: 'sb-chapter' }, h('div', { class: 'sb-chname', text: ch.name }),
      ch.puzzles.map(p => h('a', { class: 'sb-item' + (p.id === data.id ? ' current' : ''), href: puzzleHref(track, p.id), 'data-pid': p.id },
        h('span', { class: 'sb-num', text: pad2(p.number) }), h('span', { class: 'sb-title', text: p.title }), h('span', { class: 'sb-mark' }, sbMark(p)))))));

  // ---- lesson column
  setLessonData(data.lesson_data);
  const lessonEl = h('article', { class: 'lesson', html: renderMarkdown(data.lesson || '# (no lesson yet)') });
  setLessonData({});
  bindAnchorScroll(lessonEl);   // in-page heading anchors must not trigger the router
  const navBtns = h('div', { class: 'pz-nav' },
    prev ? h('a', { class: 'btn', href: puzzleHref(track, prev.id) }, '← ' + pad2(prev.number) + ' ' + prev.title) : h('span'),
    next ? h('a', { class: 'btn primary', href: puzzleHref(track, next.id) }, pad2(next.number) + ' ' + next.title + ' →') : h('span'));
  const lessonCol = h('div', { class: 'col-lesson' }, h('div', { class: 'lesson-scroll' }, lessonEl, hintsSection(data), solutionSection(P), track === 'cuda' ? practiceSection(P) : null, navBtns));

  // ---- editor column
  const statusEl = h('span', { class: 'save-status muted', text: 'saved' });
  const runBtn = h('button', { class: 'btn primary run', title: 'Run (Ctrl/Cmd+Enter)', onclick: () => runCode(P) });
  const guardEl = h('div', { class: 'run-guard-host' });
  const resetBtn = inlineConfirm({ label: 'Reset to starter', prompt: 'Discard your code?', yes: 'Yes, reset', onYes: () => resetCode(P) });
  const editorHost = h('div', { class: 'editor-host' });
  const toolbar = h('div', { class: 'toolbar' },
    h('span', { class: 'fname mono', title: 'Your code lives in this file; you can also edit it from the terminal', text: data.workspace_file || (data.id + '.' + (data.ext || 'cu')) }),
    h('span', { class: 'spacer' }), statusEl, resetBtn,
    h('button', { class: 'btn', title: 'Save (Ctrl/Cmd+S)', onclick: () => saveNow(P, true) }, 'Save'),
    runBtn);
  const resultsEl = h('div', { class: 'results' });
  const colEditor = h('div', { class: 'editor-pane' }, toolbar, guardEl, editorHost);
  const colRight = h('div', { class: 'col-right' }, colEditor, h('div', { class: 'divider h', role: 'separator', 'aria-orientation': 'horizontal', title: 'Drag to resize' }), resultsEl);

  const root = h('div', { class: 'pz' + (lsGet('pz.sidebar', '1') === '0' ? ' sb-collapsed' : '') },
    h('button', { class: 'sb-toggle', title: 'Show/hide puzzle list', 'aria-label': 'Toggle puzzle list', onclick: () => { root.classList.toggle('sb-collapsed'); lsSet('pz.sidebar', root.classList.contains('sb-collapsed') ? '0' : '1'); P.editor && P.editor.refresh(); } }, '☰'),
    sidebar,
    h('div', { class: 'pz-main' }, lessonCol, h('div', { class: 'divider v', role: 'separator', 'aria-orientation': 'vertical', title: 'Drag to resize' }), colRight));

  Object.assign(P, { root, lessonEl, resultsEl, runBtn, statusEl, editorHost, colRight, colLesson: lessonCol, guardEl });
  setupDividers(P);

  P.mountEditor = () => {
    P.editor = createEditor(editorHost, data.code, { run: () => runCode(P), save: () => saveNow(P, true) }, data.editor_mode, {
      lang: track,
      lint: { kind: 'puzzle', id: data.id, track },
      names: editorContextNames(track, data.id),
    });
    P.editor.onChange(() => { if (P.loading) return; P.editor.clearMarks(); scheduleSave(P); });
    P.loading = false;
    if (window.ResizeObserver) new ResizeObserver(() => P.editor && P.editor.refresh()).observe(editorHost);
  };
  return P;
}

function sbMark(p) {
  const pr = p.progress;
  if (pr && pr.solved) return h('span', { class: 'ok', title: 'Solved, best ' + pr.best, text: '✔' });
  if (pr && pr.attempts) return h('span', { class: 'part', title: 'Best score ' + pr.best, text: String(pr.best) });
  return '';
}
function refreshSidebarMark(pid) {
  const item = view.querySelector('.sb-item[data-pid="' + pid + '"] .sb-mark');
  const p = ((state.current && state.current.list) || state.puzzles).find(x => x.id === pid);
  if (item && p) item.replaceChildren(sbMark(p));
}

// ---- hints + solution
function hintsSection(data) {
  const hints = data.hints || [];
  if (!hints.length) return h('span');
  const list = h('ol', { class: 'hint-list' });
  const btn = h('button', { class: 'btn' });
  let shown = 0;
  const update = () => {
    btn.textContent = shown >= hints.length ? 'No more hints' : 'Show hint ' + (shown + 1) + ' of ' + hints.length;
    btn.disabled = shown >= hints.length;
  };
  btn.addEventListener('click', () => {
    if (shown >= hints.length) return;
    list.append(h('li', { html: renderInline(hints[shown]) }));
    shown++; update();
  });
  update();
  return h('section', { class: 'extra' }, h('h2', { text: 'Hints' }), h('p', { class: 'muted', text: 'Try on your own first. Each hint is more revealing than the last.' }), list, btn);
}

function solutionSection(P) {
  const holder = h('div');
  const reveal = inlineConfirm({
    label: 'Reveal solution', prompt: 'Have you tried the hints?', yes: 'Reveal anyway',
    onYes: async () => {
      holder.replaceChildren(h('p', { class: 'muted', text: 'Loading…' }));
      try {
        const d = await api(puzzleApi(P.track, P.id) + '/solution');
        const copy = inlineConfirm({ label: 'Copy into editor', prompt: 'This overwrites your code.', yes: 'Yes, overwrite', onYes: () => { P.editor.setValue(d.solution); P.editor.focus(); } });
        holder.replaceChildren(h('pre', { class: 'code solution' }, h('code', { html: highlightCode(d.solution, P.track) })), copy);
      } catch (e) { holder.replaceChildren(h('div', { class: 'banner banner-err', text: 'Could not load the solution: ' + e.message })); }
    },
  });
  return h('section', { class: 'extra' }, h('h2', { text: 'Solution' }), h('p', { class: 'muted', text: 'Stuck? The reference solution is explained in comments. Reading it is fine; typing it out yourself teaches more.' }), reveal, holder);
}

/** "Practice this": problems (from /api/puzzles `practice`) whose prerequisites this puzzle teaches. */
function practiceSection(P) {
  const items = (byId(P.id) || {}).practice || [];
  if (!items.length) return h('span');
  return h('section', { class: 'extra practice-section' }, h('h2', { text: 'Practice this' }),
    h('p', { class: 'muted', text: 'Ready to use it on your own? These ' + APP.practiceTrack + ' problems build directly on this puzzle.' }),
    h('ul', { class: 'practice-list' }, items.map(it => h('li', {}, h('a', { href: '#/arena/' + it.slug }, (it.id != null ? it.id + '. ' : '') + it.title), ' ', diffPill(it.difficulty)))));
}

/** Button that turns into "prompt [yes] [cancel]" in place. No alert/confirm dialogs. */
function inlineConfirm({ label, prompt, yes, onYes }) {
  const wrap = h('span', { class: 'inline-confirm' });
  let timer = null;
  const idle = () => { clearTimeout(timer); wrap.replaceChildren(h('button', { class: 'btn', onclick: ask }, label)); };
  const ask = () => {
    wrap.replaceChildren(h('span', { class: 'ic-prompt', text: prompt + ' ' }),
      h('button', { class: 'btn danger', onclick: () => { idle(); onYes(); } }, yes),
      h('button', { class: 'btn', onclick: idle }, 'Cancel'));
    timer = setTimeout(idle, 8000);
  };
  idle();
  return wrap;
}

// ---- saving
function setStatus(P, text, bad) {
  P.statusEl.textContent = text;
  P.statusEl.classList.toggle('bad', !!bad);
}
function scheduleSave(P) {
  P.dirty = true;
  setStatus(P, 'saving…');
  clearTimeout(P.saveTimer);
  P.saveTimer = setTimeout(() => saveNow(P), 800);
}
async function saveNow(P, force) {
  clearTimeout(P.saveTimer);
  if (!P.dirty && !force) return;
  const code = P.editor.getValue();
  P.dirty = false;
  setStatus(P, 'saving…');
  try {
    await post(puzzleApi(P.track, P.id) + '/save', { code });
    if (!P.dirty) setStatus(P, 'saved');
  } catch (e) {
    P.dirty = true;
    setStatus(P, 'save failed: ' + e.message, true);
  }
}
async function resetCode(P) {
  try {
    const d = await post(puzzleApi(P.track, P.id) + '/reset');
    P.loading = true; P.editor.setValue(d.code); P.loading = false;
    P.editor.clearMarks(); P.dirty = false; setStatus(P, 'saved');
    renderEmptyResults(P.resultsEl);
  } catch (e) { setStatus(P, 'reset failed: ' + e.message, true); }
}

// ---- running
function setRunUI(P, running) {
  P.runBtn.disabled = running || !!runBlock(P.lang);
  P.runBtn.title = runTitle(P.lang, 'Run (Ctrl/Cmd+Enter)');
  P.runBtn.replaceChildren(running ? h('span', { class: 'spinner small' }) : '▶ ', running ? ' Running…' : 'Run');
  refreshGuard(P.guardEl, P.lang);
}
async function runCode(P) {
  if (state.running || runBlock(P.lang)) return;
  state.running = true;
  P.editor.clearMarks();
  clearTimeout(P.saveTimer);
  setRunUI(P, true);
  renderRunning(P.resultsEl, P.lang);
  const code = P.editor.getValue();
  try {
    const res = await post(puzzleApi(P.track, P.id) + '/run', { code });   // the server saves the code too
    if (P.editor.getValue() === code) { P.dirty = false; setStatus(P, 'saved'); }
    const p = P.list.find(x => x.id === P.id);
    if (p && res.progress) { p.progress = res.progress; refreshSidebarMark(P.id); }
    if (state.current === P) {
      renderResults(P.resultsEl, res, { jump: line => P.editor.jumpTo(line), next: P.next });
      for (const d of ((res.compile && res.compile.diagnostics) || [])) P.editor.markLine(d.line, d.severity, d.message);
    }
  } catch (e) {
    if (state.current === P) renderRunError(P.resultsEl, e.message);
  } finally {
    state.running = false;
    if (state.current) setRunUI(state.current, false);
  }
}

// ---- resizable panes (fractions are remembered in localStorage)
function setupDividers(P) {
  const main = P.root.querySelector('.pz-main');
  const dv = P.root.querySelector('.divider.v');
  const dh = P.root.querySelector('.divider.h');
  const pre = P.lsPrefix || 'pz';
  const apply = () => {
    main.style.setProperty('--split', clamp(parseFloat(lsGet(pre + '.split', '0.46')) || 0.46, 0.2, 0.8) * 100 + '%');
    P.colRight.style.setProperty('--rsplit', clamp(parseFloat(lsGet(pre + '.rsplit', '0.45')) || 0.45, 0.15, 0.8) * 100 + '%');
  };
  apply();
  const drag = (el, move) => {
    el.addEventListener('pointerdown', e => {
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      el.classList.add('dragging');
      const onMove = ev => { move(ev); };
      const onUp = () => { el.classList.remove('dragging'); el.removeEventListener('pointermove', onMove); el.removeEventListener('pointerup', onUp); el.removeEventListener('pointercancel', onUp); P.editor && P.editor.refresh(); };
      el.addEventListener('pointermove', onMove); el.addEventListener('pointerup', onUp); el.addEventListener('pointercancel', onUp);
    });
  };
  drag(dv, ev => {
    const r = main.getBoundingClientRect();
    lsSet(pre + '.split', String(clamp((ev.clientX - r.left) / r.width, 0.2, 0.8)));
    apply();
  });
  drag(dh, ev => {
    const r = P.colRight.getBoundingClientRect();
    lsSet(pre + '.rsplit', String(clamp(1 - (ev.clientY - r.top) / r.height, 0.15, 0.8)));
    apply();
  });
}

// ---- global keys: Ctrl/Cmd+Enter runs from anywhere on the puzzle page; Ctrl/Cmd+S saves instead of the browser dialog
document.addEventListener('keydown', e => {
  const P = state.current;
  if (!P || e.defaultPrevented || !(e.ctrlKey || e.metaKey)) return;
  if (P.onKey) { P.onKey(e); return; }
  if (e.key === 'Enter') { e.preventDefault(); runCode(P); }
  else if (e.key === 's' || e.key === 'S') { e.preventDefault(); saveNow(P, true); }
});
window.addEventListener('beforeunload', () => {
  const P = state.current;
  if (P && P.dirty && P.beacon) P.beacon();
  else if (P && P.dirty) { try { fetch(puzzleApi(P.track, P.id) + '/save', { method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code: P.editor.getValue() }) }); } catch (e) { /* best effort */ } }
});

initChrome();
api('/api/gpu').then(g => { state.gpu = g; setTopGpu(); }).catch(() => {});
route();
