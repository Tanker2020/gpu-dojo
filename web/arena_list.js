'use strict';
// Problem list (#/arena and #/arena/lists/<list>): stats header, study-list chips, filters, sortable table.

const FILTER_DEFAULTS = { q: '', diff: '', kind: '', status: '', lang: '', tags: [], runnable: false, sort: 'id', dir: 1 };
const listFilters = (() => {
  try { return { ...FILTER_DEFAULTS, ...JSON.parse(lsGet('ar.filters', '{}')) }; } catch (e) { return { ...FILTER_DEFAULTS }; }
})();
const saveFilters = () => lsSet('ar.filters', JSON.stringify(listFilters));

async function showArenaList(listId) {
  await leave();
  const token = state.routeToken;
  setNav('arena');
  document.title = pageTitle(APP.practiceTrack, APP.platform);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  try { await Promise.all([loadArenaIndex(true), loadSystem()]); } catch (e) {
    if (token !== state.routeToken) return;
    view.replaceChildren(h('div', { class: 'banner banner-err pad', text: 'Could not load the problem list: ' + e.message }));
    return;
  }
  if (token !== state.routeToken) return;
  if (!state.puzzles.length) await loadPuzzles().catch(() => {});
  if (token !== state.routeToken) return;
  const list = (arena.lists || []).find(l => l.id === listId) || null;

  const wrap = h('div', { class: 'ar-list' });
  wrap.append(h('div', { class: 'ar-list-head' }, h('h1', { text: APP.practiceTrack }), statsHeader()),
    h('p', { class: 'muted', text: APP.practiceBlurb }));

  // study-list chips
  const chips = h('div', { class: 'list-chips', role: 'tablist', 'aria-label': 'Study lists' },
    h('a', { class: 'chip-link' + (!list ? ' active' : ''), href: '#/arena' }, 'All'),
    (arena.lists || []).map(l => h('a', { class: 'chip-link' + (list && list.id === l.id ? ' active' : ''), href: '#/arena/lists/' + l.id, title: l.description || '' },
      l.name, h('span', { class: 'cnt', text: l.solved + '/' + l.total }))));
  wrap.append(chips);
  if (list && list.description) wrap.append(h('p', { class: 'muted small list-desc', text: list.description }));

  const tableHost = h('div', { class: 'ar-table-host' });
  const count = h('span', { class: 'muted small' });
  const pickMsg = h('span', { class: 'muted small' });

  const visible = () => {
    const f = listFilters;
    const inList = list ? new Set(list.problems.map(p => p.slug)) : null;
    const q = f.q.trim().toLowerCase();
    let rows = arena.problems.filter(p => {
      if (inList && !inList.has(p.slug)) return false;
      if (f.diff && p.difficulty !== f.diff) return false;
      if (f.kind && p.kind !== f.kind) return false;
      if (f.status) {
        if (f.lang) {
          let st = (p.language_progress || {})[f.lang];
          if (st == null) st = f.status === 'solved' && solvedIn(p, f.lang) ? 'solved' : 'todo';
          if (st !== f.status) return false;
        } else if (p.status !== f.status) return false;
      }
      if (f.lang && !(p.languages || []).includes(f.lang)) return false;
      if (f.lang && (p.language_status || {})[f.lang] === 'none') return false;
      if (f.runnable && !(p.languages || ['cuda']).some(canRunHere)) return false;
      if (f.tags.length && !f.tags.some(t => p.tags.includes(t))) return false;
      if (q) {
        const hay = [String(p.id), p.slug, p.title, ...p.tags, ...p.tags.map(tagName)].join(' ').toLowerCase();
        if (!q.split(/\s+/).every(w => hay.includes(w))) return false;
      }
      return true;
    });
    const key = { id: p => p.id, difficulty: p => DIFF_RANK[p.difficulty] * 1e6 + p.id, title: p => p.title.toLowerCase() }[f.sort] || (p => p.id);
    rows = rows.slice().sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * f.dir; });
    return rows;
  };

  const draw = () => {
    const rows = visible();
    count.textContent = rows.length + ' of ' + arena.problems.length + ' problems';
    tableHost.replaceChildren(problemTable(rows, draw, () => { Object.assign(listFilters, FILTER_DEFAULTS, { tags: [] }); saveFilters(); showArenaList(list ? list.id : undefined); }));
  };

  // controls
  const search = h('input', { type: 'search', class: 'ar-search', placeholder: 'Search title, number or tag   ( / )', 'aria-label': 'Search problems', value: listFilters.q,
    oninput: e => { listFilters.q = e.target.value; saveFilters(); draw(); } });
  const select = (label, key, opts) => h('select', { class: 'ar-select', 'aria-label': label, onchange: e => { listFilters[key] = e.target.value; saveFilters(); draw(); } },
    h('option', { value: '', text: label }), opts.map(([v, t]) => h('option', { value: v, text: t, selected: listFilters[key] === v })));
  const kindSel = select('Kind', 'kind', Object.entries(APP.kinds).map(([k, v]) => [k, v.name]));
  kindSel.title = Object.values(APP.kinds).map(k => k.name + ': ' + k.short).join('\n');
  const runnableBox = h('label', { class: 'ar-runnable', title: APP.system.runnableFilterTip },
    h('input', { type: 'checkbox', checked: listFilters.runnable, onchange: e => { listFilters.runnable = e.target.checked; saveFilters(); draw(); } }), ' ' + APP.system.runnableFilter);
  const tagBtn = h('button', { class: 'btn ar-tagbtn', 'aria-haspopup': 'true', 'aria-expanded': 'false' });
  const pop = h('div', { class: 'popover', hidden: true, role: 'dialog', 'aria-label': 'Filter by tag' });
  const tagLabel = () => { tagBtn.textContent = listFilters.tags.length ? 'Tags (' + listFilters.tags.length + ')' : 'Tags'; };
  const drawPop = () => {
    const used = new Set(arena.problems.flatMap(p => p.tags));
    pop.replaceChildren(h('div', { class: 'pop-head' }, h('span', { class: 'muted small', text: 'Show problems with any of:' }),
      h('button', { class: 'btn small', onclick: () => { listFilters.tags = []; saveFilters(); tagLabel(); drawPop(); draw(); } }, 'Clear')),
      h('div', { class: 'pop-list' }, Object.keys(arena.tags).filter(t => used.has(t)).map(t => h('label', { class: 'pop-item' },
        h('input', { type: 'checkbox', checked: listFilters.tags.includes(t), onchange: e => {
          listFilters.tags = e.target.checked ? [...listFilters.tags, t] : listFilters.tags.filter(x => x !== t);
          saveFilters(); tagLabel(); draw(); } }), ' ' + tagName(t)))));
  };
  const closePop = () => { pop.hidden = true; tagBtn.setAttribute('aria-expanded', 'false'); };
  tagBtn.addEventListener('click', e => { e.stopPropagation(); pop.hidden = !pop.hidden; tagBtn.setAttribute('aria-expanded', String(!pop.hidden)); if (!pop.hidden) drawPop(); });
  pop.addEventListener('click', e => e.stopPropagation());
  const onDoc = () => closePop();
  document.addEventListener('click', onDoc);
  const onKey = e => {
    if (e.key === 'Escape') closePop();
    else if (e.key === '/' && !/^(INPUT|TEXTAREA|SELECT)$/.test((document.activeElement || {}).tagName)) { e.preventDefault(); search.focus(); }
  };
  document.addEventListener('keydown', onKey);
  const prevLeave = state.cleanup;
  state.cleanup = () => { document.removeEventListener('click', onDoc); document.removeEventListener('keydown', onKey); if (prevLeave) prevLeave(); };
  tagLabel();

  const pick = h('button', { class: 'btn', title: 'Open a random unsolved problem that matches the filters', onclick: () => {
    const c = visible().filter(p => p.status !== 'solved');
    if (!c.length) { pickMsg.textContent = 'Nothing unsolved matches these filters.'; return; }
    location.hash = '#/arena/' + c[Math.floor(Math.random() * c.length)].slug;
  } }, '🎲 Pick random');

  const help = h('details', { class: 'kind-help' }, h('summary', { class: 'muted small', text: 'What are the problem kinds?' }),
    h('ul', { class: 'plain' }, Object.entries(APP.kinds).map(([k, v]) => h('li', {}, kindBadge(k), ' ' + v.short))));

  wrap.append(h('div', { class: 'ar-controls' }, search, select('Difficulty', 'diff', Object.keys(APP.difficulties).map(d => [d, diffName(d)])), kindSel,
    select(APP.languageFilter || 'Language', 'lang', [['cuda', arenaLangShort('cuda')], ['triton', arenaLangShort('triton')]]),
    h('span', { class: 'pop-anchor' }, tagBtn, pop),
    select('Status', 'status', Object.entries(APP.statuses).map(([k, v]) => [k, v])), runnableBox, pick),
    h('div', { class: 'ar-count' }, count, ' ', pickMsg), help, tableHost);
  draw();
  view.replaceChildren(wrap);
  window.scrollTo(0, 0);
}

function statsHeader() {
  const s = arena.stats;
  const ring = (label, solved, total, cls) => {
    const R = 24, C = 2 * Math.PI * R, frac = total ? solved / total : 0;
    const el = svg('svg', { viewBox: '0 0 60 60', width: 60, height: 60, class: 'ring ' + cls, role: 'img', 'aria-label': label + ': ' + solved + ' of ' + total + ' solved' },
      svg('circle', { class: 'ring-track', cx: 30, cy: 30, r: R }),
      frac > 0 ? svg('circle', { class: 'ring-fill', cx: 30, cy: 30, r: R, 'stroke-dasharray': (C * frac) + ' ' + C, transform: 'rotate(-90 30 30)' }) : null,
      svg('text', { x: 30, y: 34, 'text-anchor': 'middle', class: 'ring-num' }, String(solved)));
    return h('div', { class: 'ring-box' }, el, h('div', { class: 'ring-lbl' }, h('div', { text: label }), h('div', { class: 'muted small', text: solved + ' / ' + total })));
  };
  return h('div', { class: 'ar-stats' },
    Object.keys(APP.difficulties).map(d => { const b = s.by_difficulty[d] || { solved: 0, total: 0 }; return ring(diffName(d), b.solved, b.total, d.toLowerCase()); }),
    ring('Total', s.solved, s.total, 'total'));
}

function problemTable(rows, redraw, onClear) {
  const f = listFilters;
  const langsCell = p => {
    const out = [langBadge('cuda', solvedIn(p, 'cuda') ? 'solved' : 'todo')];
    if ((p.languages || []).includes('triton')) out.push(langBadge('triton', solvedIn(p, 'triton') ? 'solved' : 'todo'));
    else if (p.kind === 'kernel' && ['full', 'adapted'].includes((p.language_status || {}).triton)) out.push(langBadge('triton', 'soon'));
    return out;
  };
  const bestCell = p => {
    const by = p.best_by_language || {};
    const entries = Object.entries(by).filter(([, v]) => v && v.ms != null);
    if (entries.length) {
      entries.sort((a, b) => a[1].ms - b[1].ms);
      const [lang, v] = entries[0];
      return h('span', {}, h('span', { class: 'mono', text: fmtMs(v.ms) }), ' ',
        h('span', { class: 'lang-best muted small', text: arenaLangShort(lang) }), ' ', tierBadge(v.tier));
    }
    if (p.best_ms != null) {
      return h('span', { title: 'Best time is CUDA-only for this legacy row' }, h('span', { class: 'mono', text: fmtMs(p.best_ms) }),
        ' ', h('span', { class: 'lang-best muted small', text: 'CUDA' }), ' ', tierBadge(p.best_tier));
    }
    return h('span', { class: 'muted', text: '–' });
  };
  const sortBtn = (key, label) => h('button', { class: 'th-sort', 'aria-label': 'Sort by ' + label, onclick: () => { if (f.sort === key) f.dir = -f.dir; else { f.sort = key; f.dir = 1; } saveFilters(); redraw(); } },
    label, f.sort === key ? (f.dir > 0 ? ' ▲' : ' ▼') : '');
  const aria = key => ({ 'aria-sort': f.sort === key ? (f.dir > 0 ? 'ascending' : 'descending') : null });
  if (!rows.length) return h('div', { class: 'ar-empty muted' }, 'No problems match. ', h('button', { class: 'btn small', onclick: onClear }, 'Clear filters'));
  const body = h('tbody', {}, rows.map(p => {
    const go = () => { location.hash = '#/arena/' + p.slug; };
    const extra = p.tags.length - 2;
    const tr = h('tr', { class: 'prow', tabindex: '0', 'data-slug': p.slug },
      h('td', { class: 'c-status' }, statusIcon(p.status)),
      h('td', { class: 'c-title' }, h('a', { href: '#/arena/' + p.slug, onclick: e => e.stopPropagation() }, problemLabel(p)), ' ', kindBadge(p.kind)),
      h('td', { class: 'c-tags' }, p.tags.slice(0, 2).map(t => h('span', { class: 'tag', text: tagName(t) })),
        extra > 0 ? h('span', { class: 'tag more', title: p.tags.slice(2).map(tagName).join(', '), text: '+' + extra }) : null),
      h('td', { class: 'c-diff' }, diffPill(p.difficulty)),
      h('td', { class: 'c-langs' }, langsCell(p)),
      h('td', { class: 'c-best' }, bestCell(p)));
    tr.addEventListener('click', go);
    tr.addEventListener('keydown', e => {
      if (e.key === 'Enter') go();
      else if (e.key === 'ArrowDown' && tr.nextElementSibling) { e.preventDefault(); tr.nextElementSibling.focus(); }
      else if (e.key === 'ArrowUp' && tr.previousElementSibling) { e.preventDefault(); tr.previousElementSibling.focus(); }
    });
    return tr;
  }));
  return h('div', { class: 'table-wrap' }, h('table', { class: 'ar-table' },
    h('thead', {}, h('tr', {}, h('th', { class: 'c-status', text: 'Status' }), h('th', { class: 'c-title', ...aria(f.sort === 'title' ? 'title' : 'id') }, sortBtn('id', '#'), ' ', sortBtn('title', 'Title')), h('th', { class: 'c-tags', text: 'Tags' }), h('th', { class: 'c-diff', ...aria('difficulty') }, sortBtn('difficulty', 'Difficulty')), h('th', { class: 'c-langs', text: 'Languages' }), h('th', { class: 'c-best', text: 'Best' }))),
    body));
}
