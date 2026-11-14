'use strict';
// Landing page (#/): hero, the three learning tracks + the practice bank, what this machine can run, "Recommended next", recent activity.

const isSolved = p => !!(p && p.progress && p.progress.solved);

function recommendNext() {
  const chs = chapters();
  const early = chs.slice(0, 2).flatMap(c => c.puzzles);
  const nextEarly = early.find(p => !isSolved(p));
  if (nextEarly) {
    return { href: '#/puzzles/' + nextEarly.id, title: pad2(nextEarly.number) + '. ' + nextEarly.title, kind: 'puzzle',
      why: 'Chapters 1 and 2 of ' + APP.learnTrack + ' come first: they cover the ideas the practice problems build on.' };
  }
  const ready = (arena.problems || []).filter(p => p.status !== 'solved' && p.learn.every(id => isSolved(byId(id))))
    .sort((a, b) => DIFF_RANK[a.difficulty] - DIFF_RANK[b.difficulty] || a.id - b.id);
  if (ready.length) {
    const p = ready[0];
    const last = p.learn.length ? byId(p.learn[p.learn.length - 1]) : null;
    return { href: '#/arena/' + p.slug, title: problemLabel(p), kind: 'problem', diff: p.difficulty, problem: p,
      why: last ? 'You finished ' + last.title + ', so try ' + problemLabel(p) + '.' : 'The easiest problem you have not solved yet.' };
  }
  const nextPz = state.puzzles.find(p => !isSolved(p));
  if (nextPz) return { href: '#/puzzles/' + nextPz.id, title: pad2(nextPz.number) + '. ' + nextPz.title, kind: 'puzzle',
    why: 'Every problem that is ready for you is solved. Finish more of ' + APP.learnTrack + ' to unlock more.' };
  return null;
}

function meter(label, solved, total, cls) {
  return h('div', { class: 'meter-row' },
    h('span', { class: 'meter-lbl', text: label }),
    h('div', { class: 'progress-bar thin ' + (cls || '') }, h('div', { style: 'width:' + (total ? 100 * solved / total : 0) + '%' })),
    h('span', { class: 'meter-val mono muted', text: solved + '/' + total }));
}

function recentActivity() {
  const items = [];
  for (const s of (arena.stats.recent || []).slice(0, 5)) {
    items.push({ time: s.time, href: '#/arena/' + s.slug, kind: 'problem',
      title: s.problem_id + '. ' + s.title,
      what: [verdictName(s.verdict), s.runtime_ms != null ? fmtMs(s.runtime_ms) : null].filter(Boolean).join(' · '),
      cls: verdictClass(s.verdict), tier: s.tier });
  }
  for (const p of state.puzzles) {
    const pr = p.progress;
    if (pr && pr.last_time) items.push({ time: pr.last_time, href: '#/puzzles/' + p.id, kind: 'puzzle', title: pad2(p.number) + '. ' + p.title,
      what: (pr.solved ? 'Solved' : 'Attempted') + ' · score ' + pr.last + '/100', cls: pr.solved ? 'good' : 'bad' });
  }
  items.sort((a, b) => b.time - a.time);
  return items.slice(0, 5);
}

async function showLanding() {
  await leave();
  const token = state.routeToken;
  setNav(null);
  document.title = pageTitle(APP.platform);
  view.className = 'home';
  view.replaceChildren(h('div', { class: 'muted pad', text: 'Loading…' }));
  let tracks = [];
  try { [, , tracks] = await Promise.all([loadPuzzles(), loadArenaIndex(true), api('/api/tracks').then(d => d.tracks), loadSystem()]); } catch (e) {
    if (token !== state.routeToken) return;
    view.replaceChildren(h('div', { class: 'banner banner-err pad', text: 'Could not load data: ' + e.message })); return;
  }
  if (token !== state.routeToken) return;
  if (!state.gpu || state.gpu.error) { try { state.gpu = await api('/api/gpu'); } catch (e) { state.gpu = { error: e.message }; } }
  if (token !== state.routeToken) return;
  setTopGpu();

  const solved = state.puzzles.filter(isSolved).length, total = state.puzzles.length;
  const nextPz = state.puzzles.find(p => !isSolved(p)) || state.puzzles[0];
  const s = arena.stats;
  const rec = recommendNext();
  const anyActivity = s.solved > 0 || s.attempted > 0;

  const learnCard = h('section', { class: 'track-card learn start-here' },
    h('div', { class: 'tc-kicker' }, 'Learn ', h('span', { class: 'start-badge', text: APP.startHere })),
    h('h2', { text: APP.learnTrack }),
    h('p', { class: 'muted', text: APP.learnBlurb }),
    meter('Solved', solved, total, 'green'),
    h('div', { class: 'tc-actions' },
      nextPz ? h('a', { class: 'btn primary', href: '#/puzzles/' + nextPz.id }, solved ? 'Continue: ' + pad2(nextPz.number) + ' ' + nextPz.title : 'Start with puzzle 1') : null,
      h('a', { class: 'btn', href: '#/puzzles' }, 'All puzzles')));

  // Triton and Metal: same kind of card, with what this machine can do and how many puzzles exist (none yet means "coming soon").
  const otherCard = id => {
    const T = APP.tracks[id], info = tracks.find(t => t.id === id) || { count: 0, solved: 0 };
    const b = runBlock(id), l = sysLang(id);
    return h('section', { class: 'track-card learn other', 'data-track': id },
      h('div', { class: 'tc-kicker', text: 'Learn' }),
      h('h2', { text: T.name }),
      h('p', { class: 'muted', text: T.blurb }),
      info.count ? meter('Solved', info.solved, info.count, 'green') : h('p', { class: 'soon', text: APP.comingSoon }),
      h('p', { class: 'muted small tc-sys' }, b ? [h('span', { class: 'sys-ico no', text: '✕ ' }), 'Can’t run here: ' + b.reason]
        : l && l.state === 'ready' ? [h('span', { class: 'sys-ico ok', text: '✔ ' }), 'Runs on this machine.'] : APP.system.checking),
      h('div', { class: 'tc-actions' }, h('a', { class: 'btn', href: T.route }, info.count ? 'All puzzles' : 'Open')));
  };

  const practiceCard = h('section', { class: 'track-card practice' },
    h('div', { class: 'tc-kicker', text: 'Practice' }),
    h('h2', { text: APP.practiceTrack }),
    h('p', { class: 'muted', text: APP.practiceBlurb }),
    Object.keys(APP.difficulties).map(d => { const b = s.by_difficulty[d] || { solved: 0, total: 0 }; return meter(diffName(d), b.solved, b.total, d.toLowerCase()); }),
    h('div', { class: 'tc-actions' },
      h('a', { class: 'btn primary', href: anyActivity && rec && rec.kind === 'problem' ? rec.href : '#/arena' }, anyActivity ? 'Continue' : 'Start practicing'),
      h('a', { class: 'btn', href: '#/arena' }, 'All problems')));

  const recCard = h('section', { class: 'panel rec-card' }, h('h2', { text: 'Recommended next' }),
    rec ? [h('a', { class: 'rec-title', href: rec.href }, rec.title, rec.diff ? ' ' : null, rec.diff ? diffPill(rec.diff) : null),
      h('p', { class: 'muted', text: rec.why }),
      h('a', { class: 'btn primary small', href: rec.href }, rec.kind === 'puzzle' ? 'Open puzzle' : 'Open problem')]
      : h('p', { class: 'muted', text: 'You have solved everything that is available. Nice.' }));

  const recent = recentActivity();
  const recentCard = h('section', { class: 'panel recent-card' }, h('h2', { text: 'Recent activity' }),
    recent.length ? h('ul', { class: 'recent-list' }, recent.map(r => h('li', {},
      h('span', { class: 'ra-kind ' + r.kind, text: r.kind === 'puzzle' ? APP.learnShort : APP.practiceTrack }),
      h('a', { href: r.href, text: r.title }),
      h('span', { class: 'ra-what verdict-text ' + r.cls, text: r.what }), tierBadge(r.tier),
      h('span', { class: 'ra-time muted', text: relTime(r.time) }))))
      : h('p', { class: 'muted', text: 'Nothing yet. Your puzzle runs and submissions will show up here.' }));

  view.replaceChildren(h('div', { class: 'home-inner landing' },
    h('h1', { text: APP.hero }),
    h('p', { class: 'lead', text: APP.subline }),
    h('div', { class: 'track-grid' }, learnCard, otherCard('triton'), otherCard('metal'), practiceCard),
    systemPanel(),
    h('div', { class: 'home-grid landing-grid' }, recCard, recentCard)));
  window.scrollTo(0, 0);
}
