'use strict';
// Shared data loading + small widgets for the practice track (LeetCUDA / "arena").
// API: /api/arena/*  (see arena_api.py). Display names come from config.js (window.APP).

const arena = { problems: null, tags: {}, lists: null, stats: null };

async function loadArenaIndex(force) {
  if (arena.problems && !force) return arena;
  const [p, l, s] = await Promise.all([api('/api/arena/problems'), api('/api/arena/lists'), api('/api/arena/stats')]);
  arena.problems = p.problems; arena.tags = p.tags || {}; arena.lists = l.lists; arena.stats = s;
  return arena;
}
const arenaProblem = slug => (arena.problems || []).find(p => p.slug === slug);
const DIFF_RANK = { Easy: 0, Medium: 1, Hard: 2 };
const diffName = d => (APP.difficulties && APP.difficulties[d]) || d;
const tagName = t => arena.tags[t] || t;

function diffPill(d) { return h('span', { class: 'diff-pill ' + String(d).toLowerCase(), text: diffName(d) }); }
function kindBadge(kind) {
  const k = (APP.kinds && APP.kinds[kind]) || { name: kind, short: '' };
  return h('span', { class: 'kind-badge ' + kind, title: k.short, text: k.name });
}
function tierBadge(tier) {
  if (!tier) return null;
  return h('span', { class: 'tier ' + tier.replace(/\s+/g, '-'), text: (APP.tiers && APP.tiers[tier]) || tier });
}
function statusIcon(status) {
  const label = (APP.statuses && APP.statuses[status || 'todo']) || status;
  const sym = status === 'solved' ? '✔' : status === 'attempted' ? '◐' : '○';
  return h('span', { class: 'st-icon ' + (status || 'todo'), title: label, 'aria-label': label, text: sym });
}
function problemLabel(p) { return p.id + '. ' + p.title; }

/** Language display helpers for the arena (the problem bank). */
const ARENA_LANG_SHORT = { cuda: 'CUDA', triton: 'Triton', metal: 'Metal' };
const arenaLangName = id => (id && APP.tracks && APP.tracks[id] && APP.tracks[id].language) || id || '';
const arenaLangShort = id => ARENA_LANG_SHORT[id] || (id && APP.tracks && APP.tracks[id] && APP.tracks[id].short) || id || '';
const solvedLangs = p => (p && p.solved_languages) || (p && p.status === 'solved' ? ['cuda'] : []);
const solvedIn = (p, lang) => solvedLangs(p).includes(lang);
function langBadge(id, status) {
  const st = status || 'todo';
  const sym = st === 'solved' ? '✔' : st === 'attempted' ? '◐' : '';
  const label = st === 'soon' ? 'coming soon' : ((APP.statuses && APP.statuses[st]) || st);
  const short = arenaLangShort(id);
  return h('span', { class: 'lang-badge ' + st, title: arenaLangName(id) + ' · ' + label },
    st === 'soon' ? short + ' soon' : short + (sym ? ' ' + sym : ''));
}

/** Puzzle display like "Puzzle 10 · Dot Product" (needs state.puzzles; falls back to the id). */
function puzzleLabel(pid, fallbackTitle) {
  const p = typeof byId === 'function' ? byId(pid) : null;
  return p ? 'Puzzle ' + p.number + ' · ' + p.title : (fallbackTitle || pid);
}

/** In-page "#heading" anchors must scroll instead of changing the route. */
function bindAnchorScroll(root) {
  root.addEventListener('click', e => {
    const a = e.target.closest && e.target.closest('a[href^="#"]');
    if (!a || a.getAttribute('href').startsWith('#/')) return;
    e.preventDefault();
    const t = root.querySelector('[id="' + CSS.escape(a.getAttribute('href').slice(1)) + '"]');
    if (t) t.scrollIntoView({ behavior: 'smooth' });
  });
}
