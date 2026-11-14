'use strict';
// What this machine can run (GET /api/system, checker/system.py): data, the landing panel, and the "Run is disabled" guard.
// Texts come from config.js (APP.system); the reasons and fixes come from the detector, which ran the real tools.

const LANG_ORDER = ['cuda', 'triton', 'metal'];
const langDisplayName = id => (id && APP.tracks && APP.tracks[id] && APP.tracks[id].language) || null;

async function loadSystem(refresh) {
  try { state.system = await api('/api/system' + (refresh ? '?refresh=1' : '')); }
  catch (e) { state.system = { error: e.message, languages: {}, checking: false }; }
  return state.system;
}
const sysLang = id => (state.system && state.system.languages && state.system.languages[id]) || null;

/** {reason, fix} when the detector says this language cannot run here; null when it can, is still being checked, or is unknown. */
function runBlock(lang) {
  const l = sysLang(lang);
  return l && l.state === 'ready' && l.can_run === false ? { reason: l.reason, fix: l.fix } : null;
}
const canRunHere = lang => !runBlock(lang);

/** Banner shown above the editor when Run and Submit are disabled. Returns an element (empty when nothing is blocked). */
function guardBanner(lang) {
  const b = runBlock(lang);
  if (!b) return h('div', { class: 'run-guard', hidden: true });
  return h('div', { class: 'banner banner-warn run-guard', role: 'status' },
    h('strong', { text: APP.system.runDisabled }), b.reason, b.fix ? h('div', { class: 'muted small' }, h('strong', { text: APP.system.fix + ' ' }), b.fix) : null);
}
function refreshGuard(host, lang) {
  const fresh = guardBanner(lang);
  host.replaceChildren(...(fresh.hidden ? [] : [fresh]));
}
const runTitle = (lang, normal) => { const b = runBlock(lang); return b ? APP.system.runDisabled + b.reason : normal; };

/** Re-read /api/system every second while probes are running (a slow `import torch` can take a while), then call onDone. */
function pollSystem(isAlive, onDone) {
  let n = 0;
  const tick = async () => {
    if (!isAlive() || ++n > 120) return;
    await loadSystem();
    if (!isAlive()) return;
    if (state.system.checking) setTimeout(tick, 1000); else onDone();
  };
  if (state.system && state.system.checking) setTimeout(tick, 1000);
}

function systemPanel() {
  const host = h('section', { class: 'panel system-panel' });
  const draw = () => {
    const s = state.system;
    const kids = [h('h2', { text: APP.system.title }), h('p', { class: 'muted small', text: APP.system.intro })];
    if (!s || s.error) {
      kids.push(h('div', { class: 'banner banner-warn', text: APP.system.unavailable + (s && s.error ? ': ' + s.error : '') }));
    } else {
      const langs = LANG_ORDER.map(id => s.languages[id]).filter(Boolean);
      const can = langs.filter(l => l.state === 'ready' && l.can_run);
      const cannot = langs.filter(l => l.state === 'ready' && !l.can_run);
      const checking = langs.filter(l => l.state !== 'ready');
      if (can.length) kids.push(h('div', { class: 'sys-group ok' }, h('h3', { text: APP.system.canRun }),
        h('ul', { class: 'sys-list' }, can.map(l => h('li', { 'data-lang': l.language }, h('span', { class: 'sys-ico ok', text: '✔' }), h('strong', { text: l.name }),
          l.device ? h('span', { class: 'muted', text: ' · ' + l.device }) : null)))));
      if (cannot.length) kids.push(h('div', { class: 'sys-group no' }, h('h3', { text: APP.system.cannotRun }),
        h('ul', { class: 'sys-list' }, cannot.map(l => h('li', { 'data-lang': l.language }, h('span', { class: 'sys-ico no', text: '✕' }), h('strong', { text: l.name }),
          h('div', { class: 'sys-why' }, APP.system.because + ' ' + l.reason),
          l.fix ? h('div', { class: 'sys-fix muted small' }, h('strong', { text: APP.system.fix + ' ' }), l.fix) : null)))));
      if (checking.length) kids.push(h('div', { class: 'sys-group chk' }, h('ul', { class: 'sys-list' }, checking.map(l =>
        h('li', { 'data-lang': l.language }, h('span', { class: 'spinner small' }), ' ', h('strong', { text: l.name }), h('span', { class: 'muted', text: ' · ' + APP.system.checking }))))));
    }
    const busy = !!(state.system && state.system.checking);
    kids.push(h('button', { class: 'btn small sys-refresh', disabled: busy, onclick: async () => {
      await loadSystem(true); draw(); pollSystem(() => host.isConnected, draw);
    } }, busy ? APP.system.refreshing : APP.system.refresh));
    host.replaceChildren(...kids);
  };
  draw();
  pollSystem(() => host.isConnected, draw);
  return host;
}

/** One line for a track page: "<language> runs on this machine (device)" or a warning with the reason and the fix. Updates itself while probes run. */
function trackStatusEl(track) {
  const T = APP.tracks[track];
  const el = h('div', { class: 'track-status' });
  const draw = () => {
    const l = sysLang(track), b = runBlock(track);
    el.replaceChildren(b
      ? h('div', { class: 'banner banner-warn' }, h('strong', { text: APP.system.cannotRun + ' ' }), T.language + ' ' + APP.system.because + ' ' + b.reason,
        b.fix ? h('div', { class: 'muted small' }, h('strong', { text: APP.system.fix + ' ' }), b.fix) : null,
        h('div', { class: 'muted small', text: 'Lessons and editing still work.' }))
      : l && l.state === 'ready' ? h('p', { class: 'muted small' }, h('span', { class: 'sys-ico ok', text: '✔ ' }), T.language + ' runs on this machine' + (l.device ? ' (' + l.device + ')' : '') + '.')
        : h('p', { class: 'muted small', text: APP.system.checking }));
  };
  draw();
  pollSystem(() => el.isConnected, draw);
  return el;
}
