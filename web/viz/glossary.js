'use strict';
// Glossary: terms written [[term]] or [[term|shown text]] in a lesson become buttons that show a one-sentence definition on
// hover, focus or tap. Keyboard: Tab to the term, Enter or Space opens it, Escape closes it. The text comes from learning/glossary.json
// (served at /api/glossary). Unknown terms stay plain words.
const GLOSSARY = { terms: null, aliases: {}, promise: null };
function loadGlossary() {
  if (!GLOSSARY.promise) {
    GLOSSARY.promise = fetch('/api/glossary').then(r => r.json()).then(d => {
      GLOSSARY.terms = d.terms || {};
      for (const [t, v] of Object.entries(GLOSSARY.terms)) { GLOSSARY.aliases[t.toLowerCase()] = t; for (const a of v.aliases || []) GLOSSARY.aliases[a.toLowerCase()] = t; }
    }).catch(() => { GLOSSARY.terms = {}; });
  }
  return GLOSSARY.promise;
}
(function () {
  let pop = null, openFor = null, hideTimer = null;
  function ensurePop() {
    if (pop) return pop;
    pop = h('div', { id: 'gl-pop', class: 'gl-pop', role: 'tooltip', hidden: true });
    document.body.append(pop);
    return pop;
  }
  async function show(el) {
    clearTimeout(hideTimer);
    await loadGlossary();
    const key = GLOSSARY.aliases[el.dataset.term];
    const entry = key && GLOSSARY.terms[key];
    if (!entry) return;
    const p = ensurePop();
    const trk = (/^#\/learn\/(\w+)/.exec(location.hash) || [])[1];      // a term may carry its own wording for a track: "triton": "..."
    p.replaceChildren(h('strong', { text: key }), ' ' + ((trk && typeof entry[trk] === 'string' && entry[trk]) || entry.def));
    p.hidden = false;
    openFor = el;
    el.setAttribute('aria-describedby', 'gl-pop');
    el.classList.add('gl-open');
    const r = el.getBoundingClientRect(), pw = p.offsetWidth, ph = p.offsetHeight;
    let left = clamp(r.left + r.width / 2 - pw / 2, 8, document.documentElement.clientWidth - pw - 8);
    let top = r.bottom + 6;
    if (top + ph > window.innerHeight - 8) top = Math.max(8, r.top - ph - 6);
    p.style.left = left + 'px'; p.style.top = top + 'px';
  }
  function hide() {
    if (pop) pop.hidden = true;
    if (openFor) { openFor.removeAttribute('aria-describedby'); openFor.classList.remove('gl-open'); }
    openFor = null;
  }
  const term = e => (e.target.closest ? e.target.closest('.gl') : null);
  document.addEventListener('mouseover', e => { const t = term(e); if (t && t !== openFor) show(t); });
  document.addEventListener('mouseout', e => { const t = term(e); if (t && !(e.relatedTarget && t.contains(e.relatedTarget))) hideTimer = setTimeout(() => { if (document.activeElement !== t) hide(); }, 120); });
  document.addEventListener('focusin', e => { const t = term(e); if (t) show(t); else if (openFor) hide(); });
  document.addEventListener('focusout', e => { if (term(e)) hide(); });
  document.addEventListener('click', e => {
    const t = term(e);
    if (t) { if (openFor === t && !pop.hidden) hide(); else show(t); } else hide();
  });
  document.addEventListener('keydown', e => {
    const t = term(e);
    if (e.key === 'Escape') hide();
    else if (t && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); if (openFor === t && !pop.hidden) hide(); else show(t); }
  });
  window.addEventListener('scroll', hide, true);
  window.addEventListener('hashchange', hide);
})();
