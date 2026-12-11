/* Clipsmith review editor.
   Only loaded when review.html is served by `clipper_cli.py review`; opening review.html
   directly (file://) stays read-only. Every request uses a relative URL under the private
   /<token>/ path the server printed. Vanilla JS, no build step. */
(() => {
  'use strict';
  const h = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const t2 = s => {
    s = Math.max(0, s);
    const hh = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s - hh * 3600 - m * 60;
    return (hh ? hh + ':' + String(m).padStart(2, '0') : m) + ':' + x.toFixed(1).padStart(4, '0');
  };
  const r2 = x => Math.round(x * 100) / 100;
  const MIN_PART = 1.5;

  async function api(path, body) {
    const opt = body === undefined ? {} :
      {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
    const r = await fetch(path, opt);
    let j = {};
    try { j = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }

  let S = null;     // GET api/clips
  const E = [];     // local edit state per clip
  const cards = Array.from(document.querySelectorAll('#list > section.card'));

  const bar = document.createElement('div');
  bar.id = 'ed-bar';
  bar.innerHTML = '<div class="in"><b>Editor</b><span class="msg" id="ed-count"></span>' +
    '<button class="primary" id="ed-render" disabled>Re-render changed clips</button>' +
    '<progress id="ed-prog" max="100" hidden></progress><span class="msg" id="ed-status"></span></div>';
  document.body.insertBefore(bar, document.body.firstChild);
  const $ = id => document.getElementById(id);

  function fromClip(c) {
    return {parts: (c.segments || [[c.start, c.end]]).map(p => [p[0], p[1]]), snap: !!c.snap,
            cold: c.cold_open ? [c.cold_open[0], c.cold_open[1]] : null, loop: !!c.loop,
            title: c.title || '', headline: c.headline || '', captions: (c.captions || []).slice(0, 3),
            approved: c.approved ?? null, reason: c.reject_reason || '', note: c.note || '',
            dirty: false, tdirty: false};
  }

  // ---------------------------------------------------------------- drawing
  function strip(i) {
    const e = E[i], c = S.clips[i];
    if (!e.words) return '<span class="gap">Loading transcript…</span>';
    const wr = c.will_render;
    const spans = e.tdirty || !wr ? e.parts : (wr.segments || [[wr.start, wr.end]]);
    const inSpan = t => spans.some(p => t >= p[0] && t <= p[1]);
    const kept = t => e.tdirty || !c.keeps.length || c.keeps.some(k => t >= k[0] && t <= k[1]);
    const near = w => e.parts.concat(spans).some(p => w.end >= p[0] - 6 && w.start <= p[1] + 6);
    const out = [];
    let prev = null;
    e.words.forEach((w, j) => {
      if (!near(w)) return;
      if (prev && w.start - prev.end > 3) out.push('<span class="gap">…</span>');
      prev = w;
      const mid = (w.start + w.end) / 2;
      const cls = !inSpan(mid) ? 'out' : (kept(mid) ? 'in' : 'cut');
      const co = e.cold && mid >= e.cold[0] && mid <= e.cold[1];
      const tip = t2(w.start) + (cls === 'cut' ? ' · cut by tightening' : '') + (co ? ' · cold open (also plays first)' : '') +
        ' · click to move the nearest start/end here';
      out.push(`<span class="${cls}${co ? ' co' : ''}" data-w="${j}" title="${h(tip)}">${h(w.word)}</span>`);
    });
    return out.join(' ') || '<span class="gap">No words here.</span>';
  }

  function draw(i) {
    const e = E[i], c = S.clips[i];
    const multi = e.parts.length > 1;
    const nud = (p, k) => '<span class="ed-t">' +
      [-2, -0.5].map(d => `<button data-n="${p},${k},${d}" title="${d} s">${d}</button>`).join('') +
      `<b>${t2(e.parts[p][k])}</b>` +
      [0.5, 2].map(d => `<button data-n="${p},${k},${d}" title="+${d} s">+${d}</button>`).join('') + '</span>';
    const parts = e.parts.map((pt, p) => `<div class="ed-part"><span class="lab">${multi ? 'Part ' + (p + 1) : 'Clip'}</span>` +
      `Start ${nud(p, 0)} End ${nud(p, 1)}` +
      (multi ? ` <button data-rm="${p}" title="Remove this part from the clip">Remove part</button>` : '') + '</div>').join('');
    const F = S.features || {};
    const coRow = e.cold ? `<div class="ed-part"><span class="lab">Cold open</span>` +
      `<span class="ed-t"><button data-c="0,-0.5">-0.5</button><b>${t2(e.cold[0])}</b><button data-c="0,0.5">+0.5</button></span>–` +
      `<span class="ed-t"><button data-c="1,-0.5">-0.5</button><b>${t2(e.cold[1])}</b><button data-c="1,0.5">+0.5</button></span>` +
      ` <span class="ed-len">${F.cold_open ? 'plays first, then again in place' : 'cold_open is off in the settings, so a re-render drops it'}</span>` +
      ` <button class="ed-co-rm">Remove cold open</button></div>` : '';
    const loopRow = (F.loop_endings || e.loop) ?
      `<label class="ed-loop"><input type="checkbox" class="ed-loopck" ${e.loop ? 'checked' : ''} ${F.loop_endings ? '' : 'disabled'}> Loop ending` +
      `${F.loop_endings ? '' : ' (loop_endings is off in the settings)'}</label>` : '';
    const total = e.parts.reduce((s, p) => s + p[1] - p[0], 0) + (e.cold ? e.cold[1] - e.cold[0] : 0);
    const wr = c.will_render, r = c.rendered || {};
    let len = `${total.toFixed(1)} s of video`;
    if (e.tdirty) len += ' (not saved yet)';
    else if (wr) {
      const co = wr.cold_open ? wr.cold_open[1] - wr.cold_open[0] : 0;  // the keeps include the cold open
      len = `${((wr.segments || [[wr.start, wr.end]]).reduce((s, p) => s + p[1] - p[0], 0) + co).toFixed(1)} s of video` +
        (co ? ` (incl. ${co.toFixed(1)} s cold open)` : '') + ` → ${wr.seconds.toFixed(1)} s after tightening`;
    }
    if (r.duration) len += ` · now rendered: ${Number(r.duration).toFixed(1)} s` +
      (r.tightened_seconds >= 0.05 ? ` (tightened −${Number(r.tightened_seconds).toFixed(1)} s)` : '') +
      (r.cold_open_seconds ? ` (cold open +${Number(r.cold_open_seconds).toFixed(1)} s)` : '');
    const size = c.width && c.height ? ` · ${c.width}×${c.height}` : '';
    const reasons = Object.entries(S.reasons).map(([k, v]) => `<option value="${k}" ${e.reason === k ? 'selected' : ''}>${h(v)}</option>`).join('');
    const badge = (c.changed || []).length ? '<span class="ed-badge">changed, not rendered yet</span>' : '';
    const msg = e.msg || ((c.warnings || []).join(' '));
    e.el.innerHTML = `
      <div class="ed-h">Edit clip ${i + 1}<span class="ed-len">${h(size)}</span>${badge}</div>
      ${parts}${coRow}
      <div class="ed-foot"><label><input type="checkbox" class="ed-snap" ${e.snap ? 'checked' : ''}> Snap to sentence</label>
        ${loopRow}<span class="ed-len">${h(len)}</span>
        ${S.source_preview ? `<button class="ed-prev">${e.previewing ? '■ Back to rendered clip' : '▶ Preview edit'}</button>` : ''}</div>
      <div class="ed-strip">${strip(i)}</div>
      <label class="blk">Title<input type="text" class="ed-f" data-f="title" maxlength="200" value="${h(e.title)}"></label>
      <label class="blk">Headline (optional${F.headline ? ', shown at the top for the first seconds; empty = the title' : '; the headline overlay is off in the settings'})<input type="text" class="ed-f" data-f="headline" maxlength="200" value="${h(e.headline)}"></label>
      <label class="blk">Post captions${[0, 1, 2].map(k => `<textarea class="ed-cap" data-k="${k}">${h(e.captions[k] || '')}</textarea>`).join('')}</label>
      <div class="ed-dec"><button class="ed-ok ${e.approved === true ? 'on-ok' : ''}">✓ Approve</button>
        <button class="ed-no ${e.approved === false ? 'on-no' : ''}">✗ Reject</button>
        <select class="ed-reason" ${e.approved === false ? '' : 'hidden'}><option value="">Why? (optional)</option>${reasons}</select>
        <input type="text" class="ed-f" data-f="note" maxlength="1000" placeholder="Note (optional)" value="${h(e.note)}"></div>
      <div class="ed-foot"><button class="ed-save primary" ${e.dirty || e.tdirty ? '' : 'disabled'}>Save changes</button>
        <span class="ed-msg ${e.err ? 'err' : ''}">${h(msg)}</span></div>`;
    cards[i].classList.toggle('ed-rejected', e.approved === false);
    cards[i].classList.toggle('ed-approved', e.approved === true);
  }

  function updateCount() {
    const n = S.clips.filter((c, i) => (c.changed || []).length || E[i].dirty || E[i].tdirty).length;
    $('ed-count').textContent = n ? `${n} clip${n > 1 ? 's' : ''} changed` : 'No changes yet';
    if (!S.status.running) $('ed-render').disabled = n === 0;
  }

  // ------------------------------------------------------------- transcript
  async function loadWords(i) {
    const e = E[i], [lo, hi] = S.window;
    const need = e.parts.map(p => [Math.max(lo, p[0] - 8), Math.min(hi, p[1] + 8)]);
    if (e.words && need.every(([a, b]) => e.have.some(([x, y]) => a >= x && b <= y))) return;
    try {
      const got = await Promise.all(need.map(([a, b]) => api(`api/transcript?start=${a.toFixed(2)}&end=${b.toFixed(2)}`)));
      const seen = new Map();
      (e.words || []).concat(...got.map(g => g.words)).forEach(w => seen.set(w.start + '|' + w.word, w));
      e.words = Array.from(seen.values()).sort((a, b) => a.start - b.start);
      e.have = (e.have || []).concat(need);
    } catch (err) {
      e.words = e.words || [];
      e.msg = 'Transcript: ' + err.message;
    }
    const st = e.el.querySelector('.ed-strip');
    if (st) st.innerHTML = strip(i);
  }

  // ----------------------------------------------------------------- editing
  function setTime(i, p, k, v) {
    const e = E[i], [lo, hi] = S.window, pt = e.parts[p];
    v = Math.min(hi, Math.max(lo, v));
    v = k === 0 ? Math.min(v, pt[1] - MIN_PART) : Math.max(v, pt[0] + MIN_PART);
    pt[k] = r2(v);
    e.tdirty = true;
    e.msg = '';
    draw(i);
    updateCount();
    loadWords(i);
  }

  function bodyOf(e) {
    const b = {snap: e.snap, cold_open: e.cold, loop: e.loop, title: e.title, headline: e.headline, captions: e.captions.filter(x => x && x.trim()),
               approved: e.approved, reject_reason: e.approved === false ? (e.reason || null) : null, note: e.note};
    if (e.parts.length > 1) b.segments = e.parts;
    else Object.assign(b, {segments: null, start: e.parts[0][0], end: e.parts[0][1]});
    return b;
  }

  function applyReply(i, r, keepText) {
    const e = E[i], keep = {el: e.el, words: e.words, have: e.have, previewing: e.previewing};
    S.clips[i] = r.clip;
    const fresh = fromClip(r.clip);
    if (keepText) {   // a decision-only save keeps the unsaved edits in the form
      ['parts', 'snap', 'cold', 'loop', 'title', 'headline', 'captions', 'dirty', 'tdirty'].forEach(k => { fresh[k] = e[k]; });
    }
    E[i] = Object.assign(fresh, keep, {msg: (r.warnings || []).join(' ') || (r.changed.length ? 'Saved.' : 'No changes.'), err: false});
    draw(i);
    updateCount();
  }

  async function save(i) {
    const e = E[i];
    try {
      applyReply(i, await api(`api/moment/${i}`, bodyOf(e)), false);
      return true;
    } catch (err) {
      e.msg = err.message;
      e.err = true;
      draw(i);
      return false;
    }
  }

  async function decide(i, approved) {
    const e = E[i];
    e.approved = approved;
    if (approved !== false) e.reason = '';
    try {
      applyReply(i, await api(`api/moment/${i}`, {approved, reject_reason: approved === false ? (e.reason || null) : null,
                                                  note: e.note}), true);
    } catch (err) {
      e.msg = err.message;
      e.err = true;
      draw(i);
    }
  }

  function preview(i) {
    const e = E[i], v = cards[i].querySelector('video');
    if (!v) return;
    if (!v.dataset.clip) v.dataset.clip = v.getAttribute('src');
    if (e.previewing) {
      e.previewing = false;
      v.ontimeupdate = null;
      v.src = v.dataset.clip;
      draw(i);
      return;
    }
    e.previewing = true;
    const parts = (e.cold ? [e.cold.slice()] : []).concat(e.parts.map(p => p.slice()));
    let k = 0;
    const go = () => { v.currentTime = parts[0][0]; v.play().catch(() => {}); };
    v.ontimeupdate = () => {
      if (v.currentTime < parts[k][1]) return;
      k += 1;
      if (k < parts.length) v.currentTime = parts[k][0];
      else { v.pause(); v.ontimeupdate = null; k = 0; }
    };
    if (v.getAttribute('src') !== 'source') {
      v.src = 'source';
      v.addEventListener('loadedmetadata', go, {once: true});
    } else go();
    draw(i);
  }

  // ------------------------------------------------------------------ render
  async function render() {
    const btn = $('ed-render');
    btn.disabled = true;
    for (let i = 0; i < E.length; i++) {
      if ((E[i].dirty || E[i].tdirty) && !(await save(i))) {
        $('ed-status').textContent = `Clip ${i + 1} couldn't be saved; fix it first.`;
        btn.disabled = false;
        return;
      }
    }
    try {
      await api('api/render', {});
      S.status.running = true;
      poll();
    } catch (err) {
      $('ed-status').textContent = err.message;
      btn.disabled = false;
    }
  }

  async function poll() {
    let st;
    try { st = await api('api/status'); } catch (err) { setTimeout(poll, 2000); return; }
    const prog = $('ed-prog'), msg = $('ed-status');
    S.status = st;
    if (st.running) {
      const p = st.progress;
      prog.hidden = false;
      if (p && p.stage === 'render') { prog.value = p.percent; msg.textContent = `Rendering… ${p.note || ''}`; }
      else { prog.removeAttribute('value'); msg.textContent = 'Rendering… (unchanged clips are reused)'; }
      $('ed-render').disabled = true;
      setTimeout(poll, 1000);
      return;
    }
    prog.hidden = true;
    if (st.error) {
      msg.textContent = 'Render failed: ' + st.error;
      msg.classList.add('err');
      updateCount();
      return;
    }
    msg.textContent = 'Done. Reloading…';
    setTimeout(() => location.reload(), 300);
  }

  // ------------------------------------------------------------------ events
  document.addEventListener('click', ev => {
    if (ev.target.id === 'ed-render') { render(); return; }
    const el = ev.target.closest('.ed');
    if (!el) return;
    const i = +el.dataset.i, e = E[i];
    const b = ev.target.closest('button,[data-w]');
    if (!b) return;
    if (b.dataset.n) {
      const [p, k, d] = b.dataset.n.split(',').map(Number);
      setTime(i, p, k, e.parts[p][k] + d);
    } else if (b.dataset.c) {
      const [k, d] = b.dataset.c.split(',').map(Number);
      e.cold[k] = r2(e.cold[k] + d);
      if (e.cold[1] - e.cold[0] < 1) e.cold[k] = r2(e.cold[k] - d);
      e.tdirty = true; draw(i); updateCount();
    } else if (b.classList.contains('ed-co-rm')) {
      e.cold = null; e.tdirty = true; draw(i); updateCount();
    } else if (b.dataset.rm !== undefined) {
      if (e.parts.length > 1) { e.parts.splice(+b.dataset.rm, 1); e.tdirty = true; draw(i); updateCount(); }
    } else if (b.dataset.w !== undefined) {
      const w = e.words[+b.dataset.w], mid = (w.start + w.end) / 2;
      let best = null;
      e.parts.forEach((pt, p) => [0, 1].forEach(k => {
        const d = Math.abs(pt[k] - mid);
        if (!best || d < best.d) best = {p, k, d};
      }));
      setTime(i, best.p, best.k, best.k === 0 ? w.start - 0.2 : w.end + 0.3);
    } else if (b.classList.contains('ed-ok')) decide(i, e.approved === true ? null : true);
    else if (b.classList.contains('ed-no')) decide(i, e.approved === false ? null : false);
    else if (b.classList.contains('ed-save')) save(i);
    else if (b.classList.contains('ed-prev')) preview(i);
  });

  document.addEventListener('input', ev => {
    const el = ev.target.closest('.ed');
    if (!el) return;
    const i = +el.dataset.i, e = E[i], t = ev.target;
    if (t.classList.contains('ed-f')) e[t.dataset.f] = t.value;
    else if (t.classList.contains('ed-cap')) e.captions[+t.dataset.k] = t.value;
    else return;
    e.dirty = true;
    el.querySelector('.ed-save').disabled = false;
    updateCount();
  });

  document.addEventListener('change', ev => {
    const el = ev.target.closest('.ed');
    if (!el) return;
    const i = +el.dataset.i, e = E[i], t = ev.target;
    if (t.classList.contains('ed-snap')) { e.snap = t.checked; e.tdirty = true; draw(i); updateCount(); }
    else if (t.classList.contains('ed-loopck')) { e.loop = t.checked; e.tdirty = true; draw(i); updateCount(); }
    else if (t.classList.contains('ed-reason')) { e.reason = t.value; decide(i, false); }
  });

  // -------------------------------------------------------------------- start
  (async () => {
    try {
      S = await api('api/clips');
    } catch (err) {
      $('ed-status').textContent = 'The editor could not load: ' + err.message;
      return;
    }
    S.clips.forEach((c, i) => {
      if (!cards[i]) return;
      const el = document.createElement('div');
      el.className = 'ed';
      el.dataset.i = i;
      cards[i].lastElementChild.appendChild(el);
      E[i] = Object.assign(fromClip(c), {el});
      draw(i);
      loadWords(i);
    });
    updateCount();
    if (S.status.running) poll();
    else if (S.status.error) $('ed-status').textContent = 'Last render failed: ' + S.status.error;
  })();
})();
