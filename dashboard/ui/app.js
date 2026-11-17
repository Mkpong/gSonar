/* gSonar dashboard — client.
 *
 * Everything is drawn from one /api/snapshot payload, refreshed on a timer.
 * There is no chart library and no CDN: the node this runs on is not assumed
 * to have outbound internet, and a GPU observability page that fails to render
 * because a CDN is unreachable is worse than no page.
 *
 * Colour rules followed here (they are load-bearing, not cosmetic):
 *   - a pod's hue comes from a slot the server assigns on first sight, so a
 *     filter or a sort never repaints the survivors;
 *   - status (unknown / normal / degraded) uses the reserved status tokens and
 *     always ships an icon plus a word, never colour alone;
 *   - the two matrices carry magnitude on one hue, light to dark.
 */
'use strict';

const $ = (s) => document.querySelector(s);
const SLOTS = ['--s1','--s2','--s3','--s4','--s5','--s6','--s7','--s8'];
const SEQ   = ['--seq-100','--seq-250','--seq-400','--seq-550','--seq-700'];
const SEQ_INK_FLIP = 3;

const S = {
  win: 900,
  node: 'all',
  gpu: 'all',
  shareMode: 'share',
  paused: false,
  tab: (() => {
    try {
      const v = localStorage.getItem('gsonar.tab');
      if (['overview', 'signals', 'attrib', 'events'].includes(v)) return v;
    } catch (_) {}
    return 'overview';
  })(),
  snap: null,
  busy: false,
  hidden: new Set(),   // legend series toggled off, by pod key
};

/* Colour follows the entity across the whole cluster. The server assigns a slot
 * per node, so two nodes would both start at slot 0; the display slot is
 * therefore assigned here, once per pod, and released only when the pod leaves
 * the payload — adding or removing a pod never repaints the survivors. */
const SLOT_OF = new Map();   // key -> slot
const SLOT_USED = new Set(); // slots currently taken
function slotFor(key) {
  if (SLOT_OF.has(key)) return SLOT_OF.get(key);
  let i = 0;
  while (i < SLOTS.length && SLOT_USED.has(i)) i++;
  if (i >= SLOTS.length) i = SLOTS.length; // overflow -> "other"
  else SLOT_USED.add(i);
  SLOT_OF.set(key, i);
  return i;
}
function reapSlots(liveKeys) {
  for (const [k, i] of [...SLOT_OF]) {
    if (liveKeys.has(k)) continue;
    SLOT_OF.delete(k);
    if (i < SLOTS.length) SLOT_USED.delete(i);
  }
}

/* ---------------- formatting ---------------- */

const nn = (x) => x !== null && x !== undefined && !Number.isNaN(x);
function fmt(x, d = 2) { return nn(x) ? Number(x).toFixed(d) : '—'; }
function fmtN(x) {
  if (!nn(x)) return '—';
  if (Math.abs(x) >= 1e6) return (x / 1e6).toFixed(1) + 'M';
  if (Math.abs(x) >= 1e3) return (x / 1e3).toFixed(1) + 'k';
  return Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(1);
}
function fmtBytes(b) {
  if (!nn(b) || b <= 0) return '—';
  if (b >= 1e9) return (b / 1e9).toFixed(1) + ' GB';
  if (b >= 1e6) return (b / 1e6).toFixed(0) + ' MB';
  if (b >= 1e3) return (b / 1e3).toFixed(0) + ' kB';
  return b.toFixed(0) + ' B';
}
function clock(ms) {
  const d = new Date(ms);
  const p = (v) => String(v).padStart(2, '0');
  return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
}
function ago(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return t('ago.s', { n: s });
  if (s < 3600) return t('ago.m', { n: Math.round(s / 60) });
  return t('ago.h', { n: Math.round(s / 3600) });
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
const podKey = (p) => p.node + '/' + p.uid;
const podShort = (p) => p.name || ('pod ' + p.uid.slice(0, 8));
/* Prefix the node only when more than one is on screen — otherwise every label
   in a single-node cluster would carry a constant, useless prefix. */
function podLabel(p) {
  return multiNode() ? p.node + ' / ' + podShort(p) : podShort(p);
}
function colorOf(p) {
  const i = slotFor(podKey(p));
  return i < SLOTS.length ? `var(${SLOTS[i]})` : 'var(--other)';
}
function multiNode() { return S.snap ? S.snap.nodes.length > 1 : false; }
const gpuKey = (node, idx) => node + '/' + idx;

/* status glyphs — icon + label, so status never rides on colour alone */
const GLYPH = {
  good: '<svg class="g" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5 8.3l2.1 2.1L11 6.2" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  warning: '<svg class="g" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.9l6.3 11.4H1.7z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M8 6.2v3.4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.6" r=".95" fill="currentColor"/></svg>',
  critical: '<svg class="g" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M8 4.5v4.2" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="8" cy="11.2" r="1" fill="currentColor"/></svg>',
  info: '<svg class="g" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.6" fill="none" stroke="currentColor" stroke-width="1.6"/><circle cx="8" cy="8" r="2.1" fill="currentColor"/></svg>',
};
function chip(kind, text) {
  const g = kind === 'degraded' ? GLYPH.critical : kind === 'normal' ? GLYPH.good
    : kind === 'warning' ? GLYPH.warning : GLYPH.info;
  const cls = kind === 'warning' ? 'degraded' : kind;
  return `<span class="chip ${esc(cls)}">${g}${esc(text)}</span>`;
}
function statusChip(st) { st = st || 'unknown'; return chip(st, t('st.' + st)); }

/* ---------------- data helpers ---------------- */

/* Pods that have at least one row inside the selected window and pass the node
 * and GPU filters. A pod that ended before the window opened is still held by
 * the server (its history is worth keeping) but has nothing to draw, so it
 * stays out of the charts and table. */
function visiblePods() {
  const sn = S.snap;
  if (!sn) return [];
  return sn.pods.filter((p) =>
    (S.node === 'all' || p.node === S.node) &&
    (S.gpu === 'all' || gpuKey(p.node, p.gpu) === S.gpu) &&
    p.last_ms >= sn.t0_ms);
}
function visibleGPUs() {
  const sn = S.snap;
  if (!sn) return [];
  return sn.gpus.filter((g) =>
    (S.node === 'all' || g.node === S.node) &&
    (S.gpu === 'all' || gpuKey(g.node, g.index) === S.gpu));
}
function visibleNodes() {
  const sn = S.snap;
  if (!sn) return [];
  return sn.nodes.filter((n) => S.node === 'all' || n.name === S.node);
}
function presentPods() {
  const sn = S.snap;
  if (!sn) return [];
  /* "present" is relative to the newest row of that pod's own node: one stalled
     node must not make every other node's pods look gone. */
  const newest = {};
  for (const n of sn.nodes) newest[n.name] = n.fresh_ms >= 0 ? sn.now_ms - n.fresh_ms : sn.now_ms;
  return visiblePods().filter((p) => p.last_ms > 0 && (newest[p.node] || sn.now_ms) - p.last_ms <= 15000);
}

function lastOf(arr) {
  if (!arr) return null;
  for (let i = arr.length - 1; i >= 0; i--) if (nn(arr[i])) return arr[i];
  return null;
}
function sumOf(arr) {
  let s = 0;
  for (const v of arr || []) if (nn(v)) s += v;
  return s;
}

/* Series list for a chart. Pods past the eighth colour slot are not given a
 * generated hue — on a stacked chart they are folded into one grey "other"
 * band, and on a line chart they are named in a note instead of drawn. */
function seriesFor(key, { stack = false } = {}) {
  const pods = visiblePods();
  const main = pods.filter((p) => slotFor(podKey(p)) < SLOTS.length);
  const rest = pods.filter((p) => slotFor(podKey(p)) >= SLOTS.length);
  const out = main.map((p) => ({
    id: podKey(p), label: podLabel(p), color: colorOf(p), values: p.series[key] || [],
  }));
  if (stack && rest.length) {
    const n = (pods[0].series[key] || []).length;
    const agg = new Array(n).fill(null);
    for (const p of rest) {
      const v = p.series[key] || [];
      for (let i = 0; i < n; i++) if (nn(v[i])) agg[i] = (agg[i] || 0) + v[i];
    }
    out.push({ id: '__other', label: t('series.other', { n: rest.length }), color: 'var(--other)', values: agg });
  }
  return { series: out.filter((s) => !S.hidden.has(s.id)), all: out, overflow: stack ? [] : rest };
}

/* ---------------- chart engine ---------------- */

function niceTicks(min, max, want) {
  if (!(max > min)) { max = min + 1; }
  const span = max - min;
  const raw = span / want;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const out = [];
  for (let v = lo; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/* A freeze probe (or a pod starting up) produces a two-second spike an order of
 * magnitude above everything else, and a plain min/max axis lets that one
 * artefact flatten the whole chart into a line on the floor. The axis top is
 * therefore the 98th percentile with headroom; anything above it is drawn but
 * clipped to the plot, and the count is stated on the chart so the reader knows
 * the peak is off-scale rather than absent. */
function softMax(values, floor) {
  const v = values.filter(nn).sort((a, b) => a - b);
  if (!v.length) return { hi: floor, over: 0, peak: null };
  const peak = v[v.length - 1];
  const q = v[Math.min(v.length - 1, Math.floor(v.length * 0.98))];
  if (!(peak > q * 1.5) || q <= 0) return { hi: peak, over: 0, peak };
  const hi = q * 1.15;
  return { hi, over: v.filter((x) => x > hi).length, peak };
}

function decimate(series, n, target) {
  if (n <= target) return { k: 1, n };
  const k = Math.ceil(n / target);
  const m = Math.ceil(n / k);
  for (const s of series) {
    const out = new Array(m).fill(null);
    for (let b = 0; b < m; b++) {
      let sum = 0, c = 0;
      for (let j = b * k; j < Math.min((b + 1) * k, n); j++) {
        const v = s.values[j];
        if (nn(v)) { sum += v; c++; }
      }
      out[b] = c ? sum / c : null;
    }
    s.values = out;
  }
  return { k, n: m };
}

/* renderTimeChart draws a line or stacked-area chart with a shared crosshair.
 * cfg: {series, t0, stepMs, mode, yMin, yMax, refs, fmtY, unit, height} */
function renderTimeChart(host, cfg) {
  const W = Math.max(320, host.clientWidth || 640);
  const H = cfg.height || 190;
  const stack = cfg.mode === 'stack';
  const series = cfg.series.map((s) => ({ ...s, values: (s.values || []).slice() }));
  const n0 = series.length ? series[0].values.length : 0;
  if (!series.length || !n0) {
    host.innerHTML = `<div class="empty">${esc(cfg.emptyText || t('chart.empty'))}</div>`;
    return;
  }
  const directLabels = !stack && series.length <= 4;
  const padL = 58, padR = directLabels ? 104 : 14, padT = 10, padB = 26;
  const plotW = Math.max(40, W - padL - padR), plotH = Math.max(40, H - padT - padB);
  const { k, n } = decimate(series, n0, Math.max(120, Math.floor(plotW)));
  const stepMs = cfg.stepMs * k;
  const xAt = (i) => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);

  /* Stacking has to separate two kinds of null. Before a pod's first sample and
     after its last it simply did not exist, and contributing 0 to the total is
     right. A null *between* those, though, means the telemetry was missing —
     and letting that contribute 0 would draw the band collapsing to the floor,
     i.e. exactly the "absent looks idle" confusion the hole is there to prevent.
     Those columns are cut out of the chart instead. */
  let tops = null, gap = null;
  if (stack) {
    gap = new Array(n).fill(false);
    for (const sr of series) {
      let a = -1, b = -1;
      for (let i = 0; i < n; i++) if (nn(sr.values[i])) { if (a < 0) a = i; b = i; }
      if (a < 0) continue;
      for (let i = a; i <= b; i++) if (!nn(sr.values[i])) gap[i] = true;
    }
    tops = series.map(() => new Array(n).fill(0));
    const acc = new Array(n).fill(0);
    for (let si = 0; si < series.length; si++)
      for (let i = 0; i < n; i++) {
        const v = series[si].values[i];
        acc[i] += nn(v) ? v : 0;
        tops[si][i] = acc[i];
      }
  }

  let dmin = Infinity, dmax = -Infinity;
  const scan = stack ? [tops[tops.length - 1]] : series.map((s) => s.values);
  const flat = [];
  for (const arr of scan) for (const v of arr) if (nn(v)) { flat.push(v); if (v < dmin) dmin = v; if (v > dmax) dmax = v; }
  if (!isFinite(dmin)) { dmin = 0; dmax = 1; }
  const soft = cfg.robust ? softMax(flat, dmax) : { hi: dmax, over: 0, peak: dmax };
  dmax = soft.hi;
  for (const r of cfg.refs || []) { if (r.v < dmin) dmin = r.v; if (r.v > dmax) dmax = r.v; }
  let lo = cfg.yMin !== undefined ? cfg.yMin : dmin;
  let hi = cfg.yMax !== undefined ? cfg.yMax : dmax;
  if (hi - lo < 1e-9) hi = lo + (Math.abs(lo) > 1 ? Math.abs(lo) * 0.1 : 1);
  const ticks = niceTicks(lo, hi, 4);
  lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
  const yAt = (v) => padT + plotH - ((v - lo) / (hi - lo)) * plotH;
  const fy = cfg.fmtY || ((v) => fmtN(v));

  const clipId = 'clip' + Math.random().toString(36).slice(2, 8);
  const parts = [];
  parts.push(`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">`);
  parts.push(`<defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT - 2}" width="${plotW}" height="${plotH + 2}"/></clipPath></defs>`);
  for (const t of ticks) {
    const y = yAt(t);
    if (y < padT - 1 || y > padT + plotH + 1) continue;
    parts.push(`<line x1="${padL}" x2="${padL + plotW}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke:var(--grid);stroke-width:1"/>`);
    parts.push(`<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" style="fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums">${esc(fy(t))}</text>`);
  }
  /* Reference lines sit under the marks so the data still reads as the subject,
     but their labels are drawn last with a surface-coloured halo — otherwise a
     stacked band swallows the threshold text completely. */
  const refLabels = [];
  const refYs = [];
  (cfg.refs || []).forEach((r) => {
    const y = yAt(r.v);
    if (y < padT - 1 || y > padT + plotH + 1) return;
    parts.push(`<line x1="${padL}" x2="${padL + plotW}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke:var(--axis);stroke-width:1"/>`);
    /* Anchored just inside the y-axis: the right-hand end of a time series is
       where the marks are densest, and a threshold label sitting on top of five
       overlapping lines is unreadable even with a halo. Nudged apart when two
       thresholds land within a line height of each other. */
    let ly = y - 5;
    while (refYs.some((p) => Math.abs(p - ly) < 12)) ly -= 12;
    refYs.push(ly);
    refLabels.push(`<text x="${padL + 4}" y="${ly.toFixed(1)}" text-anchor="start" style="fill:var(--muted);font-size:10.5px;paint-order:stroke fill;stroke:var(--surface-1);stroke-width:3px;stroke-linejoin:round">${esc(r.label)}</text>`);
  });
  parts.push(`<line x1="${padL}" x2="${padL + plotW}" y1="${padT + plotH}" y2="${padT + plotH}" style="stroke:var(--axis);stroke-width:1"/>`);

  const nx = Math.min(5, Math.max(2, Math.floor(plotW / 130)));
  for (let i = 0; i < nx; i++) {
    const idx = Math.round((i / (nx - 1)) * (n - 1));
    parts.push(`<text x="${xAt(idx).toFixed(1)}" y="${H - 8}" text-anchor="${i === 0 ? 'start' : i === nx - 1 ? 'end' : 'middle'}" style="fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums">${clock(cfg.t0 + idx * stepMs)}</text>`);
  }

  parts.push(`<g clip-path="url(#${clipId})">`);
  if (stack) {
    // contiguous runs of columns that actually carry data
    const runs = [];
    for (let i = 0; i < n; i++) {
      if (gap[i]) continue;
      if (runs.length && runs[runs.length - 1][1] === i - 1) runs[runs.length - 1][1] = i;
      else runs.push([i, i]);
    }
    for (let si = series.length - 1; si >= 0; si--) {
      const top = tops[si], bot = si === 0 ? null : tops[si - 1];
      let d = '', edge = '';
      for (const [a, b] of runs) {
        for (let i = a; i <= b; i++) d += (i === a ? 'M' : 'L') + xAt(i).toFixed(1) + ' ' + yAt(top[i]).toFixed(1) + ' ';
        for (let i = b; i >= a; i--) d += 'L' + xAt(i).toFixed(1) + ' ' + yAt(bot ? bot[i] : 0).toFixed(1) + ' ';
        d += 'Z ';
        for (let i = a; i <= b; i++) edge += (i === a ? 'M' : 'L') + xAt(i).toFixed(1) + ' ' + yAt(top[i]).toFixed(1) + ' ';
      }
      if (d) parts.push(`<path d="${d}" style="fill:${series[si].color};fill-opacity:.85"/>`);
      /* 2px surface gap between adjacent fills, not a border around the mark */
      if (edge) parts.push(`<path d="${edge}" style="fill:none;stroke:var(--surface-1);stroke-width:2"/>`);
    }
    parts.push('</g>');
  } else {
    for (const s of series) {
      let d = '', open = false;
      for (let i = 0; i < n; i++) {
        const v = s.values[i];
        if (!nn(v)) { open = false; continue; }
        d += (open ? 'L' : 'M') + xAt(i).toFixed(1) + ' ' + yAt(v).toFixed(1) + ' ';
        open = true;
      }
      if (d) parts.push(`<path d="${d}" style="fill:none;stroke:${s.color};stroke-width:2;stroke-linejoin:round;stroke-linecap:round"/>`);
    }
    parts.push('</g>');
    if (directLabels) {
      const placed = [];
      for (const s of series) {
        let li = -1;
        for (let i = n - 1; i >= 0; i--) if (nn(s.values[i])) { li = i; break; }
        if (li < 0) continue;
        let y = yAt(s.values[li]);
        while (placed.some((p) => Math.abs(p - y) < 13)) y += 13;
        placed.push(y);
        parts.push(`<rect x="${padL + plotW + 7}" y="${(y - 4).toFixed(1)}" width="8" height="8" rx="2" style="fill:${s.color}"/>`);
        parts.push(`<text x="${padL + plotW + 19}" y="${(y + 3.5).toFixed(1)}" style="fill:var(--text-2);font-size:11px">${esc(trunc(s.label, 12))}</text>`);
      }
    }
  }

  parts.push(refLabels.join(''));
  if (soft.over > 0) {
    parts.push(`<text x="${padL + plotW}" y="${padT + 9}" text-anchor="end" style="fill:var(--muted);font-size:10.5px">${esc(t('chart.above', { n: soft.over, peak: (cfg.fmtY || fmtN)(soft.peak) }))}</text>`);
  }
  parts.push(`<g class="xhair" style="display:none"><line y1="${padT}" y2="${padT + plotH}" style="stroke:var(--axis);stroke-width:1"/><g class="dots"></g></g>`);
  parts.push(`<rect class="hit" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>`);
  parts.push('</svg>');
  host.innerHTML = parts.join('');

  /* hover layer — enhances, never gates: every value is also in the pod table */
  const svg = host.querySelector('svg');
  const hair = svg.querySelector('.xhair');
  const dots = svg.querySelector('.dots');
  let tip = host.querySelector('.tip');
  if (!tip) { tip = document.createElement('div'); tip.className = 'tip'; tip.style.display = 'none'; host.appendChild(tip); }
  const hit = svg.querySelector('.hit');
  const move = (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    let i = Math.round(((px - padL) / plotW) * (n - 1));
    i = Math.max(0, Math.min(n - 1, i));
    const x = xAt(i);
    hair.style.display = '';
    hair.querySelector('line').setAttribute('x1', x); hair.querySelector('line').setAttribute('x2', x);
    let rows = '', dg = '';
    for (let si = 0; si < series.length; si++) {
      const s = series[si];
      const v = s.values[i];
      if (!nn(v) || (stack && gap[i])) continue;
      const y = yAt(stack ? tops[si][i] : v);
      dg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" style="fill:${s.color};stroke:var(--surface-1);stroke-width:2"/>`;
      rows += `<tr><td><span class="sw" style="background:${s.color}"></span>${esc(trunc(s.label, 22))}</td><td class="n">${esc(fy(v))}${cfg.unit ? ' ' + esc(cfg.unit) : ''}</td></tr>`;
    }
    dots.innerHTML = dg;
    if (!rows) { tip.style.display = 'none'; return; }
    tip.innerHTML = `<div class="t">${clock(cfg.t0 + i * stepMs)}</div><table>${rows}</table>`;
    tip.style.display = '';
    const left = (x / W) * host.clientWidth;
    tip.style.left = Math.min(host.clientWidth - tip.offsetWidth - 4, Math.max(0, left + 14)) + 'px';
    tip.style.top = '6px';
  };
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', () => { hair.style.display = 'none'; tip.style.display = 'none'; });
}

function trunc(s, n) { return s.length > n ? s.slice(0, n - 1) + '…' : s; }

function renderLegend(host, entries, { toggles = true } = {}) {
  if (entries.length < 2) { host.innerHTML = ''; return; }
  host.innerHTML = entries.map((e) =>
    `<span class="li${S.hidden.has(e.id) ? ' off' : ''}" data-id="${esc(e.id)}"><span class="sw" style="background:${e.color}"></span>${esc(e.label)}</span>`).join('');
  if (!toggles) return;
  host.querySelectorAll('.li').forEach((li) => {
    li.style.cursor = 'pointer';
    li.title = t('legend.hint');
    li.onclick = () => {
      const id = li.dataset.id;
      S.hidden.has(id) ? S.hidden.delete(id) : S.hidden.add(id);
      render();
    };
  });
}

function sparkline(values, color, w = 108, h = 26) {
  const v = (values || []).filter(nn);
  if (v.length < 2) return `<span class="dim">—</span>`;
  const sorted = v.slice().sort((a, b) => a - b);
  const lo = sorted[0];
  const hi = softMax(v, sorted[sorted.length - 1]).hi;
  const span = hi - lo || 1;
  let d = '', open = false, i = 0;
  const n = values.length;
  for (; i < n; i++) {
    const x = (i / (n - 1)) * (w - 2) + 1;
    const val = values[i];
    if (!nn(val)) { open = false; continue; }
    const y = h - 2 - (Math.min(1, (val - lo) / span)) * (h - 4);
    d += (open ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
    open = true;
  }
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><path d="${d}" style="fill:none;stroke:${color};stroke-width:1.6;stroke-linejoin:round"/></svg>`;
}

/* ---------------- matrices ---------------- */

/* One hue, light to dark, for magnitude. Values at or below zero are not an
 * opposite pole — in the relief matrix they are noise around "no effect" — so
 * they take the neutral wash rather than a second hue. */
function seqCell(v, max) {
  if (!nn(v)) return { bg: 'var(--wash)', ink: 'var(--muted)' };
  if (v <= 0) return { bg: 'var(--wash)', ink: 'var(--text-2)' };
  const f = max > 0 ? Math.min(1, v / max) : 0;
  const i = Math.min(SEQ.length - 1, Math.floor(f * SEQ.length - 1e-9));
  return { bg: `var(${SEQ[i]})`, ink: i >= SEQ_INK_FLIP ? '#fff' : 'var(--text-1)' };
}

function scaleLegend(max, fmtv) {
  return `<div class="scalebar"><span>0</span><span class="steps">${
    SEQ.map((s) => `<i style="background:var(${s})"></i>`).join('')
  }</span><span>${esc(fmtv(max))}</span></div>`;
}

/* renderMatrix: rows × cols grid of cells. get(r,c) -> number | null.
 * The value is printed in every cell, so the encoding is never colour-alone,
 * and a table view sits underneath for anyone who wants the raw numbers. */
function renderMatrix(host, cfg) {
  const { rows, cols, get, rowLabel, colLabel, fmtv, cornerNote } = cfg;
  if (!rows.length || !cols.length) {
    host.innerHTML = `<div class="empty">${esc(cfg.emptyText || t('chart.empty'))}</div>`;
    return;
  }
  let max = 0;
  for (const r of rows) for (const c of cols) { const v = get(r, c); if (nn(v) && v > max) max = v; }
  const grid = [`<div class="mgrid" style="grid-template-columns:minmax(90px,170px) repeat(${cols.length},minmax(74px,116px))">`];
  grid.push(`<div class="h" title="${esc(cornerNote || '')}">${esc(cfg.corner || '')}</div>`);
  for (const c of cols) grid.push(`<div class="h col">${colLabel(c)}</div>`);
  for (const r of rows) {
    grid.push(`<div class="h row" title="${esc(rowLabel(r, true))}">${rowLabel(r)}</div>`);
    for (const c of cols) {
      const v = get(r, c);
      if (!nn(v)) { grid.push('<div class="c na" title="not applicable">—</div>'); continue; }
      const { bg, ink } = seqCell(v, max);
      grid.push(`<div class="c" style="background:${bg};color:${ink}" title="${esc(cfg.cellTitle ? cfg.cellTitle(r, c, v) : fmtv(v))}">${esc(fmtv(v))}</div>`);
    }
  }
  grid.push('</div>');

  const th = ['<th></th>'].concat(cols.map((c) => `<th class="n">${colLabel(c, true)}</th>`)).join('');
  const tb = rows.map((r) => `<tr><td>${rowLabel(r, true)}</td>` +
    cols.map((c) => `<td class="n">${nn(get(r, c)) ? esc(fmtv(get(r, c))) : '—'}</td>`).join('') + '</tr>').join('');
  host.innerHTML = `<div class="matrix">${grid.join('')}</div>${scaleLegend(max, fmtv)}` +
    `<details class="tableview"><summary>${esc(t('mx.tableview'))}</summary><div class="tablewrap"><table class="data" style="min-width:0"><thead><tr>${th}</tr></thead><tbody>${tb}</tbody></table></div></details>`;
}

/* ---------------- panels ---------------- */

function renderKPIs() {
  const sn = S.snap, host = $('#kpis');
  const pods = presentPods();
  const withG = pods.filter((p) => nn(p.ghat) && p.ghat > 0);
  const worst = withG.slice().sort((a, b) => b.ghat - a.ghat)[0];
  const degraded = pods.filter((p) => p.status === 'degraded');
  const noBase = pods.filter((p) => !(p.baseline_ms > 0));
  const nodes = visibleNodes();
  const gpus = visibleGPUs();

  /* Coverage and drops are node-level, so they are summed over the nodes in
     view rather than read off one of them. */
  let cov = null, tot = null, drops = 0;
  for (const n of nodes) {
    const c = lastOf(n.series.coverage_covered), tt = lastOf(n.series.coverage_total);
    if (nn(c)) cov = (cov || 0) + c;
    if (nn(tt)) tot = (tot || 0) + tt;
    drops += sumOf(n.series.evt_drops);
  }
  const covGap = nn(cov) && nn(tot) && tot > cov;
  const residents = gpus.reduce((a, g) => a + (lastOf(g.series.pods) || 0), 0);

  const tiles = [];
  tiles.push(`<div class="tile hero">
    <div class="k">${esc(t('kpi.worst'))}</div>
    <div class="v">${worst ? esc(fmt(worst.ghat, 2)) + '<span class="unit">×</span>' : '—'}</div>
    <div class="m">${worst
      ? esc(t('kpi.worstSub', { pod: trunc(podLabel(worst), 30), pct: Math.round((worst.ghat - 1) * 100) }))
      : esc(pods.length ? t('kpi.worstNone') : t('kpi.worstNoPods'))}</div>
  </div>`);
  tiles.push(`<div class="tile">
    <div class="k">${esc(t('kpi.degraded'))}</div>
    <div class="v">${degraded.length}<span class="unit"> / ${pods.length}</span></div>
    <div class="m">${degraded.length
      ? chip('degraded', degraded.length <= 2
          ? degraded.map((p) => trunc(podShort(p), 20)).join(', ')
          : t('kpi.degradedMore', { list: degraded.slice(0, 2).map((p) => trunc(podShort(p), 14)).join(', '),
                                    n: degraded.length - 2 }))
      : (pods.length ? chip('normal', t('kpi.degradedNone')) : '—')}</div>
  </div>`);
  tiles.push(`<div class="tile">
    <div class="k">${esc(t('kpi.residents'))}</div>
    <div class="v">${residents || pods.length}</div>
    <div class="m">${esc(t('kpi.residentsSub', { gpus: gpus.length, nodes: nodes.length }))}</div>
  </div>`);
  tiles.push(`<div class="tile">
    <div class="k">${esc(t('kpi.coverage'))}</div>
    <div class="v">${nn(cov) ? cov : '—'}<span class="unit"> / ${nn(tot) ? tot : '—'}</span></div>
    <div class="m">${!nn(tot) ? '—' : covGap
      ? chip('degraded', t('kpi.coverageGap', { n: tot - cov }))
      : chip('normal', t('kpi.coverageOK'))}</div>
  </div>`);
  host.innerHTML = tiles.join('');

  /* Baseline maturity and ring-buffer loss are health facts, not headline
     numbers: they belong on one quiet line rather than in tiles that compete
     with the slowdown reading. */
  $('#health').innerHTML = [
    `<span class="h">${esc(t('kpi.baseline'))}
      <b>${pods.length - noBase.length} / ${pods.length}</b>
      ${!pods.length ? '' : noBase.length
        ? chip('unknown', t('kpi.baselineSome', { n: noBase.length }))
        : chip('normal', t('kpi.baselineAll'))}</span>`,
    '<span class="sep"></span>',
    `<span class="h">${esc(t('kpi.drops'))}
      <b>${drops ? fmtN(drops) : 0}</b>
      ${drops ? chip('warning', t('kpi.dropsSome')) : chip('normal', t('kpi.dropsNone'))}</span>`,
  ].join('');
}

function renderRibbon() {
  const host = $('#ribbon');
  const pods = visiblePods().filter((p) => slotFor(podKey(p)) < SLOTS.length);
  if (!pods.length) { host.innerHTML = ''; return; }
  const legend = `<div class="legend" style="margin-bottom:8px">
    <span class="li">${chip('normal', t('ribbon.normal'))}</span>
    <span class="li">${chip('degraded', t('ribbon.degraded'))}</span>
    <span class="li">${chip('unknown', t('ribbon.unknown'))}</span>
  </div>`;
  const col = (v) => (v === 2 ? 'var(--critical)' : v === 1 ? 'var(--good)' : 'var(--wash)');
  const rows = pods.map((p) => {
    const v = p.series.status || [];
    const n = v.length || 1;
    /* merge equal runs so a 3600-point ribbon is a handful of stops */
    const stops = [];
    let start = 0, cur = nn(v[0]) ? v[0] : 0;
    for (let i = 1; i <= n; i++) {
      const x = i < n ? (nn(v[i]) ? v[i] : 0) : null;
      if (x !== cur || i === n) {
        stops.push(`${col(cur)} ${((start / n) * 100).toFixed(3)}% ${((i / n) * 100).toFixed(3)}%`);
        start = i; cur = x;
      }
    }
    return `<div class="rr"><div class="nm" title="${esc(podLabel(p))}"><span class="sw" style="width:10px;height:10px;border-radius:3px;background:${colorOf(p)}"></span>${esc(trunc(podLabel(p), 26))}</div>
      <div class="track" style="background:linear-gradient(to right,${stops.join(',')})"></div></div>`;
  }).join('');
  host.innerHTML = legend + rows;
}

function renderPodTable() {
  const host = $('#podTable');
  const pods = visiblePods();
  if (!pods.length) { host.innerHTML = `<div class="empty">${t('tbl.empty')}</div>`; return; }
  const showNode = multiNode();
  const rows = pods.slice().sort((a, b) => (b.ghat || 0) - (a.ghat || 0)
      || a.node.localeCompare(b.node) || a.slot - b.slot).map((p) => {
    const sr = p.series;
    const g = lastOf(sr.ghat), sig = lastOf(sr.signal_s), aw = lastOf(sr.avg_wait_ms);
    return `<tr${p.live ? '' : ' style="opacity:.55"'}>
      <td class="name"><span class="podname"><span class="sw" style="background:${colorOf(p)}"></span>${esc(trunc(podShort(p), 30))}</span>
        <div class="mono">${esc(p.uid.slice(0, 8))} · id ${esc(p.identity || '—')}</div></td>
      ${showNode ? `<td class="mono">${esc(p.node)}</td>` : ''}
      <td>${p.gpu >= 0 ? p.gpu : '—'}</td>
      <td>${esc(p.mps ? t('mode.mps') : t('mode.ts'))}</td>
      <td>${statusChip(p.status)}</td>
      <td class="n">${nn(g) ? esc(fmt(g, 2)) + '×' : '<span class="dim">—</span>'}</td>
      <td class="n">${nn(sig) ? esc(fmt(sig, 2)) : '<span class="dim">—</span>'}</td>
      <td class="n">${p.baseline_ms > 0 ? esc(fmt(p.baseline_ms, 2)) : `<span class="dim">${esc(t('val.unknown'))}</span>`}</td>
      <td class="n">${nn(aw) ? esc(fmt(aw, 2)) : '<span class="dim">—</span>'}</td>
      <td class="n">${fmtN(lastOf(sr.launch_ps))}</td>
      <td class="n">${fmtN(lastOf(sr.sync_ps))}</td>
      <td class="n">${fmtN(lastOf(sr.wait_ms_ps))}</td>
      <td class="n">${fmtBytes(lastOf(sr.gpu_mem))}</td>
      <td>${sparkline(sr.ghat, colorOf(p))}</td>
    </tr>`;
  }).join('');
  host.innerHTML = `<div class="tablewrap"><table class="data">
    <thead><tr>
      <th>${esc(t('tbl.pod'))}</th>${showNode ? `<th>${esc(t('tbl.node'))}</th>` : ''}
      <th>${esc(t('tbl.gpu'))}</th><th>${esc(t('tbl.mode'))}</th><th>${esc(t('tbl.status'))}</th>
      <th class="n" title="${esc(t('tbl.ghatTip'))}">${esc(t('tbl.ghat'))}</th>
      <th class="n" title="${esc(t('tbl.sTip'))}">${esc(t('tbl.s'))}</th>
      <th class="n" title="${esc(t('tbl.baselineTip'))}">${esc(t('tbl.baseline'))}</th>
      <th class="n" title="${esc(t('tbl.waitsyncTip'))}">${esc(t('tbl.waitsync'))}</th>
      <th class="n">${esc(t('tbl.launch'))}</th><th class="n">${esc(t('tbl.sync'))}</th>
      <th class="n">${esc(t('tbl.waitps'))}</th><th class="n">${esc(t('tbl.mem'))}</th>
      <th>${esc(t('tbl.trend'))}</th>
    </tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* Pod UIDs are unique cluster-wide, but a probe result and a share key only
   carry the first 8 characters, so resolution is scoped to the node the value
   came from to keep it unambiguous. */
function resolvePrefix(pfx, node) {
  const pods = S.snap ? S.snap.pods : [];
  return pods.find((p) => p.uid.startsWith(pfx) && (!node || p.node === node)) || null;
}

function renderShareMatrix() {
  const host = $('#shareMatrix');
  $('#whyShare').innerHTML = t(S.shareMode === 'share' ? 'why.share' : 'why.contrib');
  const field = S.shareMode === 'share' ? 'share' : 'contrib';
  const pods = presentPods().filter((p) => p[field] && Object.keys(p[field]).length);

  /* Small multiples per GPU rather than one big grid: two pods on different
     GPUs are never each other's neighbours, and a single matrix would fill the
     cross terms with "—" while implying they were comparable. */
  const groups = new Map();
  for (const p of pods) {
    const k = gpuKey(p.node, p.gpu);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(p);
  }
  if (!groups.size) {
    host.innerHTML = `<div class="empty">${esc(t(S.shareMode === 'share' ? 'mx.emptyShare' : 'mx.emptyContrib'))}</div>`;
    return;
  }
  const swatch = (q) => `<span class="podname"><span class="sw" style="background:${colorOf(q)}"></span>${esc(trunc(podShort(q), 16))}</span>`;
  const fmtv = (v) => (S.shareMode === 'share' ? v.toFixed(2) : v.toFixed(3));
  const showCaption = groups.size > 1 || multiNode();

  host.innerHTML = '';
  for (const k of [...groups.keys()].sort()) {
    const rows = groups.get(k);
    const [node] = k.split('/');
    const cols = [...new Set(rows.flatMap((r) => Object.keys(r[field])))]
      .map((pfx) => resolvePrefix(pfx, node))
      .filter((q) => q && rows.some((r) => gpuKey(r.node, r.gpu) === k));
    const colPfx = cols.map((q) => q.uid.slice(0, 8));
    const box = document.createElement('div');
    box.style.marginBottom = '14px';
    if (showCaption) {
      const cap = document.createElement('div');
      cap.className = 'mono';
      cap.style.marginBottom = '6px';
      cap.textContent = t('mx.gpuCaption', { node, gpu: k.split('/')[1] });
      box.appendChild(cap);
    }
    const grid = document.createElement('div');
    renderMatrix(grid, {
      rows, cols: colPfx,
      corner: t('mx.cornerShare'),
      cornerNote: t('mx.cornerShareTip'),
      rowLabel: (p, plain) => (plain ? esc(podShort(p)) : swatch(p)),
      colLabel: (pfx, plain) => {
        const q = cols[colPfx.indexOf(pfx)];
        return plain ? esc(podShort(q)) : swatch(q);
      },
      get: (p, pfx) => (p.uid.startsWith(pfx) || !nn(p[field][pfx]) ? null : p[field][pfx]),
      fmtv,
      cellTitle: (p, pfx, v) => (S.shareMode === 'share'
        ? t('mx.shareTip', { pct: Math.round(v * 100), pod: podShort(p) })
        : t('mx.contribTip', { v: v.toFixed(3), pod: podShort(p),
                               other: podShort(cols[colPfx.indexOf(pfx)]) })),
      emptyText: t(S.shareMode === 'share' ? 'mx.emptyShare' : 'mx.emptyContrib'),
    });
    box.appendChild(grid);
    host.appendChild(box);
  }
}

function renderProbe() {
  const host = $('#probeOut');
  const pv = S.snap.probe;
  if (!pv || !pv.result) { host.innerHTML = `<div class="empty">${t('probe.none')}</div>`; return; }
  const r = pv.result;
  const node = pv.node || '';
  const uidName = (u) => {
    const known = resolvePrefix(u.slice(0, 8), node);
    if (known && known.name) return known.name;
    const inRes = (r.pods || r.targets || []).find((x) => x.uid === u);
    if (inRes && inRes.name) return inRes.name;
    return 'pod ' + u.slice(0, 8);
  };
  const swOf = (u) => {
    const known = resolvePrefix(u.slice(0, 8), node);
    return known ? colorOf(known) : 'var(--other)';
  };

  if (pv.kind === 'baseline') {
    const rowsHtml = (r.targets || []).map((x) => `<tr><td>${esc(uidName(x.uid))}</td>
      <td class="n">${x.baseline_before ? fmt(x.baseline_before, 2) : '—'}</td>
      <td class="n">${x.baseline_after ? fmt(x.baseline_after, 2) : '—'}</td>
      <td class="n">${x.rounds}</td>
      <td>${x.achieved ? chip('normal', t('probe.matured')) : chip('unknown', t('probe.notReached'))}</td></tr>`).join('');
    host.innerHTML = `<div class="note">${esc(t('probe.baseMeta', { node, t: clock(pv.ms), gpu: r.gpu }))}</div>
      <div class="tablewrap"><table class="data" style="margin-top:10px;min-width:520px"><thead><tr>
      <th>${esc(t('probe.tTarget'))}</th><th class="n">${esc(t('probe.tBefore'))}</th>
      <th class="n">${esc(t('probe.tAfter'))}</th><th class="n">${esc(t('probe.tRounds'))}</th>
      <th>${esc(t('probe.tResult'))}</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>
      ${(r.warnings || []).length ? `<div class="note warn">${r.warnings.map(esc).join('<br>')}</div>` : ''}`;
    return;
  }

  const harm = Object.entries(r.harm || {}).sort((a, b) => b[1] - a[1]);
  const hmax = harm.length ? Math.max(...harm.map((h) => Math.abs(h[1])), 1e-9) : 1;
  const bars = harm.map(([u, v]) => `<div class="row">
      <div class="lbl"><span class="sw" style="width:10px;height:10px;border-radius:3px;background:${swOf(u)}"></span>${esc(trunc(uidName(u), 20))}</div>
      <div class="track"><i style="width:${Math.max(0, (v / hmax) * 100).toFixed(1)}%"></i></div>
      <div class="val">${fmt(v, 3)}</div></div>`).join('');

  const frozen = Object.keys(r.relief || {});
  const observers = [...new Set(frozen.flatMap((f) => Object.keys(r.relief[f] || {})))];
  const mHost = document.createElement('div');
  const lbl = (u, plain) => (plain ? esc(uidName(u))
    : `<span class="podname"><span class="sw" style="background:${swOf(u)}"></span>${esc(trunc(uidName(u), 16))}</span>`);
  renderMatrix(mHost, {
    rows: frozen, cols: observers,
    corner: t('mx.cornerRelief'),
    rowLabel: lbl, colLabel: lbl,
    get: (f, o) => (r.relief[f] && nn(r.relief[f][o]) ? r.relief[f][o] : null),
    fmtv: (v) => v.toFixed(3),
    cellTitle: (f, o, v) => t(v > 0 ? 'mx.reliefTip' : 'mx.reliefTipNeg',
      { frozen: uidName(f), obs: uidName(o), pct: (v * 100).toFixed(1) }),
  });

  const valid = Object.entries(r.cycles_valid || {})
    .map(([u, c]) => `${esc(trunc(uidName(u), 16))} ${c}`).join(' · ');
  host.innerHTML = `<div class="note">${esc(t('probe.meta', { node, t: clock(pv.ms), gpu: r.gpu,
      cycles: r.cycles, freeze: r.freeze_ms, gap: r.gap_ms }))}<br>
    <span class="dim">${esc(t('probe.valid', { list: valid || '—' }))}</span></div>
    <h3 style="font-size:12.5px;margin:14px 0 8px;color:var(--text-2)">${esc(t('probe.harm'))}</h3>
    <div class="bars">${bars || `<div class="empty">${esc(t('probe.noValid'))}</div>`}</div>
    <h3 style="font-size:12.5px;margin:16px 0 4px;color:var(--text-2)">${esc(t('probe.relief'))}</h3>
    <p class="why" style="margin-bottom:10px">${esc(t('probe.reliefNote'))}</p>
    ${mHost.innerHTML}
    ${(r.warnings || []).length ? `<div class="note warn">${r.warnings.map(esc).join('<br>')}</div>` : ''}`;
}

/* collapseEvents folds a run of same-pod, same-kind events into one row.
 * A pod oscillating across the detection threshold can emit dozens of status
 * transitions a minute; listing each one buries every other kind of event, and
 * dropping them would hide the oscillation itself. Collapsing keeps both: one
 * row that says what happened, how many times, and since when. */
function collapseEvents(evs) {
  const out = [];
  for (const e of evs) {
    const prev = out[out.length - 1];
    const sameSubject = prev && prev.e.kind === e.kind && (prev.e.pod || '') === (e.pod || '')
      && (prev.e.node || '') === (e.node || '') && prev.e.ms - e.ms < 120000;
    if (sameSubject) {
      prev.n++;
      prev.sinceMs = e.ms;
      if (e.code !== prev.e.code) prev.mixed = true;
      if (e.code === 'status_change' && prev.e.code === 'status_change') {
        prev.states.add(e.args ? e.args.from : '');
        prev.states.add(e.args ? e.args.to : '');
      }
      continue;
    }
    out.push({
      e, n: 1, sinceMs: e.ms, mixed: false,
      states: new Set(e.code === 'status_change' && e.args ? [e.args.from, e.args.to] : []),
    });
  }
  return out;
}

function renderEvents() {
  const host = $('#events');
  /* Sorted by their own timestamp, not by arrival: events replayed from the
     CSV backfill carry historical times while liveness events carry wall
     clock, and merged nodes arrive in whatever order they answer. */
  let evs = (S.snap.events || []).slice();
  if (S.node !== 'all') evs = evs.filter((e) => !e.node || e.node === S.node);
  evs.sort((a, b) => b.ms - a.ms);
  $('#evCount').textContent = evs.length > 99 ? '99+' : String(evs.length);
  if (!evs.length) { host.innerHTML = `<div class="empty">${esc(t('ev.none'))}</div>`; return; }
  const showNode = multiNode();
  host.innerHTML = collapseEvents(evs).slice(0, 200).map((grp) => {
    const e = grp.e;
    const g = GLYPH[e.level] || GLYPH.info;
    /* the pod name may only have become known after the event was recorded */
    const known = e.pod ? resolvePrefix(e.pod.slice(0, 8), e.node) : null;
    const who = (known && known.name) || e.name || (e.pod ? e.pod.slice(0, 8) : '');
    const args = Object.assign({}, e.args || {});
    for (const k in args) args[k] = esc(args[k]);
    let body;
    if (grp.n > 1 && grp.states.size >= 2) {
      const st = [...grp.states].filter(Boolean);
      body = esc(t('ev.flap', { a: st[0], b: st[1] }));
    } else {
      body = I18N[LANG]['ev.' + e.code] !== undefined || I18N.en['ev.' + e.code] !== undefined
        ? t('ev.' + e.code, args) : esc(e.text);
    }
    const rep = grp.n > 1
      ? `<span class="dim">${esc(t('ev.repeat', { n: grp.n }))}${esc(t('ev.since', { t: clock(grp.sinceMs) }))}</span>`
      : '';
    return `<div class="ev ${esc(e.level)}"><div class="ts">${clock(e.ms)}</div>
      <div class="kd">${g}${esc(e.kind)}</div>
      <div class="tx">${showNode && e.node ? '<span class="dim">' + esc(e.node) + '</span> · ' : ''}${who ? '<b>' + esc(who) + '</b> — ' : ''}${body}${rep}</div></div>`;
  }).join('');
}

/* ---------------- top-level render ---------------- */

function renderHeader() {
  const sn = S.snap;
  const nodes = visibleNodes();
  const okN = nodes.filter((n) => n.reachable && n.agent_ok).length;

  $('#nodeName').textContent = S.node === 'all'
    ? (sn.nodes.length === 1 ? sn.nodes[0].name : t('hdr.nodes', { n: sn.nodes.length }))
    : S.node;

  const agent = $('#pillAgent');
  agent.className = 'pill ' + (okN === nodes.length && nodes.length ? 'ok' : okN ? 'warn' : 'bad');
  agent.lastElementChild.textContent = !nodes.length ? t('pill.agentDown')
    : okN === nodes.length ? t('pill.agentUp') : t('pill.agentSome', { ok: okN, n: nodes.length });
  agent.title = nodes.filter((n) => n.agent_err || n.err).map((n) => n.name + ': ' + (n.err || n.agent_err)).join('\n');

  /* Freshness is the worst node in view — an aggregate that hides one stalled
     node is exactly the failure this pill exists to catch. */
  let f = -1;
  for (const n of nodes) {
    if (n.fresh_ms < 0) { f = -1; break; }
    f = Math.max(f, n.fresh_ms);
  }
  const fresh = $('#pillFresh');
  const bad = f < 0 || f > 15000, warn = !bad && f > 5000;
  fresh.className = 'pill ' + (bad ? 'bad' : warn ? 'warn' : 'ok');
  fresh.lastElementChild.textContent = f < 0 ? t('pill.freshNone') : t('pill.fresh', { age: ago(f) });

  const anyMPS = nodes.some((n) => n.mps_daemon), allMPS = nodes.length && nodes.every((n) => n.mps_daemon);
  const mode = $('#pillMode');
  mode.className = 'pill ok';
  mode.lastElementChild.textContent = allMPS ? t('pill.sharingMPS')
    : anyMPS ? t('pill.sharingMixed') : t('pill.sharingTS');

  $('#pillUpd').firstElementChild.textContent = t('upd.at', { t: clock(sn.now_ms) });

  // node-level alerts: an unreachable dashboard is a blind node, not a quiet one
  const alerts = [];
  for (const n of sn.nodes) {
    if (!n.reachable) alerts.push(['', n.name + ' — ' + t('node.unreachable', { err: n.err || '' })]);
    else if (!n.agent_ok) alerts.push(['', n.name + ' — ' + t('ev.agent_down', { err: n.agent_err || '' })]);
  }
  if (sn.peer_err) alerts.push(['warn', t('node.peerErr', { err: sn.peer_err })]);
  $('#nodeAlerts').innerHTML = alerts.map(([cls, msg]) =>
    `<div class="alert ${cls}">${cls === 'warn' ? GLYPH.warning : GLYPH.critical}<span>${esc(msg)}</span></div>`).join('');
}

/* The node and GPU pickers are rebuilt only when their option set changes, so
   an open dropdown is not yanked shut on every 2-second refresh. */
function syncSelectors() {
  const sn = S.snap;
  const nodeNames = sn.nodes.map((n) => n.name).sort();
  const nodeKey = nodeNames.join(',');
  const nodeSel = $('#nodeSel');
  if (nodeSel.dataset.k !== nodeKey + '|' + LANG) {
    nodeSel.dataset.k = nodeKey + '|' + LANG;
    nodeSel.innerHTML = `<option value="all">${esc(t('filter.all'))}</option>` +
      nodeNames.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
    if (!nodeNames.includes(S.node) && S.node !== 'all') S.node = 'all';
    nodeSel.value = S.node;
  }

  const gpuOpts = sn.gpus
    .filter((g) => S.node === 'all' || g.node === S.node)
    .map((g) => ({ k: gpuKey(g.node, g.index), label: (sn.nodes.length > 1 ? g.node + ' / ' : '') + 'GPU ' + g.index }))
    .sort((a, b) => a.k.localeCompare(b.k));
  const gpuKeyStr = S.node + '|' + LANG + '|' + gpuOpts.map((o) => o.k).join(',');
  const gpuSel = $('#gpuSel');
  if (gpuSel.dataset.k !== gpuKeyStr) {
    gpuSel.dataset.k = gpuKeyStr;
    gpuSel.innerHTML = `<option value="all">${esc(t('filter.all'))}</option>` +
      gpuOpts.map((o) => `<option value="${esc(o.k)}">${esc(o.label)}</option>`).join('');
    if (!gpuOpts.some((o) => o.k === S.gpu)) S.gpu = 'all';
    gpuSel.value = S.gpu;
  }

  // probe targets: a probe runs on one node, so node and GPU are picked together
  const pn = $('#probeNode');
  if (pn.dataset.k !== nodeKey) {
    pn.dataset.k = nodeKey;
    const prev = pn.value;
    pn.innerHTML = nodeNames.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
    if (nodeNames.includes(prev)) pn.value = prev;
  }
  const pgNode = pn.value || nodeNames[0];
  const pgOpts = sn.gpus.filter((g) => g.node === pgNode).map((g) => g.index).sort((a, b) => a - b);
  const pg = $('#probeGpu');
  const pgKey = pgNode + '|' + pgOpts.join(',');
  if (pg.dataset.k !== pgKey) {
    pg.dataset.k = pgKey;
    const prev = pg.value;
    pg.innerHTML = (pgOpts.length ? pgOpts : [0]).map((i) => `<option value="${i}">GPU ${i}</option>`).join('');
    if (prev && pgOpts.map(String).includes(prev)) pg.value = prev;
  }
}

/* applyStatic fills every element carrying a data-i18n hook. Called on load and
   whenever the language changes; the dynamic panels re-render themselves. */
function applyStatic() {
  document.documentElement.lang = LANG;
  document.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll('[data-i18n-html]').forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
  $('#langBtn').textContent = t('lang.toggle');
  $('#themeBtn').title = t('theme.toggle');
  $('#baselineBtn').title = t('probe.baselineTip');
  document.querySelectorAll('.ibtn[data-info]').forEach((b) => {
    b.title = t('info.toggle');
    b.setAttribute('aria-label', t('info.toggle'));
  });
  $('#pauseBtn').textContent = t(S.paused ? 'btn.resume' : 'btn.pause');
}

function render() {
  if (!S.snap) return;
  const sn = S.snap;
  reapSlots(new Set(sn.pods.map(podKey)));
  renderHeader();
  syncSelectors();
  renderKPIs();

  const t0 = sn.t0_ms, step = sn.step_ms;

  const g = seriesFor('ghat');
  renderLegend($('#legGhat'), g.all.filter((x) => x.values.some(nn)));
  renderTimeChart($('#plotGhat'), {
    series: g.series.filter((x) => x.values.some(nn)), t0, stepMs: step, mode: 'line',
    yMin: 1, robust: true, refs: [{ v: 1, label: t('chart.noSlowdown') }],
    fmtY: (v) => v.toFixed(2), unit: '×', height: 210,
    emptyText: visiblePods().length ? t('chart.emptyGhat') : t('chart.emptyPods'),
  });
  renderRibbon();

  const sg = seriesFor('signal_s');
  renderLegend($('#legS'), sg.all.filter((x) => x.values.some(nn)));
  renderTimeChart($('#plotS'), {
    series: sg.series.filter((x) => x.values.some(nn)), t0, stepMs: step, mode: 'line',
    yMin: 0, robust: true,
    refs: [{ v: 1.5, label: t('chart.tau') }, { v: 1, label: t('chart.baselineRef') }],
    fmtY: (v) => v.toFixed(1), height: 210,
    emptyText: visiblePods().length ? t('chart.emptyS') : t('chart.emptyPods'),
  });

  const L = seriesFor('launch_ps', { stack: true });
  renderLegend($('#legLaunch'), L.all);
  renderTimeChart($('#plotLaunch'), {
    series: L.series, t0, stepMs: step, mode: 'stack', yMin: 0,
    fmtY: (v) => fmtN(v), unit: '/s', height: 190, emptyText: t('chart.emptyPods'),
  });

  const Wt = seriesFor('wait_ms_ps', { stack: true });
  renderLegend($('#legWait'), Wt.all);
  renderTimeChart($('#plotWait'), {
    series: Wt.series, t0, stepMs: step, mode: 'stack', yMin: 0,
    refs: [{ v: 1000, label: t('chart.oneSecWait') }],
    fmtY: (v) => fmtN(v), unit: 'ms/s', height: 190, emptyText: t('chart.emptyPods'),
  });

  renderPodTable();
  renderShareMatrix();
  renderProbe();
  renderEvents();
}

/* ---------------- data loop ---------------- */

async function load() {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await fetch(`/api/snapshot?window=${S.win}&node=${encodeURIComponent(S.node)}`,
      { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const snap = await r.json();
    /* A peer on an older build still sends JSON null for an empty slice, and
       every panel below iterates these unconditionally. Normalise once here. */
    for (const k of ['nodes', 'pods', 'gpus', 'events']) if (!snap[k]) snap[k] = [];
    S.snap = snap;
    document.body.classList.remove('stale');
    render();
  } catch (e) {
    /* hold the previous render rather than flashing a skeleton */
    document.body.classList.add('stale');
    const p = $('#pillUpd');
    if (p) p.firstElementChild.textContent = t('upd.failed', { err: e.message });
  } finally {
    S.busy = false;
  }
}

/* ---------------- controls ---------------- */

/* Tabs. The panels are real DOM that stays mounted, so filters and the poll
   loop keep feeding every panel; only visibility changes. A hidden .plot has
   clientWidth 0, so the charts in the panel being revealed have to be drawn
   again — hence the render() on switch rather than a pure CSS toggle. */
$('#tabs').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-tab]');
  if (!b) return;
  showTab(b.dataset.tab);
});

function showTab(name) {
  S.tab = name;
  try { localStorage.setItem('gsonar.tab', name); } catch (_) {}
  document.querySelectorAll('#tabs button[data-tab]').forEach((b) => {
    b.setAttribute('aria-selected', String(b.dataset.tab === name));
  });
  document.querySelectorAll('.tabpanel').forEach((p) => { p.hidden = p.dataset.panel !== name; });
  if (S.snap) render();
}

/* The long explanation of each panel sits behind its "?" instead of on the
   canvas — the dashboard is read at a glance far more often than it is read
   for the first time. */
document.addEventListener('click', (e) => {
  const b = e.target.closest('.ibtn[data-info]');
  if (!b) return;
  const box = b.closest('header').nextElementSibling;
  if (!box || !box.classList.contains('infobox')) return;
  const open = box.hidden;
  box.hidden = !open;
  b.setAttribute('aria-expanded', String(open));
});

$('#segWindow').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  S.win = Number(b.dataset.w);
  [...e.currentTarget.children].forEach((c) => c.setAttribute('aria-pressed', String(c === b)));
  load();
});
$('#segShare').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  S.shareMode = b.dataset.m;
  [...e.currentTarget.children].forEach((c) => c.setAttribute('aria-pressed', String(c === b)));
  if (S.snap) renderShareMatrix();
});
/* The node filter is also the fan-out scope: asking for one node skips the
   peers entirely rather than fetching them and hiding them client-side. */
$('#nodeSel').addEventListener('change', (e) => { S.node = e.target.value; S.gpu = 'all'; load(); });
$('#gpuSel').addEventListener('change', (e) => { S.gpu = e.target.value; render(); });
$('#probeNode').addEventListener('change', () => { if (S.snap) syncSelectors(); });
$('#pauseBtn').addEventListener('click', (e) => {
  S.paused = !S.paused;
  e.target.setAttribute('aria-pressed', String(S.paused));
  e.target.textContent = t(S.paused ? 'btn.resume' : 'btn.pause');
  if (!S.paused) load();
});
$('#langBtn').addEventListener('click', () => {
  setLang(LANG === 'ko' ? 'en' : 'ko');
  applyStatic();
  if (S.snap) render();
});
$('#themeBtn').addEventListener('click', () => {
  const cur = document.documentElement.dataset.theme;
  const next = cur === 'dark' ? 'light' : cur === 'light' ? '' : 'dark';
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem('gsonar.theme', next); } catch (_) {}
  if (S.snap) render();
});
try {
  const th = localStorage.getItem('gsonar.theme');
  if (th !== null) document.documentElement.dataset.theme = th;
} catch (_) {}

/* Probes are interventions: they freeze a running container. The confirmation
 * spells out what will happen and for how long — an observability page must
 * never perturb the thing it is observing without the operator saying so. */
async function runProbe(path, params, kind, btn, confirmText) {
  if (!window.confirm(confirmText)) return;
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('probe.running');
  try {
    const r = await fetch(path + '?' + new URLSearchParams(params), { method: 'POST' });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) alert(t('probe.failed', { code: r.status, err: body.error || '' }));
  } catch (e) {
    alert(t('probe.reqFailed', { err: e.message }));
  } finally {
    btn.disabled = false;
    btn.textContent = label;
    load();
  }
}

$('#probeBtn').addEventListener('click', (e) => {
  const node = $('#probeNode').value || '';
  const gpu = $('#probeGpu').value || '0';
  const cycles = $('#probeCycles').value || '6';
  runProbe('/api/probe/rotate', { node, gpu, cycles }, 'rotate', e.target,
    t('probe.confirmRotate', { node, gpu, cycles }));
});
$('#baselineBtn').addEventListener('click', (e) => {
  const node = $('#probeNode').value || '';
  const gpu = $('#probeGpu').value || '0';
  runProbe('/api/probe/baseline', { node, gpu }, 'baseline', e.target,
    t('probe.confirmBaseline', { node, gpu }));
});

let resizeT;
window.addEventListener('resize', () => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => { if (S.snap) render(); }, 150);
});
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (S.snap) render(); });

applyStatic();
showTab(S.tab);
load();
setInterval(() => { if (!S.paused && !document.hidden) load(); }, 2000);
