/* Draws the page: data.js holds the numbers, model.js the maths. */
const $ = id => document.getElementById(id);
const fmt = (x, d = 1) => (x < 0 && +x.toFixed(d) !== 0 ? '−' : '') + Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const picked = name => document.querySelector(`input[name=${name}]:checked`).value;
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const dark = matchMedia('(prefers-color-scheme: dark)');
const CONFIG = { displayModeBar: false, responsive: true, scrollZoom: false };
let C;  // colours of the current theme

const readColours = () => {
  const s = getComputedStyle(document.documentElement);
  C = Object.fromEntries(['paper', 'sheet', 'ink', 'muted', 'line', 'quote', 'model', 'low', 'high'].map(n => [n, s.getPropertyValue('--' + n).trim()]));
};
const axis = (title, extra = {}) => ({ title: { text: title, font: { size: 13, color: C.muted }, standoff: 8 }, tickfont: { color: C.muted, size: 12 }, gridcolor: C.line, zeroline: false, linecolor: C.line, fixedrange: true, ...extra });
const layout = extra => ({ paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: 'Archivo, "Segoe UI", system-ui, sans-serif', color: C.ink, size: 13 }, showlegend: false, dragmode: false, hoverlabel: { bgcolor: C.sheet, bordercolor: C.line, font: { color: C.ink } }, ...extra });
const once = f => { let waiting; return () => { if (!waiting) waiting = requestAnimationFrame(() => { waiting = 0; f(); }); }; };
const day = iso => new Date(iso + 'T00:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });

/* ---------------- the surface and one expiry of it ---------------- */
const STRIKES = [50, 150];  // % of the forward price shown in the 3D view
const strike = k => 100 * Math.exp(k);
const range = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
const curve = (s, n, lo = -9, hi = 9) => range(Math.max(s.k[0], lo), Math.min(s.k.at(-1), hi), n).map(k => [strike(k), Model.sviVol(s.svi, s.T, k)]);
let market = 'SPX', chosen = 0;
const slices = () => DATA.surfaces[market];
let limits;  // log-strikes drawn for each expiry: inside its own quotes, and never wider than for a later expiry
function setLimits() {
  const lim = STRIKES.map(x => Math.log(x / 100));
  limits = slices().map(() => 0);
  for (let i = limits.length - 1; i >= 0; i--) {
    lim[0] = Math.max(lim[0], slices()[i].k[0]);
    lim[1] = Math.min(lim[1], slices()[i].k.at(-1));
    limits[i] = [...lim];
  }
}

function drawSurface() {
  // Two contracts can end on the same date, hours apart. Draw the one quoted over more strikes.
  const width = s => s.k.at(-1) - s.k[0];
  const show = slices().map((_, i) => i).filter(i => !slices().some((o, j) => j !== i && o.expiry === slices()[i].expiry && width(o) > width(slices()[i])));
  const rows = show.map(i => curve(slices()[i], 70, ...limits[i])), days = show.map(i => slices()[i].days);
  const y = days.map(Math.log10), ticks = [4, 7, 14, 30, 60, 90, 180, 365, 730].filter(d => Math.log10(d) >= y[0] - .08 && Math.log10(d) <= y.at(-1) + .02);
  const back = Math.max(1, 1.3 * $('surface').clientHeight / $('surface').clientWidth);  // step back on narrow screens
  const ax = (title, extra) => ({ title: { text: title, font: { size: 13, color: C.muted } }, tickfont: { color: C.muted, size: 11 }, gridcolor: C.line, zeroline: false, showbackground: false, showspikes: false, ...extra });
  Plotly.react('surface', [{
    type: 'surface', x: rows.map(r => r.map(p => p[0])), y: rows.map((r, i) => r.map(() => y[i])), z: rows.map(r => r.map(p => p[1])),
    text: rows.map((r, i) => r.map(p => `Strike ${fmt(p[0], 0)}% of forward<br>${fmt(days[i], 0)} days<br>Implied vol ${fmt(p[1])}%`)), hoverinfo: 'text', colorscale: [[0, C.low], [1, C.high]], showscale: false,
    contours: { z: { show: true, usecolormap: false, color: C.paper, width: 1, start: 0, end: 100, size: 5 } },
    lighting: { ambient: .72, diffuse: .55, specular: .06, roughness: .9 },
  }, sliceLine()], layout({
    margin: { l: 0, r: 0, t: 0, b: 0 }, uirevision: 'keep', scene: {
      uirevision: 'keep', dragmode: 'turntable', aspectmode: 'manual', aspectratio: { x: 1.25, y: 1.5, z: .85 },
      camera: { eye: { x: 1.62 * back, y: -1.56 * back, z: .68 * back }, center: { x: -.06, y: -.06, z: -.12 } },
      xaxis: ax('Strike, % of forward', { ticksuffix: '%', nticks: 6 }), yaxis: ax('Days to expiry', { tickvals: ticks.map(Math.log10), ticktext: ticks.map(String) }),
      zaxis: ax('Implied volatility', { ticksuffix: '%', nticks: 6, rangemode: 'tozero' }),
    },
  }), CONFIG);
}
function sliceLine() {
  const s = slices()[chosen], c = curve(s, 70, ...limits[chosen]);
  return { type: 'scatter3d', mode: 'lines', x: c.map(p => p[0]), y: c.map(() => Math.log10(s.days)), z: c.map(p => p[1] + .25), line: { color: C.model, width: 8 }, hoverinfo: 'skip' };
}
function drawSlice() {
  const s = slices()[chosen], c = curve(s, 160), at = Math.round(s.days);
  const twin = slices().filter(o => o.expiry === s.expiry).length > 1;
  const name = `${day(s.expiry)}, ${at} days${twin ? (s.root === 'SPX' ? ' (settles at the open)' : ' (settles at the close)') : ''}`;
  $('expiryOut').textContent = name;
  $('expiry').setAttribute('aria-valuetext', name);
  Plotly.react('smile', [
    { type: 'scatter', mode: 'markers', name: 'Market quotes', x: s.k.map(strike), y: s.iv, marker: { color: C.quote, size: 6, opacity: .55 }, hovertemplate: 'Strike %{x:.1f}%<br>Quoted vol %{y:.1f}%<extra></extra>' },
    { type: 'scatter', mode: 'lines', name: 'Surface', x: c.map(p => p[0]), y: c.map(p => p[1]), line: { color: C.model, width: 2 }, hovertemplate: 'Strike %{x:.1f}%<br>Surface %{y:.1f}%<extra></extra>' },
  ], layout({
    margin: { l: 46, r: 8, t: 26, b: 42 }, showlegend: true, legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { color: C.ink } },
    xaxis: axis('Strike, % of forward', { ticksuffix: '%' }), yaxis: axis('', { ticksuffix: '%', nticks: 6 }),
  }), CONFIG);
  $('facts').innerHTML = [['At-the-money volatility', fmt(Model.sviVol(s.svi, s.T, 0)) + '%'], ['Forward price', fmt(s.F, 0)],
    ['Chance of a fall of more than 10%, as priced', fmt(100 * Model.probBelow(s.svi, Math.log(.9)), 1) + '%']].map(([t, d]) => `<div><dt>${t}</dt><dd>${d}</dd></div>`).join('');
}
function setMarket() {
  market = picked('market');
  const days = market === 'SPX' ? DATA.spx_day : DATA.nifty_day;
  chosen = slices().findIndex(s => s.days > 28.5);
  setLimits();
  $('expiry').max = slices().length - 1;
  $('expiry').value = chosen;
  const quotes = slices().reduce((a, s) => a + s.k.length, 0);
  $('sliceNote').textContent = `${fmt(quotes, 0)} quotes in ${slices().length} expiries, ${day(days)}, ${market === 'SPX' ? 'before the US market opened' : 'at the close'}.`;
  drawSurface();
  drawSlice();
}
function moveLine() {
  const { x, y, z } = sliceLine(), plot = $('surface');
  try {  // Restyling rebuilds the whole surface (0.5 s), so move only the line. Uses internals of the pinned Plotly 2.35.2.
    const scene = plot._fullLayout.scene._scene, line = Object.values(scene.traces).find(t => t.data.type === 'scatter3d');
    line.update(Object.assign(line.data, { x, y, z }));
    Object.assign(plot.data[1], { x, y, z });
    scene.glplot.redraw();
  } catch {
    Plotly.restyle(plot, { x: [x], y: [y], z: [z] }, [1]);
  }
}
function setExpiry(i) {
  chosen = i;
  $('expiry').value = i;
  moveLine();
  drawSlice();
}

/* ---------------- Heston ---------------- */
const SLIDERS = [
  { name: 'Volatility today', why: 'Lifts or lowers the short expiries.', min: 1, max: 40, step: .1, get: v => 100 * Math.sqrt(v), set: x => (x / 100) ** 2, show: v => fmt(100 * Math.sqrt(v)) + '%' },
  { name: 'Speed of return', why: 'How fast volatility goes back to its long-run level.', min: .1, max: 25, step: .1, get: v => v, set: x => x, show: v => fmt(v) },
  { name: 'Long-run volatility', why: 'Lifts or lowers the long expiries.', min: 1, max: 40, step: .1, get: v => 100 * Math.sqrt(v), set: x => (x / 100) ** 2, show: v => fmt(100 * Math.sqrt(v)) + '%' },
  { name: 'Volatility of volatility', why: 'Makes the curves bend more.', min: .1, max: 6, step: .01, get: v => v, set: x => x, show: v => fmt(v, 2) },
  { name: 'Link to the index', why: 'Below zero, volatility rises when the index falls, which tilts the curves.', min: -.99, max: .5, step: .01, get: v => v, set: x => x, show: v => fmt(v, 2) },
];
let P, calibration, curves;

function buildHeston() {
  calibration = new Model.Calibration(DATA.heston.smiles);
  curves = DATA.heston.smiles.map((s, i) => new Model.Pricer(range(s.k[0], s.k.at(-1), 48), s.T, calibration.parts[i].pricer.variance));
  const box = $('sliders'), before = box.querySelector('.buttons');
  SLIDERS.forEach((s, i) => {
    const d = document.createElement('div');
    d.innerHTML = `<label class="slider" for="h${i}"><span>${s.name}</span><output id="h${i}Out" for="h${i}"></output></label><input type="range" id="h${i}" min="${s.min}" max="${s.max}" step="${s.step}" aria-describedby="h${i}Why"><p class="why" id="h${i}Why">${s.why}</p>`;
    box.insertBefore(d, before);
    d.querySelector('input').addEventListener('input', e => { P[i] = s.set(+e.target.value); $('preset').value = ''; $('fitNote').textContent = ''; showParams(); redrawHeston(); });
  });
  $('preset').innerHTML = '<option value="">Your own settings</option>' + Object.keys(DATA.heston.presets).map(n => `<option value="${n}">${n === 'all expiries' ? 'Fitted to all 50 expiries' : 'Fitted to expiries ' + n}</option>`).join('');
  $('preset').value = 'all expiries';
  P = [...DATA.heston.presets['all expiries']];
  $('preset').addEventListener('change', e => { if (e.target.value) { $('fitNote').textContent = ''; glide(DATA.heston.presets[e.target.value]); } });
  $('fit').addEventListener('click', () => {
    $('fit').disabled = true;
    $('fitNote').textContent = 'Fitting…';
    setTimeout(() => {
      const best = calibration.fit(P);
      $('preset').value = '';
      glide(best.p, () => {
        $('fit').disabled = false;
        $('fitNote').textContent = `The best fit to these six expiries, from five starting points, is still ${fmt(best.error, 2)} vol points off.`;
      });
    }, 40);
  });
}
function glide(to, done = () => {}) {  // move the sliders to a fit, so the change can be followed
  const from = [...P], start = performance.now(), ms = calm.matches ? 0 : 800;
  const step = now => {
    const t = ms ? Math.min(1, Math.max(0, now - start) / ms) : 1, e = 1 - (1 - t) ** 3;
    P = from.map((x, i) => t === 1 ? to[i] : x + (to[i] - x) * e);
    showParams();
    drawHestonLines();
    if (t < 1) requestAnimationFrame(step); else done();
  };
  requestAnimationFrame(step);
}
function showParams() {
  SLIDERS.forEach((s, i) => { $('h' + i).value = s.get(P[i]); $(`h${i}Out`).textContent = s.show(P[i]); $('h' + i).setAttribute('aria-valuetext', s.show(P[i])); });
}
/* The six panels are drawn directly as SVG: only the lines move, so the sliders stay quick. */
const TOP = 50, BOX = { l: 38, r: 4, t: 6, b: 24, h: 205 };
let panels;
const px = v => v.toFixed(1);
function drawHeston() {
  const shell = $('smiles');
  if (!shell.children.length) shell.innerHTML = DATA.heston.smiles.map(s => `<figure><figcaption><b>${Math.round(s.days)} days</b> <span></span></figcaption><svg height="${BOX.h}" aria-hidden="true"></svg><div class="tip" hidden></div></figure>`).join('');
  panels = DATA.heston.smiles.map((s, i) => {
    const box = shell.children[i], svg = box.querySelector('svg'), w = svg.parentNode.clientWidth, x0 = strike(s.k[0]) - 1, x1 = strike(s.k.at(-1)) + 1;
    const iw = w - BOX.l - BOX.r, ih = BOX.h - BOX.t - BOX.b, X = v => (v - x0) / (x1 - x0) * iw, Y = v => ih - v / TOP * ih;
    const step = [5, 10, 20, 50].find(d => (x1 - x0) / d <= 4.2) || 50, ticks = [];
    for (let v = Math.ceil(x0 / step) * step; v <= x1; v += step) ticks.push(v);
    svg.setAttribute('viewBox', `0 0 ${w} ${BOX.h}`);
    svg.innerHTML = `<g transform="translate(${BOX.l} ${BOX.t})">`
      + [0, 10, 20, 30, 40, 50].map(v => `<line class="grid" x2="${iw}" y1="${px(Y(v))}" y2="${px(Y(v))}"/>${v % 20 ? '' : `<text x="-7" y="${px(Y(v) + 4)}" text-anchor="end">${v}%</text>`}`).join('')
      + ticks.map(v => `<line class="grid" x1="${px(X(v))}" x2="${px(X(v))}" y2="${ih}"/><text x="${px(X(v))}" y="${ih + 17}" text-anchor="middle">${v}%</text>`).join('')
      + `<svg width="${iw}" height="${ih}">${s.k.map((k, j) => `<circle cx="${px(X(strike(k)))}" cy="${px(Y(s.iv[j]))}" r="2.6"/>`).join('')}<path/><line class="cursor" y2="${ih}" visibility="hidden"/></svg></g>`;
    const p = { X, Y, xs: curves[i].k.map(k => X(strike(k))), path: svg.querySelector('path'), off: box.querySelector('span') };
    const tip = box.querySelector('.tip'), cursor = svg.querySelector('.cursor'), at = s.k.map(k => X(strike(k)));
    box.onpointermove = e => {
      const m = e.clientX - svg.getBoundingClientRect().left - BOX.l, j = at.reduce((best, v, n) => Math.abs(v - m) < Math.abs(at[best] - m) ? n : best, 0);
      const n = Math.max(1, p.xs.findIndex(v => v >= at[j])), f = (at[j] - p.xs[n - 1]) / (p.xs[n] - p.xs[n - 1]), model = p.vols[n - 1] + f * (p.vols[n] - p.vols[n - 1]);
      cursor.setAttribute('x1', at[j]);
      cursor.setAttribute('x2', at[j]);
      cursor.setAttribute('visibility', 'visible');
      tip.hidden = false;
      tip.innerHTML = `Strike ${fmt(strike(s.k[j]))}%<br>Quoted ${fmt(s.iv[j])}%<br>Model ${Number.isFinite(model) ? fmt(model) + '%' : 'no value'}`;
      const left = at[j] + BOX.l + 10;
      tip.style.left = (left + tip.offsetWidth > w ? left - 20 - tip.offsetWidth : left) + 'px';
    };
    box.onpointerleave = () => { tip.hidden = true; cursor.setAttribute('visibility', 'hidden'); };
    return p;
  });
  drawHestonLines();
}
function drawHestonLines() {
  const off = calibration.errors(P);
  panels.forEach((p, i) => {
    p.vols = curves[i].vols(P);
    let pen = 'M', d = '';
    p.vols.forEach((v, j) => { if (Number.isFinite(v)) { d += pen + px(p.xs[j]) + ' ' + px(p.Y(v)); pen = 'L'; } else pen = 'M'; });
    p.path.setAttribute('d', d);
    p.off.textContent = `${fmt(off[i], 2)} off`;
  });
  $('gap').textContent = fmt(Math.sqrt(off.reduce((a, e) => a + e * e, 0) / off.length), 2);
}
const redrawHeston = once(drawHestonLines);

/* ---------------- selling volatility ---------------- */
const SOURCES = {
  SPX: { real: 'PutWrite index', index: 'VIX', name: 'S&P 500', realNote: 'The PutWrite index sells real S&P 500 puts every month, so its returns reveal their price.', indexNote: 'Many free backtests use the VIX as the option price. It is higher than the at-the-money volatility a straddle is really sold at, so the profit is too good.' },
  NIFTY: { real: 'NSE closing prices', index: 'India VIX', name: 'NIFTY', realNote: 'The last traded price of the call and the put, from NSE’s daily files.', indexNote: 'Many free backtests use a volatility index as the option price. India VIX is higher than the at-the-money volatility a straddle is really sold at, so the profit is too good.' },
};
function setHedgeMarket() {
  const m = picked('hMarket'), c = DATA.hedging.costs[m], first = +DATA.hedging[m].real.month[0].slice(0, 4);
  $('realName').textContent = SOURCES[m].real;
  $('indexName').textContent = SOURCES[m].index;
  $('fut').value = c.futures_bp;
  $('opt').value = c.option_pct;
  $('from').min = first;
  $('from').value = first;
  drawHedging();
}
function drawHedging() {
  const m = picked('hMarket'), src = picked('price'), S = SOURCES[m], fut = +$('fut').value, opt = +$('opt').value, from = +$('from').value;
  const h = Model.hedging(DATA.hedging[m][src], fut, opt, from);
  $('futOut').textContent = `${fmt(fut / 100, 3)}% of value`;
  $('optOut').textContent = `${fmt(opt)}% of premium`;
  $('fromOut').textContent = from;
  $('priceNote').textContent = S[src + 'Note'];
  const years = {}, each = m === 'SPX' ? w => `Trades opened in the worst month, ${w}, lost ${fmt(-h.worst)}% on average` : w => `The worst trade, opened in ${w}, lost ${fmt(-h.worst)}%`;
  const when = new Date(h.worstMonth + '-01T00:00:00Z').toLocaleDateString('en-GB', { month: 'long', year: 'numeric', timeZone: 'UTC' });
  const real = Model.hedging(DATA.hedging[m].real, fut, opt, from).avgHedged;
  const sure = src === 'index' ? `But nobody could sell at that price: with ${m === 'SPX' ? 'the PutWrite index' : 'NSE closing prices'} it is ${fmt(real, 2)}%.` : Math.abs(h.t) < 2 ? 'That is too close to zero to tell apart from luck.' : h.avgHedged > 0 ? 'That is hard to put down to luck.' : 'That is a reliable loss.';
  $('verdict').innerHTML = `Since ${from}, the hedged trade ${h.avgHedged >= 0 ? 'earned' : 'lost'} <b>${fmt(Math.abs(h.avgHedged), 2)}% of the index per trade</b> after these costs (<span class="keep">t-statistic</span> ${fmt(h.t)}). ${sure} ${each(when)}${h.avgHedged > 0 && h.t >= 2 ? `, as much as ${fmt(-h.worst / h.avgHedged, 0)} average trades earn` : ''}.`;
  const run = x => { let t = 0; return x.map(v => t += v); }, a = run(h.hedged), b = run(h.unhedged);
  const line = (y, name, color, width) => ({ type: 'scatter', mode: 'lines', x: h.month.map(d => d + '-01'), y, name, line: { color, width }, hovertemplate: '%{y:.1f}%' });
  Plotly.react('total', [line(b, 'Not hedged', C.muted, 1.5), line(a, 'Hedged every day', C.quote, 2.5)], layout({
    margin: { l: 64, r: 8, t: 30, b: 36 }, hovermode: 'x unified', showlegend: true, legend: { orientation: 'h', x: 0, y: 1.01, yanchor: 'bottom', traceorder: 'reversed', font: { color: C.ink } },
    xaxis: axis('', { type: 'date', showgrid: false, hoverformat: '%B %Y' }), yaxis: axis('Total profit, % of the index', { ticksuffix: '%', zeroline: true, zerolinecolor: C.muted }),
  }), CONFIG);
  h.month.forEach((d, i) => { const y = years[d.slice(0, 4)] ||= { n: 0, h: 0, u: 0, w: Infinity }; y.n += h.n[i]; y.h += h.n[i] * h.hedged[i]; y.u += h.n[i] * h.unhedged[i]; y.w = Math.min(y.w, h.hedged[i]); });
  $('years').innerHTML = '<thead><tr><th>Year</th><th>Trades</th><th>Hedged, average</th><th>Hedged, worst month</th><th>Not hedged, average</th></tr></thead><tbody>'
    + Object.entries(years).map(([y, v]) => `<tr><td>${y}</td><td>${v.n}</td><td>${fmt(v.h / v.n, 2)}%</td><td>${fmt(v.w, 2)}%</td><td>${fmt(v.u / v.n, 2)}%</td></tr>`).join('') + '</tbody>';
}

/* ---------------- start ---------------- */
function drawAll() {
  readColours();
  drawSurface();
  drawSlice();
  drawHedging();
}
function start() {
  if (typeof Plotly === 'undefined') {
    document.querySelectorAll('.plot').forEach(p => { p.classList.add('failed'); p.textContent = 'The chart library did not load from cdn.plot.ly. Check the connection and reload the page.'; });
    return;
  }
  readColours();
  setMarket();
  $('surface').on('plotly_click', e => {
    const y = e.points[0].y, gap = s => Math.abs(Math.log10(s.days) - y), all = slices();
    setTimeout(setExpiry, 0, all.reduce((best, s, i) => gap(s) < gap(all[best]) ? i : best, 0));  // the click arrives while Plotly is still drawing
  });
  $('surface').addEventListener('wheel', e => e.stopPropagation(), { capture: true, passive: true });  // let the page scroll over the 3D chart
  document.querySelectorAll('input[name=market]').forEach(r => r.addEventListener('change', setMarket));
  $('expiry').addEventListener('input', once(() => setExpiry(+$('expiry').value)));
  buildHeston();
  showParams();
  drawHeston();
  setHedgeMarket();
  document.querySelectorAll('input[name=hMarket]').forEach(r => r.addEventListener('change', setHedgeMarket));
  document.querySelectorAll('input[name=price], #fut, #opt, #from').forEach(r => r.addEventListener('input', once(drawHedging)));
  dark.addEventListener('change', drawAll);
  let width = $('smiles').clientWidth;
  new ResizeObserver(once(() => { if ($('smiles').clientWidth !== width) { width = $('smiles').clientWidth; drawHeston(); } })).observe($('smiles'));
  $('sources').textContent = `Option quotes: Yahoo Finance (S&P 500, ${day(DATA.spx_day)}) and NSE (NIFTY, ${day(DATA.nifty_day)}). Histories: Cboe, NSE and Yahoo Finance.`;
}
start();
