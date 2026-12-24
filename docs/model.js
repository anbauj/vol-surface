/* The maths behind the page, ported from src/volsurf (svi.py, arbitrage.py, heston.py, hedging.py).
   tests/test_site.py runs this file and compares it with the Python versions. */
const Model = (() => {
  // Normal distribution function to double precision (Hart 1968, as given by West 2005).
  function N(x) {
    const a = Math.abs(x);
    if (a > 37) return x > 0 ? 1 : 0;
    const e = Math.exp(-a * a / 2);
    let c;
    if (a < 7.07106781186547) {
      const p = (((((0.0352624965998911 * a + 0.700383064443688) * a + 6.37396220353165) * a + 33.912866078383) * a + 112.079291497871) * a + 221.213596169931) * a + 220.206867912376;
      const q = ((((((0.0883883476483184 * a + 1.75566716318264) * a + 16.064177579207) * a + 86.7807322029461) * a + 296.564248779674) * a + 637.333633378831) * a + 793.826512519948) * a + 440.413735824752;
      c = e * p / q;
    } else {
      c = e / (a + 1 / (a + 2 / (a + 3 / (a + 4 / (a + 0.65))))) / 2.506628274631;
    }
    return x > 0 ? 1 - c : c;
  }
  const pdf = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);

  /* ---- SVI: total variance of one expiry at log-strike k ---- */
  const sviW = ([a, b, rho, m, s], k) => a + b * (rho * (k - m) + Math.hypot(k - m, s));
  const sviVol = (p, T, k) => 100 * Math.sqrt(sviW(p, k) / T);
  // Risk-neutral probability that ln(S_T/F) ends below x.
  function probBelow(p, x) {
    const [, b, rho, m, s] = p, w = sviW(p, x), sw = Math.sqrt(w);
    const w1 = b * (rho + (x - m) / Math.hypot(x - m, s)), d2 = -x / sw - sw / 2;
    return N(-d2) + pdf(d2) * w1 / (2 * sw);
  }

  /* ---- Black, with the forward set to 1 and s = vol * sqrt(T) ---- */
  function otm(k, s) {
    const d1 = -k / s + s / 2, d2 = d1 - s, K = Math.exp(k);
    return k < 0 ? K * N(-d2) - N(-d1) : N(d1) - K * N(d2);
  }
  function impliedVol(price, k, T) {
    let lo = 1e-4, hi = 8;
    if (!(price > otm(k, lo)) || !(price < otm(k, hi))) return NaN;
    for (let i = 0; i < 52; i++) {
      const s = (lo + hi) / 2;
      if (otm(k, s) < price) lo = s; else hi = s;
    }
    return 100 * (lo + hi) / 2 / Math.sqrt(T);
  }

  /* ---- Heston. Parameters are always [v0, kappa, theta, sigma, rho] ---- */
  function gauss(n) {  // Gauss-Legendre nodes and weights on [-1, 1]
    const x = new Float64Array(n), w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), d = 1;
      for (let it = 0; it < 100; it++) {
        let p0 = 1, p1 = 0;
        for (let j = 0; j < n; j++) [p0, p1] = [((2 * j + 1) * z * p0 - j * p1) / (j + 1), p0];
        d = n * (z * p0 - p1) / (z * z - 1);
        const step = p0 / d;
        z -= step;
        if (Math.abs(step) < 1e-15) break;
      }
      x[i] = z;
      w[i] = 2 / ((1 - z * z) * d * d);
    }
    return [x, w];
  }
  const RULES = {};
  const rule = n => RULES[n] || (RULES[n] = gauss(n));

  // Lewis (2001) integral for one expiry. The strike tables do not depend on the parameters.
  class Pricer {
    constructor(k, T, variance) {
      const s = Math.sqrt(variance), u = [], w = [];
      let a = 0;
      for (const [b, n] of [[1, 16], [4, 16], [3 / s, 48], [12 / s, 96], [60 / s, 160], [400 / s, 160]]) {
        const [x, wx] = rule(n);
        for (let i = 0; i < n; i++) { u.push(a + (b - a) * (x[i] + 1) / 2); w.push(wx[i] * (b - a) / 2); }
        a = b;
      }
      Object.assign(this, { k, T, variance, u, cos: new Float64Array(k.length * u.length), sin: new Float64Array(k.length * u.length) });
      k.forEach((kj, j) => u.forEach((ui, i) => {
        const c = Math.exp(kj / 2) * w[i] / (ui * ui + 0.25) / Math.PI, at = j * u.length + i;
        this.cos[at] = c * Math.cos(kj * ui);
        this.sin[at] = c * Math.sin(kj * ui);
      }));
    }
    // Characteristic function at u - i/2 (Albrecher et al. 2007 form), as [real, imaginary].
    phi([v0, kappa, theta, sigma, rho]) {
      const { u, T } = this, n = u.length, re = new Float64Array(n), im = new Float64Array(n), s2 = sigma * sigma;
      for (let i = 0; i < n; i++) {
        const br = kappa - rho * sigma / 2, bi = -rho * sigma * u[i];
        const zr = br * br - bi * bi + s2 * (u[i] * u[i] + 0.25), zi = 2 * br * bi;          // d^2
        const r = Math.hypot(zr, zi);
        const dr = Math.sqrt((r + zr) / 2), di = dr > 0 ? zi / (2 * dr) : Math.sqrt(r);       // d
        const mr = br - dr, mi = bi - di, pr = br + dr, pi = bi + di, pp = pr * pr + pi * pi;
        const gr = (mr * pr + mi * pi) / pp, gi = (mi * pr - mr * pi) / pp;                   // g
        const E = Math.exp(-dr * T), er = E * Math.cos(di * T), ei = -E * Math.sin(di * T);   // exp(-dT)
        const nr = 1 - (gr * er - gi * ei), ni = -(gr * ei + gi * er);                        // 1 - g e
        const qr = 1 - gr, qi = -gi;                                                          // 1 - g
        const lr = Math.log(Math.hypot(nr, ni) / Math.hypot(qr, qi)), li = Math.atan2(ni * qr - nr * qi, nr * qr + ni * qi);
        const c = kappa * theta / s2, nn = nr * nr + ni * ni;
        const tr = mr * (1 - er) + mi * ei, ti = mi * (1 - er) - mr * ei;                     // (b - d)(1 - e)
        const ar = c * (mr * T - 2 * lr) + v0 / s2 * (tr * nr + ti * ni) / nn;
        const ai = c * (mi * T - 2 * li) + v0 / s2 * (ti * nr - tr * ni) / nn;
        const A = Math.exp(ar);
        re[i] = A * Math.cos(ai);
        im[i] = A * Math.sin(ai);
      }
      return [re, im];
    }
    // Out-of-the-money option prices, as a fraction of the forward.
    prices(p) {
      const [re, im] = this.phi(p), n = this.u.length;
      return this.k.map((k, j) => {
        let sum = 0;
        for (let i = 0, at = j * n; i < n; i++, at++) sum += re[i] * this.cos[at] + im[i] * this.sin[at];
        return 1 - sum - (k < 0 ? 1 - Math.exp(k) : 0);
      });
    }
    vols(p) { return this.prices(p).map((c, j) => impliedVol(c, this.k[j], this.T)); }
  }

  function atm(k, iv) {
    const i = Math.max(1, k.findIndex(x => x >= 0));
    return iv[i - 1] + (iv[i] - iv[i - 1]) * (0 - k[i - 1]) / (k[i] - k[i - 1]);
  }

  const LO = [1e-4, 0.01, 1e-4, 0.01, -0.999], HI = [1, 25, 1, 10, 0.999];
  const STARTS = [[.02, 2, .04, .8, -.7], [.01, 8, .03, 2, -.6], [.04, .5, .08, .4, -.8], [.015, 15, .03, 4, -.7]];

  // Least squares as in Stage 3: (model price - market price) / vega, every expiry weighted equally.
  class Calibration {
    constructor(smiles) {
      this.parts = smiles.map(({ k, iv, T }) => {
        const target = [], weight = [];
        k.forEach((x, j) => {
          const s = iv[j] / 100 * Math.sqrt(T);
          target.push(otm(x, s));
          weight.push(100 / Math.max(pdf(-x / s + s / 2) * Math.sqrt(T), 1e-12) / Math.sqrt(k.length * smiles.length));
        });
        return { pricer: new Pricer(k, T, (atm(k, iv) / 100) ** 2 * T), target, weight };
      });
    }
    residuals(p) { return this.parts.flatMap(q => q.pricer.prices(p).map((c, j) => (c - q.target[j]) * q.weight[j])); }
    error(p) { return Math.sqrt(this.residuals(p).reduce((a, r) => a + r * r, 0)); }
    // Error of each expiry on its own, in vol points.
    errors(p) {
      return this.parts.map(q => Math.sqrt(this.parts.length * q.pricer.prices(p).reduce((a, c, j) => a + ((c - q.target[j]) * q.weight[j]) ** 2, 0)));
    }
    // Levenberg-Marquardt with the parameters kept inside their limits.
    descend(p) {
      p = p.map((x, i) => Math.min(HI[i], Math.max(LO[i], x)));
      let r = this.residuals(p), cost = r.reduce((a, x) => a + x * x, 0), damp = 1e-2;
      for (let it = 0; it < 80; it++) {
        const J = p.map((x, i) => {
          let h = 1e-6 * Math.max(Math.abs(x), 1e-2);
          if (x + h > HI[i]) h = -h;
          return this.residuals(p.map((y, j) => j === i ? y + h : y)).map((y, j) => (y - r[j]) / h);
        });
        const dot = (a, b) => a.reduce((t, x, i) => t + x * b[i], 0);
        const grad = J.map(j => dot(j, r)), A = J.map(a => J.map(b => dot(a, b)));
        const free = p.map((x, i) => !((x <= LO[i] && grad[i] > 0) || (x >= HI[i] && grad[i] < 0)));
        let better = false;
        for (let t = 0; t < 12 && !better; t++) {
          const step = solve(A, grad, damp, free), q = p.map((x, i) => Math.min(HI[i], Math.max(LO[i], x - step[i])));
          const rq = this.residuals(q), cq = rq.reduce((a, x) => a + x * x, 0);
          if (cq < cost) {
            better = true;
            const gain = 1 - cq / cost;
            [p, r, cost] = [q, rq, cq];
            damp = Math.max(damp / 5, 1e-9);
            if (gain < 1e-9) return { p, error: Math.sqrt(cost) };
          } else damp *= 4;
        }
        if (!better) break;
      }
      return { p, error: Math.sqrt(cost) };
    }
    fit(from) { return (from ? [from] : []).concat(STARTS).map(s => this.descend(s)).sort((a, b) => a.error - b.error)[0]; }
  }
  function solve(A, g, damp, free) {
    const n = g.length, M = A.map((row, i) => free[i] ? row.map((x, j) => free[j] ? (i === j ? x * (1 + damp) + 1e-300 : x) : 0).concat(g[i])
      : row.map((_, j) => +(i === j)).concat(0));
    for (let c = 0; c < n; c++) {
      let b = c;
      for (let i = c + 1; i < n; i++) if (Math.abs(M[i][c]) > Math.abs(M[b][c])) b = i;
      [M[c], M[b]] = [M[b], M[c]];
      for (let i = 0; i < n; i++) if (i !== c) {
        const f = M[i][c] / M[c][c];
        for (let j = c; j <= n; j++) M[i][j] -= f * M[c][j];
      }
    }
    return M.map((row, i) => row[n] / row[i]);
  }

  /* ---- Stage 4: monthly averages of the straddle trades, at any cost level ---- */
  function hedging(book, futuresBp, optionPct, fromYear = 0) {
    const at = book.month.map((m, i) => i).filter(i => +book.month[i].slice(0, 4) >= fromYear);
    const fee = i => optionPct / 100 * book.premium[i];
    const month = at.map(i => book.month[i]), n = at.map(i => book.n[i]);
    const hedged = at.map(i => book.hedged[i] - fee(i) - futuresBp / 1e4 * book.turnover[i]);
    const unhedged = at.map(i => book.unhedged[i] - fee(i));
    const total = n.reduce((a, x) => a + x, 0), mean = x => x.reduce((a, v, i) => a + v * n[i], 0) / total;
    return { month, n, trades: total, hedged, unhedged, avgHedged: mean(hedged), avgUnhedged: mean(unhedged), t: neweyWest(hedged, book.lags), worst: Math.min(...hedged), worstMonth: month[hedged.indexOf(Math.min(...hedged))] };
  }
  function neweyWest(x, lags) {
    const n = x.length, m = x.reduce((a, v) => a + v, 0) / n, e = x.map(v => v - m);
    let s = e.reduce((a, v) => a + v * v, 0) / n;
    for (let k = 1; k <= lags; k++) {
      let c = 0;
      for (let i = k; i < n; i++) c += e[i] * e[i - k];
      s += 2 * (1 - k / (lags + 1)) * c / n;
    }
    return m / Math.sqrt(s / n);
  }
  return { N, sviVol, sviW, probBelow, impliedVol, otm, Pricer, Calibration, hedging, neweyWest, LO, HI };
})();
if (typeof module !== 'undefined') module.exports = Model;
