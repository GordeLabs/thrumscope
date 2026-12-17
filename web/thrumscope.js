/* Thrumscope in the browser: a line-for-line port of thrumscope/features.py,
 * model.py, diagnose.py, flow.py and baseline.py. Keep them in step;
 * tests/test_parity.py checks that both give the same numbers. */
(function (root) {
  "use strict";
  const EPS = 1e-12;
  const MAX_SAMPLES = 131072;
  const ROT_FEATURES = ["h05", "h1", "h2", "h3", "hhi", "hsub", "nharm", "r1", "r2", "kurt", "crest", "hfk",
    "env_pk", "env_sb", "env_h2", "env_1x", "env_ord"];

  const rnd = (v) => Math.floor(v + 0.5);
  function nextpow2(n) { let p = 1; while (p < n) p *= 2; return p; }
  function mean(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s / a.length; }

  // in-place iterative radix-2 complex FFT; inverse when inv = true (unscaled)
  function fft(re, im, inv) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (inv ? 2 : -2) * Math.PI / len;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      const half = len >> 1;
      // precompute twiddles for accuracy
      const tr = new Float64Array(half), ti = new Float64Array(half);
      for (let k = 0; k < half; k++) { tr[k] = Math.cos(ang * k); ti[k] = Math.sin(ang * k); }
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const a = i + k, b = a + half;
          const xr = re[b] * tr[k] - im[b] * ti[k];
          const xi = re[b] * ti[k] + im[b] * tr[k];
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
      void wr; void wi;
    }
  }

  function hann(n) {
    const w = new Float64Array(n);
    if (n < 2) { w.fill(1); return w; }
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1));
    return w;
  }

  function prep(x, fs) {
    const n = Math.min(x.length, MAX_SAMPLES);
    if (n < 256) throw new Error("need at least 256 samples");
    if (fs < 200) throw new Error("sample rate must be at least 200 Hz");
    const y = new Float64Array(n);
    let s = 0; for (let i = 0; i < n; i++) { y[i] = x[i]; s += x[i]; }
    const m = s / n; for (let i = 0; i < n; i++) y[i] -= m;
    return y;
  }

  function spectrum(x, fs) {
    const n = x.length, w = hann(n), N = nextpow2(n) * 2;
    const re = new Float64Array(N), im = new Float64Array(N);
    let sw = 0, sw2 = 0;
    for (let i = 0; i < n; i++) { re[i] = x[i] * w[i]; sw += w[i]; sw2 += w[i] * w[i]; }
    fft(re, im, false);
    const M = N / 2 + 1, A = new Float64Array(M), L = new Float64Array(M), X2 = new Float64Array(M);
    for (let k = 0; k < M; k++) {
      X2[k] = re[k] * re[k] + im[k] * im[k];
      A[k] = Math.sqrt(X2[k]) * 2 / sw;
      L[k] = 20 * Math.log10(A[k] + EPS);
    }
    return { A, L, X2, df: fs / N, N, n, sw, sw2 };
  }

  function movavg(v, half) {
    half = Math.max(1, Math.floor(half));
    const n = v.length, c = new Float64Array(n + 1), out = new Float64Array(n);
    for (let i = 0; i < n; i++) c[i + 1] = c[i] + v[i];
    for (let i = 0; i < n; i++) {
      const lo = Math.max(i - half, 0), hi = Math.min(i + half + 1, n);
      out[i] = (c[hi] - c[lo]) / (hi - lo);
    }
    return out;
  }

  const bin = (f, df) => rnd(f / df);

  function peakIn(v, f, tol, df) {
    const lo = Math.max(bin(f - tol, df), 0), hi = Math.min(bin(f + tol, df), v.length - 1);
    if (hi < lo) return [-1e9, lo];
    let best = -Infinity, k = lo;
    for (let i = lo; i <= hi; i++) if (v[i] > best) { best = v[i]; k = i; }
    return [best, k];
  }

  function medianIn(v, flo, fhi, df) {
    const lo = Math.max(bin(flo, df), 1), hi = Math.min(bin(fhi, df), v.length - 1);
    if (hi < lo) return v[Math.min(lo, v.length - 1)];
    const s = Array.prototype.slice.call(v, lo, hi + 1).sort((a, b) => a - b);
    return s[Math.floor((s.length - 1) / 2)];
  }

  function harmonicDb(sp, f, fr) {
    if (f + 0.45 * fr >= sp.df * (sp.L.length - 1) || f < 2 * sp.df) return 0;
    const tol = Math.max(0.015 * f, 2 * sp.df);
    const pk = peakIn(sp.L, f, tol, sp.df)[0];
    const fl = medianIn(sp.L, f - 0.45 * fr, f + 0.45 * fr, sp.df);
    return Math.min(Math.max(pk - fl, 0), 80);
  }

  function estimateSpeed(sp, fs, fmin = 4, fmax = 120) {
    fmax = Math.min(fmax, fs / 10);
    const half = Math.max(2, rnd(2 / sp.df));
    const ma = movavg(sp.L, half), S = new Float64Array(sp.L.length);
    for (let i = 0; i < S.length; i++) S[i] = Math.max(sp.L[i] - ma[i], 0);
    const weights = [1, 0.7, 0.5, 0.4];
    let best = -1, bestF = fmin;
    const scores = [];
    for (let f = fmin; f <= fmax; f *= 1.002) {
      const s1 = peakIn(S, f, Math.max(0.01 * f, sp.df), sp.df)[0];
      let sc = 0;
      for (let k = 1; k <= 4; k++) {
        const v = peakIn(S, k * f, Math.max(0.01 * k * f, sp.df), sp.df)[0];
        sc += weights[k - 1] * Math.min(v, 40);
      }
      if (s1 < 3) sc *= 0.5;
      scores.push(sc);
      if (sc > best) { best = sc; bestF = f; }
    }
    const sAt = (f) => Math.min(peakIn(S, f, Math.max(0.01 * f, sp.df), sp.df)[0], 40);
    if (2 * bestF <= fmax) {
      const odd = (sAt(bestF) + sAt(3 * bestF)) / 2, even = (sAt(2 * bestF) + sAt(4 * bestF)) / 2;
      if (even - odd > 8) bestF *= 2;
    }
    let bestR = -1, fr = bestF;
    for (let g = bestF * 0.985; g <= bestF * 1.015; g *= 1.0002) {
      let tot = 0;
      for (let k = 1; k <= 3; k++) { const b = bin(k * g, sp.df); if (b < sp.A.length) tot += sp.A[b] / k; }
      if (tot > bestR) { bestR = tot; fr = g; }
    }
    scores.sort((a, b) => a - b);
    const med = scores.length ? scores[Math.floor(scores.length / 2)] : 0;
    return [fr, Math.min(Math.max((best - med) / 40, 0), 1)];
  }

  function kurtosis(x) {
    const m = mean(x);
    let m2 = 0, m4 = 0;
    for (let i = 0; i < x.length; i++) { const d = x[i] - m, d2 = d * d; m2 += d2; m4 += d2 * d2; }
    m2 /= x.length; m4 /= x.length;
    if (m2 <= EPS) return 0;
    return m4 / (m2 * m2) - 3;
  }
  const slog = (v) => Math.sign(v) * Math.log1p(Math.abs(v));

  function bandEnergy(sp, flo, fhi) {
    const lo = Math.max(bin(flo, sp.df), 1), hi = Math.min(bin(fhi, sp.df), sp.X2.length - 1);
    if (hi < lo) return EPS;
    let s = 0; for (let i = lo; i <= hi; i++) s += sp.X2[i];
    return s + EPS;
  }

  function analyticBand(x, fs, flo, fhi) {
    const n = x.length, M = nextpow2(n);
    const re = new Float64Array(M), im = new Float64Array(M);
    re.set(x.subarray ? x.subarray(0, n) : x);
    fft(re, im, false);
    for (let k = 0; k < M; k++) {
      const f = k * fs / M;
      const h = (f >= flo && f <= fhi) ? 2 : 0;
      re[k] *= h; im[k] *= h;
    }
    fft(re, im, true);
    const real = new Float64Array(n), env = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = re[i] / M, b = im[i] / M;
      real[i] = a; env[i] = Math.sqrt(a * a + b * b);
    }
    return [real, env];
  }

  function chooseBand(x, fs, fr) {
    const top = 0.45 * fs, floor = Math.max(10 * fr, 0.1 * fs);
    let cands = [];
    for (let lo = 250; lo < top; lo *= 2) {
      const hi = Math.min(lo * 2, top);
      if (lo >= floor && hi - lo >= 150) cands.push([lo, hi]);
    }
    if (!cands.length) cands = [[0.25 * fs, top]];
    let best = [-1e9, cands[0][0], cands[0][1]];
    for (const [lo, hi] of cands) {
      const k = kurtosis(analyticBand(x, fs, lo, hi)[0]);
      if (k > best[0]) best = [k, lo, hi];
    }
    return [best[1], best[2], best[0]];
  }

  function envelopeFeatures(x, fs, fr) {
    const [lo, hi, k] = chooseBand(x, fs, fr);
    let env = analyticBand(x, fs, lo, hi)[1];
    const m = mean(env);
    env = env.map((v) => v - m);
    const es = spectrum(env, fs);
    const half = Math.max(2, rnd(0.3 * fr / es.df));
    const ma = movavg(es.L, half), S = new Float64Array(es.L.length);
    for (let i = 0; i < S.length; i++) S[i] = Math.max(es.L[i] - ma[i], 0);
    let best = 0, fd = 0;
    const b0 = Math.max(bin(2 * fr, es.df), 1), b1 = Math.min(bin(12 * fr, es.df), S.length - 1);
    for (let b = b0; b <= b1; b++) {
      const order = b * es.df / fr;
      if (Math.abs(order - Math.round(order)) < 0.1) continue;
      if (S[b] > best) { best = S[b]; fd = b * es.df; }
    }
    const at = (f) => {
      if (f <= 0 || f >= es.df * (S.length - 1)) return 0;
      return peakIn(S, f, Math.max(0.015 * f, 2 * es.df), es.df)[0];
    };
    if (fd > 0 && fd / 2 >= 2 * fr) {
      const hv = at(fd / 2), o = fd / 2 / fr;
      if (hv > 6 && hv > 0.6 * best && Math.abs(o - Math.round(o)) >= 0.1) { fd = fd / 2; best = Math.max(best, hv); }
    }
    let sb = 0, h2 = 0, order = 0;
    if (fd > 0) { sb = 0.5 * (at(fd - fr) + at(fd + fr)); h2 = at(2 * fd); order = fd / fr; }
    return {
      band: [lo, hi], hfk: slog(k), env_pk: best, env_sb: sb, env_h2: h2, env_1x: at(fr),
      env_ord: order * Math.min(best / 10, 1), defect_hz: fd, envSpectrum: es, envProm: S,
    };
  }

  function rotatingFeatures(x0, fs, rpm) {
    const x = prep(x0, fs), sp = spectrum(x, fs);
    let fr, conf;
    if (rpm) { fr = rpm / 60; conf = 1; } else { [fr, conf] = estimateSpeed(sp, fs); }
    const h = {};
    for (const k of [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10]) h[k] = harmonicDb(sp, k * fr, fr);
    const hiList = [4, 5, 6, 7, 8, 9, 10].map((k) => h[k]);
    const tot = bandEnergy(sp, 0.3 * fr, Math.min(fs / 2, 1000));
    const tol = Math.max(0.015 * fr, 2 * sp.df);
    const e1 = bandEnergy(sp, fr - tol, fr + tol), e2 = bandEnergy(sp, 2 * fr - 2 * tol, 2 * fr + 2 * tol);
    const env = envelopeFeatures(x, fs, fr);
    let ms = 0, mx = 0;
    for (let i = 0; i < x.length; i++) { ms += x[i] * x[i]; mx = Math.max(mx, Math.abs(x[i])); }
    const rms = Math.sqrt(ms / x.length) + EPS;
    const f = {
      h05: h[0.5], h1: h[1], h2: h[2], h3: h[3], hhi: mean(hiList), hsub: 0.5 * (h[1.5] + h[2.5]),
      nharm: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].filter((k) => h[k] > 8).length,
      r1: 10 * Math.log10(e1 / tot), r2: 10 * Math.log10(e2 / tot),
      kurt: slog(kurtosis(x)), crest: 20 * Math.log10(mx / rms), hfk: env.hfk,
      env_pk: env.env_pk, env_sb: env.env_sb, env_h2: env.env_h2, env_1x: env.env_1x, env_ord: env.env_ord,
    };
    return { fs, fr, frConf: conf, features: f, vector: ROT_FEATURES.map((k) => f[k]), spectrum: sp, env, x };
  }

  function velocityRms(x0, fs, flo = 10, fhi = 1000) {
    const x = prep(x0, fs), sp = spectrum(x, fs);
    fhi = Math.min(fhi, fs / 2 * 0.95);
    const lo = Math.max(bin(flo, sp.df), 1), hi = Math.min(bin(fhi, sp.df), sp.X2.length - 1);
    let s = 0;
    for (let b = lo; b <= hi; b++) { const g = 9.80665 * 1000 / (2 * Math.PI * b * sp.df); s += sp.X2[b] * g * g; }
    return Math.sqrt(2 * s / (sp.N * sp.sw2));
  }

  function flowLevel(x0, fs, flo = 100, fhi = 4000) {
    const x = prep(x0, fs), sp = spectrum(x, fs);
    fhi = Math.min(fhi, 0.45 * fs);
    const lo = Math.max(bin(flo, sp.df), 1), hi = Math.min(bin(fhi, sp.df), sp.X2.length - 1);
    let s = 0; for (let b = lo; b <= hi; b++) s += sp.X2[b];
    return 2 * s / (sp.N * sp.sw2) + EPS;
  }

  // ------------------------------------------------------------ model ----
  function modelProba(m, feats) {
    const x = m.features.map((k, i) => (feats[k] - m.mu[i]) / m.sd[i]);
    let h = x;
    if (m.W1.length) {
      const H = m.b1.length;
      h = new Array(H).fill(0).map((_, j) => {
        let s = m.b1[j]; for (let i = 0; i < x.length; i++) s += x[i] * m.W1[i][j]; return Math.tanh(s);
      });
    }
    const z = m.classes.map((_, c) => { let s = m.b2[c]; for (let j = 0; j < h.length; j++) s += h[j] * m.W2[j][c]; return s; });
    const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / t);
  }

  function classify(bundle, feats, fs) {
    const pb = modelProba(bundle.bearing, feats)[1];
    const ps = modelProba(bundle.shaft, feats);
    const probs = {};
    bundle.shaft.classes.forEach((c, i) => { probs[c] = ps[i] * (1 - pb); });
    probs.bearing = pb;
    const shaftTop = bundle.shaft.classes[ps.indexOf(Math.max(...ps))];
    return { condition: pb >= bundle.bearing_threshold ? "bearing" : shaftTop, probabilities: probs, p_bearing: pb,
      shaft_condition: shaftTop, bearing_check_ok: fs >= bundle.min_fs_bearing };
  }

  // --------------------------------------------------------- diagnose ----
  const LABELS = { healthy: "Looks healthy", imbalance: "Imbalance", misalignment: "Misalignment",
    looseness: "Mechanical looseness", bearing: "Bearing wear" };
  const ADVICE = {
    healthy: "No fault pattern stands out. Record a baseline now so later changes are easy to spot.",
    imbalance: "Strong vibration at exactly once per revolution. Check for dirt build-up, a bent blade or a missing balance weight.",
    misalignment: "Strong vibration at twice per revolution. Check the coupling and shaft alignment, and that the mounting feet sit flat.",
    looseness: "Many harmonics and half-order peaks. Check mounting bolts, the base and bearing housings for play.",
    bearing: "Repeating impacts at a non-integer multiple of running speed: the classic sign of a damaged bearing. Plan a replacement and keep an eye on the trend.",
  };
  const RACE_TEXT = { outer: "outer race", inner: "inner race", ball: "rolling element (ball)", cage: "cage" };
  const ISO_ZONES = [[0.71, "A", "good"], [1.8, "B", "acceptable"], [4.5, "C", "unsatisfactory"], [1e9, "D", "unacceptable"]];

  function isoZone(v) { for (const [lim, z, t] of ISO_ZONES) if (v < lim) return { zone: z, meaning: t }; return { zone: "D", meaning: "unacceptable" }; }

  function bearingOrders(nBalls, ballD, pitchD, angleDeg = 0) {
    const r = ballD / pitchD * Math.cos(angleDeg * Math.PI / 180);
    return { outer: nBalls / 2 * (1 - r), inner: nBalls / 2 * (1 + r), ball: pitchD / (2 * ballD) * (1 - r * r) * 2, cage: 0.5 * (1 - r) };
  }

  function matchRace(order, orders, tol = 0.03) {
    let best = null, err = tol;
    for (const [name, o] of Object.entries(orders)) for (const h of [1, 2]) {
      const e = Math.abs(order - h * o) / (h * o);
      if (e < err) { best = name; err = e; }
    }
    return best;
  }

  function windows(x, fs, sec = 2, maxN = 5) {
    const n = Math.floor(sec * fs);
    if (x.length < 1.5 * n) return [x];
    const out = [];
    for (let i = 0; i < Math.min(maxN, Math.floor(x.length / n)); i++) out.push(x.slice(i * n, (i + 1) * n));
    return out;
  }
  const median = (a) => { const s = [...a].sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]); };

  function analyze(bundle, x, fs, opts = {}) {
    const rpm = opts.rpm || null;
    const wins = windows(x, fs);
    let an = wins.map((w) => rotatingFeatures(w, fs, rpm));
    if (!rpm && an.length > 1) { const fr = median(an.map((a) => a.fr)); an = wins.map((w) => rotatingFeatures(w, fs, fr * 60)); }
    const feats = {};
    for (const k of Object.keys(an[0].features)) feats[k] = mean(an.map((a) => a.features[k]));
    const a0 = an[0], res = classify(bundle, feats, fs), cond = res.condition, notes = [];
    if (!res.bearing_check_ok) notes.push(`At ${fs.toFixed(0)} Hz the bearing check is weak: bearing impacts ring at 2-7 kHz. Sample at 4 kHz or faster (a piezo on a sound card works well).`);
    if (!rpm && a0.frConf < 0.5) notes.push("Running speed was hard to find. Enter the RPM for a more reliable result.");
    if (res.p_bearing >= 0.4 && res.p_bearing < bundle.bearing_threshold) notes.push("Some early signs of bearing impacts. Record again in a few days and compare.");
    if (cond === "bearing" && res.shaft_condition !== "healthy") notes.push(`Also showing signs of ${LABELS[res.shaft_condition].toLowerCase()}.`);
    const tones = an.map((a) => a.env.defect_hz).filter((v) => v);
    const tone = tones.length ? median(tones) : null;
    const out = {
      condition: cond, label: LABELS[cond], confidence: res.probabilities[cond], advice: ADVICE[cond],
      probabilities: res.probabilities, bearing_wear: res.p_bearing, shaft_condition: res.shaft_condition,
      speed_rpm: a0.fr * 60, speed_source: rpm ? "given" : "estimated", speed_confidence: a0.frConf,
      bearing_tone_hz: tone, bearing_tone_order: tone ? tone / a0.fr : null, envelope_band_hz: a0.env.band,
      windows: wins.length, features: feats, notes, analysis: a0,
    };
    if (opts.bearing && tone) {
      const orders = opts.bearing.outer ? opts.bearing : bearingOrders(opts.bearing.n_balls, opts.bearing.ball_d, opts.bearing.pitch_d, opts.bearing.angle_deg || 0);
      const race = matchRace(tone / a0.fr, orders);
      out.bearing_part = race;
      if (cond === "bearing" && race) out.label = `Bearing wear (${RACE_TEXT[race]})`;
    }
    if (opts.units === "g") {
      out.velocity_rms_mm_s = mean(wins.map((w) => velocityRms(w, fs)));
      out.iso10816_class1 = isoZone(out.velocity_rms_mm_s);
    }
    return out;
  }

  // ------------------------------------------------------------- flow ----
  class FlowMeter {
    constructor() { this.e0 = null; this.points = []; this.c = null; this.p = 3; this.band = [100, 4000]; }
    level(x, fs) { return flowLevel(x, fs, this.band[0], this.band[1]); }
    setZero(x, fs) { this.e0 = this.level(x, fs); this.fit(); }
    addPoint(q, x, fs) { this.points.push([q, this.level(x, fs)]); this.fit(); }
    fit() {
      if (this.e0 === null) return;
      const pts = this.points.filter(([q, e]) => q > 0 && e > this.e0).map(([q, e]) => [q, e - this.e0]);
      if (!pts.length) return;
      if (pts.length >= 2 && new Set(pts.map((p) => p[0])).size >= 2) {
        const lq = pts.map((p) => Math.log(p[0])), le = pts.map((p) => Math.log(p[1]));
        const mq = mean(lq), me = mean(le);
        let sxy = 0, sxx = 0; for (let i = 0; i < lq.length; i++) { sxy += (lq[i] - mq) * (le[i] - me); sxx += (lq[i] - mq) ** 2; }
        this.p = Math.min(Math.max(sxy / sxx, 1), 6);
        this.c = Math.exp(mean(le.map((v, i) => v - this.p * lq[i])));
      } else { const [q, d] = pts[0]; this.p = 3; this.c = d / q ** this.p; }
    }
    estimate(x, fs) {
      const e = this.level(x, fs), out = { level: e };
      if (this.e0 === null) { out.note = "Record a no-flow clip first."; return out; }
      out.above_zero_db = 10 * Math.log10(e / this.e0);
      out.flowing = out.above_zero_db > 1.5;
      if (this.c) { const d = Math.max(e - this.e0, 0); out.flow = d > 0 ? (d / this.c) ** (1 / this.p) : 0; out.exponent = this.p; }
      return out;
    }
  }

  // --------------------------------------------------------- baseline ----
  const PLAIN = {
    h1: "1x running-speed vibration", h2: "2x running speed", h3: "3x running speed", hhi: "high harmonics (4x-10x)",
    hsub: "half-order peaks", h05: "0.5x peak", nharm: "number of harmonics", r1: "share of energy at 1x",
    r2: "share of energy at 2x", kurt: "impulsiveness (kurtosis)", crest: "crest factor", hfk: "high-frequency impulsiveness",
    env_pk: "bearing-tone in envelope", env_sb: "1x sidebands in envelope", env_h2: "bearing-tone harmonic",
    env_1x: "1x in envelope", env_ord: "bearing-tone order", level_db: "overall vibration level",
  };
  function levelDb(x) { const m = mean(x); let s = 0; for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2; return 20 * Math.log10(Math.sqrt(s / x.length) + 1e-12); }
  function learnBaseline(x, fs, rpm, seconds = 2) {
    const n = Math.floor(seconds * fs), h = Math.floor(fs), rows = [];
    for (let i = 0; i + n <= x.length; i += h) { const seg = x.slice(i, i + n); rows.push([...rotatingFeatures(seg, fs, rpm).vector, levelDb(seg)]); }
    if (rows.length < 3) throw new Error("Need at least 4 s of normal running to learn a baseline.");
    const d = rows[0].length, mu = [], sd = [];
    for (let j = 0; j < d; j++) {
      const col = rows.map((r) => r[j]), m = mean(col);
      const s = Math.sqrt(mean(col.map((v) => (v - m) ** 2)));
      mu.push(m); sd.push(Math.max(s, (j < ROT_FEATURES.length ? 3 : 2) * 0.5));
    }
    return { names: [...ROT_FEATURES, "level_db"], mu, sd, rpm: rpm || null };
  }
  function scoreBaseline(b, x, fs) {
    const a = rotatingFeatures(x, fs, b.rpm), v = [...a.vector, levelDb(x)];
    const z = v.map((t, i) => (t - b.mu[i]) / b.sd[i]);
    const s = Math.sqrt(mean(z.map((t) => Math.min(t * t, 100))));
    const order = z.map((t, i) => [Math.abs(t), i]).sort((p, q) => q[0] - p[0]).slice(0, 3);
    const changes = order.filter(([t]) => t > 3).map(([, i]) => ({ feature: b.names[i], plain: PLAIN[b.names[i]], z: z[i], now: v[i], normal: b.mu[i] }));
    return { score: s, state: s < 2 ? "normal" : s < 4 ? "changed" : "alarm", changes };
  }

  // ---------------------------------------------------------- WAV/CSV ----
  function parseWav(buf) {
    const dv = new DataView(buf);
    const tag = (o) => String.fromCharCode(dv.getUint8(o), dv.getUint8(o + 1), dv.getUint8(o + 2), dv.getUint8(o + 3));
    if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAV file");
    let o = 12, fmt = null, data = null;
    while (o + 8 <= dv.byteLength) {
      const id = tag(o), sz = dv.getUint32(o + 4, true);
      if (id === "fmt ") fmt = { format: dv.getUint16(o + 8, true), ch: dv.getUint16(o + 10, true), fs: dv.getUint32(o + 12, true), bits: dv.getUint16(o + 22, true) };
      if (id === "data") data = [o + 8, Math.min(sz, dv.byteLength - o - 8)];
      o += 8 + sz + (sz & 1);
    }
    if (!fmt || !data) throw new Error("WAV is missing fmt or data");
    const bps = fmt.bits / 8, n = Math.floor(data[1] / (bps * fmt.ch)), x = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const p = data[0] + i * bps * fmt.ch;
      if (fmt.format === 3 && fmt.bits === 32) x[i] = dv.getFloat32(p, true);
      else if (fmt.bits === 16) x[i] = dv.getInt16(p, true) / 32768;
      else if (fmt.bits === 24) { let v = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16); if (v & 0x800000) v -= 0x1000000; x[i] = v / 8388608; }
      else if (fmt.bits === 32) x[i] = dv.getInt32(p, true) / 2147483648;
      else if (fmt.bits === 8) x[i] = (dv.getUint8(p) - 128) / 128;
      else throw new Error("unsupported WAV format");
    }
    return { x, fs: fmt.fs };
  }

  function parseCsv(text, fsGiven) {
    const rows = [];
    for (const line of text.split(/\r?\n/)) {
      const parts = line.split(/[,;\t ]+/).filter((s) => s.length);
      if (!parts.length) continue;
      const v = parts.map(Number);
      if (v.some((t) => !isFinite(t))) continue;
      rows.push(v);
    }
    if (!rows.length) throw new Error("no numbers in CSV");
    if (rows[0].length === 1) { if (!fsGiven) throw new Error("single-column CSV: enter the sample rate"); return { x: Float64Array.from(rows.map((r) => r[0])), fs: fsGiven }; }
    const t = rows.map((r) => r[0]);
    let mono = true; for (let i = 1; i < t.length; i++) if (!(t[i] > t[i - 1])) { mono = false; break; }
    let fs = fsGiven;
    if (mono && !fs) { const d = t.slice(1).map((v, i) => v - t[i]); const dt = median(d); fs = dt < 1 ? 1 / dt : 1000 / dt; }
    if (!fs) throw new Error("cannot infer sample rate; enter it");
    const cols = rows.map((r) => (mono ? r.slice(1) : r));
    let best = 0;
    if (cols[0].length >= 3) {
      let bestE = -1;
      for (let j = 0; j < cols[0].length; j++) {
        const c = cols.map((r) => r[j]), m = mean(c), e = c.reduce((s, v) => s + (v - m) ** 2, 0);
        if (e > bestE) { bestE = e; best = j; }
      }
    }
    return { x: Float64Array.from(cols.map((r) => r[best])), fs };
  }

  const api = { ROT_FEATURES, rotatingFeatures, estimateSpeed, spectrum, velocityRms, flowLevel, modelProba, classify,
    analyze, FlowMeter, learnBaseline, scoreBaseline, parseWav, parseCsv, bearingOrders, matchRace, LABELS, ADVICE, PLAIN };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Thrumscope = api;
})(typeof self !== "undefined" ? self : this);
