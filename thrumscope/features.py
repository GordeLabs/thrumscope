"""Feature extraction: the heart of Thrumscope.

Every number here is mirrored, line for line, in web/thrumscope.js so the
browser demo and the Python toolkit agree. If you change one, change both and
run tests/test_parity.py.

Design rules
- Features are *relative* (dB above a local floor, energy ratios, kurtosis),
  so a piezo disc with unknown gain and a calibrated accelerometer give the
  same numbers for the same machine.
- Only numpy. Zero-padded power-of-two FFTs so JS can match exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12
MAX_SAMPLES = 131072  # longer input is truncated (keeps the JS demo fast)

ROT_FEATURES = [
    "h05", "h1", "h2", "h3", "hhi", "hsub", "nharm",
    "r1", "r2", "kurt", "crest", "hfk",
    "env_pk", "env_sb", "env_h2", "env_1x", "env_ord",
]


def nextpow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def hann(n: int) -> np.ndarray:
    if n < 2:
        return np.ones(n)
    i = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * i / (n - 1))


def prep(x, fs: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()[:MAX_SAMPLES]
    if len(x) < 256:
        raise ValueError("need at least 256 samples")
    if fs < 200:
        raise ValueError("sample rate must be at least 200 Hz")
    return x - x.mean()


@dataclass
class Spectrum:
    A: np.ndarray      # single-sided amplitude spectrum (input units, peak)
    L: np.ndarray      # 20*log10(A)
    df: float
    N: int             # FFT length
    n: int             # samples used
    sw: float          # sum of window
    sw2: float         # sum of window squared
    X2: np.ndarray     # |X|^2 (for band energies)


def spectrum(x: np.ndarray, fs: float) -> Spectrum:
    n = len(x)
    w = hann(n)
    N = nextpow2(n) * 2
    X = np.fft.rfft(x * w, N)
    X2 = X.real ** 2 + X.imag ** 2
    A = np.sqrt(X2) * 2.0 / w.sum()
    return Spectrum(A=A, L=20 * np.log10(A + EPS), df=fs / N, N=N, n=n,
                    sw=float(w.sum()), sw2=float((w * w).sum()), X2=X2)


def movavg(v: np.ndarray, half: int) -> np.ndarray:
    """Centred moving average with a window of 2*half+1 (edges shrink)."""
    half = max(1, int(half))
    c = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(len(v))
    lo = np.maximum(idx - half, 0)
    hi = np.minimum(idx + half + 1, len(v))
    return (c[hi] - c[lo]) / (hi - lo)


def rnd(v: float) -> int:
    """Round half up (matches JavaScript Math.round)."""
    return int(math.floor(v + 0.5))


def _bin(f: float, df: float) -> int:
    return rnd(f / df)


def peak_in(v: np.ndarray, f: float, tol_hz: float, df: float) -> tuple[float, int]:
    lo = max(_bin(f - tol_hz, df), 0)
    hi = min(_bin(f + tol_hz, df), len(v) - 1)
    if hi < lo:
        return -1e9, lo
    seg = v[lo:hi + 1]
    k = int(np.argmax(seg))
    return float(seg[k]), lo + k


def median_in(v: np.ndarray, f_lo: float, f_hi: float, df: float) -> float:
    lo = max(_bin(f_lo, df), 1)
    hi = min(_bin(f_hi, df), len(v) - 1)
    if hi < lo:
        return float(v[min(lo, len(v) - 1)])
    s = np.sort(v[lo:hi + 1])
    return float(s[(len(s) - 1) // 2])


def harmonic_db(sp: Spectrum, f: float, fr: float) -> float:
    """dB that the peak near f stands above the local median floor."""
    if f + 0.45 * fr >= sp.df * (len(sp.L) - 1) or f < 2 * sp.df:
        return 0.0
    tol = max(0.015 * f, 2 * sp.df)
    pk, _ = peak_in(sp.L, f, tol, sp.df)
    fl = median_in(sp.L, f - 0.45 * fr, f + 0.45 * fr, sp.df)
    return float(min(max(pk - fl, 0.0), 80.0))


# ---------------------------------------------------------------- speed ----

def estimate_speed(sp: Spectrum, fs: float, fmin: float = 4.0, fmax: float = 120.0) -> tuple[float, float]:
    """Return (shaft frequency Hz, confidence 0..1) from harmonic structure."""
    fmax = min(fmax, fs / 10.0)
    half = max(2, rnd(2.0 / sp.df))
    S = np.maximum(sp.L - movavg(sp.L, half), 0.0)
    weights = (1.0, 0.7, 0.5, 0.4)
    best, best_f = -1.0, fmin
    scores = []
    f = fmin
    while f <= fmax:
        s1, _ = peak_in(S, f, max(0.01 * f, sp.df), sp.df)
        sc = 0.0
        for k, wk in enumerate(weights, start=1):
            v, _ = peak_in(S, k * f, max(0.01 * k * f, sp.df), sp.df)
            sc += wk * min(v, 40.0)
        if s1 < 3.0:
            sc *= 0.5
        scores.append(sc)
        if sc > best:
            best, best_f = sc, f
        f *= 1.002
    # half-order guard: if only even multiples of best_f are strong, the
    # shaft is really at 2*best_f (looseness makes 0.5x peaks)
    def s_at(f):
        v, _ = peak_in(S, f, max(0.01 * f, sp.df), sp.df)
        return min(v, 40.0)
    if 2 * best_f <= fmax:
        odd = (s_at(best_f) + s_at(3 * best_f)) / 2.0
        even = (s_at(2 * best_f) + s_at(4 * best_f)) / 2.0
        if even - odd > 8.0:
            best_f *= 2.0
    # refine: maximise summed linear amplitude at 1x..3x
    best_r, fr = -1.0, best_f
    g = best_f * 0.985
    while g <= best_f * 1.015:
        tot = 0.0
        for k in (1, 2, 3):
            b = _bin(k * g, sp.df)
            if b < len(sp.A):
                tot += sp.A[b] / k
        if tot > best_r:
            best_r, fr = tot, g
        g *= 1.0002
    arr = np.sort(np.asarray(scores))
    med = arr[len(arr) // 2] if len(arr) else 0.0
    conf = float(min(max((best - med) / 40.0, 0.0), 1.0))
    return float(fr), conf


# ------------------------------------------------------------- helpers ----

def kurtosis(x: np.ndarray) -> float:
    x = x - x.mean()
    m2 = float(np.mean(x * x))
    if m2 <= EPS:
        return 0.0
    return float(np.mean(x ** 4) / (m2 * m2) - 3.0)


def slog(v: float) -> float:
    return float(math.copysign(math.log1p(abs(v)), v))


def band_energy(sp: Spectrum, f_lo: float, f_hi: float) -> float:
    lo = max(_bin(f_lo, sp.df), 1)
    hi = min(_bin(f_hi, sp.df), len(sp.X2) - 1)
    if hi < lo:
        return EPS
    return float(sp.X2[lo:hi + 1].sum()) + EPS


def analytic_band(x: np.ndarray, fs: float, f_lo: float, f_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass by FFT mask; returns (real band signal, envelope)."""
    n = len(x)
    M = nextpow2(n)
    X = np.fft.fft(x, M)
    f = np.arange(M) * fs / M
    H = np.zeros(M)
    keep = (f >= f_lo) & (f <= f_hi)
    H[keep] = 2.0  # positive freqs only, doubled -> analytic signal
    z = np.fft.ifft(X * H)[:n]
    return z.real, np.abs(z)


def choose_band(x: np.ndarray, fs: float, fr: float) -> tuple[float, float, float]:
    """Pick the impulsive band (max kurtosis) for envelope analysis."""
    top = 0.45 * fs
    floor = max(10.0 * fr, 0.1 * fs)
    cands = []
    lo = 250.0
    while lo < top:
        hi = min(lo * 2.0, top)
        if lo >= floor and hi - lo >= 150.0:
            cands.append((lo, hi))
        lo *= 2.0
    if not cands:
        cands = [(0.25 * fs, top)]
    best = (-1e9, cands[0][0], cands[0][1])
    for lo, hi in cands:
        xb, _ = analytic_band(x, fs, lo, hi)
        k = kurtosis(xb)
        if k > best[0]:
            best = (k, lo, hi)
    return best[1], best[2], best[0]


def envelope_features(x: np.ndarray, fs: float, fr: float) -> dict:
    lo, hi, k = choose_band(x, fs, fr)
    _, env = analytic_band(x, fs, lo, hi)
    env = env - env.mean()
    es = spectrum(env, fs)
    half = max(2, rnd(0.3 * fr / es.df))
    S = np.maximum(es.L - movavg(es.L, half), 0.0)
    best, fd = 0.0, 0.0
    b0 = max(_bin(2.0 * fr, es.df), 1)
    b1 = min(_bin(12.0 * fr, es.df), len(S) - 1)
    for b in range(b0, b1 + 1):
        order = b * es.df / fr
        if abs(order - round(order)) < 0.1:
            continue
        if S[b] > best:
            best, fd = float(S[b]), b * es.df

    def at(f):
        if f <= 0 or f >= es.df * (len(S) - 1):
            return 0.0
        v, _ = peak_in(S, f, max(0.015 * f, 2 * es.df), es.df)
        return float(v)

    # if the strongest tone is the 2nd harmonic of a defect tone, use the fundamental
    if fd > 0 and fd / 2 >= 2.0 * fr:
        half_v = at(fd / 2)
        o = fd / 2 / fr
        if half_v > 6.0 and half_v > 0.6 * best and abs(o - round(o)) >= 0.1:
            fd = fd / 2
            best = max(best, half_v)

    if fd > 0:
        sb = 0.5 * (at(fd - fr) + at(fd + fr))
        h2 = at(2 * fd)
        order = fd / fr
    else:
        sb = h2 = order = 0.0
    return {
        "band": (lo, hi), "hfk": slog(k),
        "env_pk": best, "env_sb": sb, "env_h2": h2,
        "env_1x": at(fr), "env_ord": order * min(best / 10.0, 1.0),
        "defect_hz": fd, "env_spectrum": es, "env_prom": S,
    }


# -------------------------------------------------------------- public ----

@dataclass
class Analysis:
    fs: float
    fr: float
    fr_conf: float
    features: dict
    vector: list
    spectrum: Spectrum
    env: dict = field(repr=False, default_factory=dict)
    x: np.ndarray = field(repr=False, default=None)


def rotating_features(x, fs: float, rpm: float | None = None) -> Analysis:
    x = prep(x, fs)
    sp = spectrum(x, fs)
    if rpm:
        fr, conf = rpm / 60.0, 1.0
    else:
        fr, conf = estimate_speed(sp, fs)
    h = {k: harmonic_db(sp, k * fr, fr) for k in (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10)}
    hi_list = [h[k] for k in (4, 5, 6, 7, 8, 9, 10)]
    tot = band_energy(sp, 0.3 * fr, min(fs / 2.0, 1000.0))
    tol = max(0.015 * fr, 2 * sp.df)
    e1 = band_energy(sp, fr - tol, fr + tol)
    e2 = band_energy(sp, 2 * fr - 2 * tol, 2 * fr + 2 * tol)
    env = envelope_features(x, fs, fr)
    rms = math.sqrt(float(np.mean(x * x))) + EPS
    f = {
        "h05": h[0.5], "h1": h[1], "h2": h[2], "h3": h[3],
        "hhi": float(np.mean(hi_list)),
        "hsub": 0.5 * (h[1.5] + h[2.5]),
        "nharm": float(sum(1 for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10) if h[k] > 8.0)),
        "r1": 10 * math.log10(e1 / tot), "r2": 10 * math.log10(e2 / tot),
        "kurt": slog(kurtosis(x)),
        "crest": 20 * math.log10(float(np.max(np.abs(x))) / rms),
        "hfk": env["hfk"],
        "env_pk": env["env_pk"], "env_sb": env["env_sb"], "env_h2": env["env_h2"],
        "env_1x": env["env_1x"], "env_ord": env["env_ord"],
    }
    return Analysis(fs=fs, fr=fr, fr_conf=conf, features=f,
                    vector=[f[k] for k in ROT_FEATURES], spectrum=sp, env=env, x=x)


def velocity_rms_mm_s(x, fs: float, f_lo: float = 10.0, f_hi: float = 1000.0) -> float:
    """Velocity RMS (mm/s) in f_lo..f_hi for a signal in g. ISO 10816/20816 metric."""
    x = prep(x, fs)
    sp = spectrum(x, fs)
    f_hi = min(f_hi, fs / 2.0 * 0.95)
    lo = max(_bin(f_lo, sp.df), 1)
    hi = min(_bin(f_hi, sp.df), len(sp.X2) - 1)
    f = np.arange(lo, hi + 1) * sp.df
    vel2 = sp.X2[lo:hi + 1] * (9.80665 * 1000.0 / (2 * np.pi * f)) ** 2
    ms = 2.0 * vel2.sum() / (sp.N * sp.sw2)
    return float(math.sqrt(ms))


def flow_level(x, fs: float, f_lo: float = 100.0, f_hi: float = 4000.0) -> float:
    """Mean-square vibration energy in the turbulence band (input units^2)."""
    x = prep(x, fs)
    sp = spectrum(x, fs)
    f_hi = min(f_hi, 0.45 * fs)
    lo = max(_bin(f_lo, sp.df), 1)
    hi = min(_bin(f_hi, sp.df), len(sp.X2) - 1)
    return float(2.0 * sp.X2[lo:hi + 1].sum() / (sp.N * sp.sw2)) + EPS
