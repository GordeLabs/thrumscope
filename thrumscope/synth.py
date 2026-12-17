"""Physics-based vibration simulator used to build the Thrumscope dataset.

Signals are generated at a high internal rate (25.6 kHz), passed through a
sensor model (MEMS accelerometer with its anti-alias filter, or a piezo disc
with unknown gain, AC coupling and its own resonance), then resampled to the
sensor's rate and quantised like a real ADC.

Fault models follow standard vibration-analysis practice:
- imbalance: raised 1x, phase-locked to the shaft
- misalignment: strong 2x (and 3x) relative to 1x
- looseness: truncated/rectified response -> many harmonics + half orders
- bearing outer race: resonance ringing at BPFO with ~1% slip
- bearing inner race: ringing at BPFI, amplitude-modulated at 1x (load zone)
- pipe flow: turbulence noise exciting pipe modes, rms ~ Q^p (p 1.2..1.8)
"""
from __future__ import annotations

import numpy as np

FS_INT = 25600.0

SENSORS = {
    # name: (fs, bandwidth Hz, noise g rms, lsb g or None, units)
    "adxl345": (3200.0, 1600.0, 0.0012, 0.0039, "g"),
    "mpu6050": (1000.0, 260.0, 0.0025, 1.0 / 16384, "g"),
    "lis3dh": (5376.0, 2688.0, 0.0020, 0.001, "g"),
    "piezo_adc": (8000.0, 3500.0, 0.0, None, "arb"),     # ESP32 ADC, 12 bit
    "piezo_soundcard": (16000.0, 7000.0, 0.0, None, "arb"),  # USB sound card
}

ROT_CLASSES = ["healthy", "imbalance", "misalignment", "looseness", "bearing_outer", "bearing_inner"]


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _resonant_noise(rng, n, fs, modes, level):
    """White noise shaped by a few structural resonances (FFT domain)."""
    N = 1
    while N < n:
        N *= 2
    W = rng.standard_normal(N // 2 + 1) + 1j * rng.standard_normal(N // 2 + 1)
    f = np.fft.rfftfreq(N, 1 / fs)
    H = np.full(len(f), 0.15)
    for fc, q in modes:
        H += 1.0 / np.sqrt(1 + (q * (f / fc - fc / np.maximum(f, 1e-3))) ** 2)
    H[f < 5] = 0
    y = np.fft.irfft(W * H, N)[:n]
    return y / (np.std(y) + 1e-12) * level


def _ringing(rng, n, fs, times, amps, f_res, zeta):
    """Sum of decaying sinusoids (impacts) placed at given times."""
    L = int(min(0.02, 8.0 / (zeta * 2 * np.pi * f_res)) * fs)
    t = np.arange(L) / fs
    kernel = np.exp(-zeta * 2 * np.pi * f_res * t) * np.sin(2 * np.pi * f_res * t)
    y = np.zeros(n + L)
    for ti, a in zip(times, amps):
        i = int(ti * fs)
        if 0 <= i < n:
            y[i:i + L] += a * kernel
    return y[:n]


def _impact_times(rng, rate, dur, slip=0.01):
    times, t = [], rng.uniform(0, 1.0 / rate)
    while t < dur:
        times.append(t)
        t += (1.0 / rate) * (1 + rng.normal(0, slip))
    return np.array(times)


def machine(rng, kind=None):
    kind = kind or rng.choice(["fan", "motor", "pump"])
    if kind == "fan":
        fr = rng.uniform(8, 25)
        extra = {"blades": int(rng.integers(3, 8))}
    elif kind == "motor":
        line = rng.choice([50.0, 60.0])
        poles = rng.choice([2, 4])
        fr = line / (poles / 2) * rng.uniform(0.96, 0.995)
        extra = {"line": line}
    else:
        fr = rng.uniform(24, 50)
        extra = {"vanes": int(rng.integers(5, 9))}
    n_balls = int(rng.integers(7, 14))
    dD = rng.uniform(0.15, 0.3)
    return {
        "kind": kind, "fr": fr, **extra,
        "bpfo": n_balls / 2 * fr * (1 - dD), "bpfi": n_balls / 2 * fr * (1 + dD),
        "modes": [(_logu(rng, 80, 9000), rng.uniform(5, 25)) for _ in range(int(rng.integers(2, 7)))],
        "f_res": rng.uniform(1800, 7000), "zeta": rng.uniform(0.03, 0.08),
    }


def rotating_signal(rng, cond: str, m: dict, dur: float, severity: float):
    n = int(dur * FS_INT)
    t = np.arange(n) / FS_INT
    fr = m["fr"]
    # slow speed wander +-0.2 %
    inst = fr * (1 + 0.002 * np.sin(2 * np.pi * rng.uniform(0.05, 0.3) * t + rng.uniform(0, 6.3)))
    ph = 2 * np.pi * np.cumsum(inst) / FS_INT
    a1 = _logu(rng, 0.001, 0.04)
    bb = _logu(rng, 0.003, 0.3)  # broadband structural level
    amps = {1: a1, 2: a1 * rng.uniform(0.1, 1.0), 3: a1 * rng.uniform(0.05, 0.5)}
    for k in range(4, 11):  # real machines show a comb of small harmonics
        amps[k] = a1 * rng.uniform(0.0, 0.3) * (rng.random() < 0.7)
    y = np.zeros(n)
    s = severity
    if cond == "imbalance":
        amps[1] = a1 * (1.5 + s * rng.uniform(3, 10))
    elif cond == "misalignment":
        amps[1] = a1 * rng.uniform(1, 2)
        amps[2] = amps[1] * (1.2 + s * rng.uniform(1.0, 3.0))
        amps[3] = amps[1] * (0.3 + s * rng.uniform(0.2, 1.0))
    elif cond == "looseness":
        c = rng.uniform(-0.3, 0.4)
        rect = np.maximum(np.sin(ph + rng.uniform(0, 6.3)) + c, 0)
        rect -= rect.mean()
        y += rect / (np.std(rect) + 1e-12) * a1 * (1 + s * rng.uniform(2, 6))
        for k in (0.5, 1.5, 2.5, 3.5):
            y += a1 * s * rng.uniform(0.1, 0.6) * np.sin(k * ph + rng.uniform(0, 6.3))
    for k, a in amps.items():
        y += a * np.sin(k * ph + rng.uniform(0, 6.3))
    # unrelated tones from nearby machinery
    for _ in range(int(rng.integers(0, 4))):
        y += _logu(rng, 0.001, 0.02) * np.sin(2 * np.pi * rng.uniform(5, 800) * t + rng.uniform(0, 6.3))
    # machine-specific tones
    if m["kind"] == "fan":
        y += rng.uniform(0.003, 0.03) * np.sin(m["blades"] * ph)
    elif m["kind"] == "motor":
        y += rng.uniform(0.002, 0.02) * np.sin(2 * np.pi * 2 * m["line"] * t + rng.uniform(0, 6.3))
    else:
        y += rng.uniform(0.003, 0.03) * np.sin(m["vanes"] * ph)
    # broadband structural response
    y += _resonant_noise(rng, n, FS_INT, m["modes"], bb)
    # random knocks (not periodic): real backgrounds are never perfectly
    # Gaussian, so impulsiveness alone must not mean "bearing"
    rate = _logu(rng, 2.0, 150.0)
    knocks = np.sort(rng.uniform(0, dur, rng.poisson(rate * dur)))
    if len(knocks):
        y += _ringing(rng, n, FS_INT, knocks, bb * _logu(rng, 0.3, 4.0) * rng.uniform(0.3, 1.0, len(knocks)),
                      _logu(rng, 800, 8000), rng.uniform(0.03, 0.1))
    # bearings
    if cond in ("bearing_outer", "bearing_inner"):
        rate = m["bpfo"] if cond == "bearing_outer" else m["bpfi"]
        times = _impact_times(rng, rate, dur, slip=rng.uniform(0.005, 0.02))
        # impact size relative to the background: early faults hide in it
        amp = bb * _logu(rng, 2.0, 20.0) * (0.3 + s) * np.ones(len(times))
        # load-zone modulation: the inner race carries the defect around with
        # the shaft (strong 1x); outer-race faults see only runout (weak 1x)
        mod = rng.uniform(0.4, 1.0) if cond == "bearing_inner" else rng.uniform(0.0, 0.4)
        amp *= np.maximum(1 + mod * np.cos(2 * np.pi * fr * times + rng.uniform(0, 6.3)), 0)
        amp *= rng.uniform(0.7, 1.3, len(times))
        y += _ringing(rng, n, FS_INT, times, amp, m["f_res"], m["zeta"])
    return y


def pipe_signal(rng, inst: dict, q: float, dur: float):
    n = int(dur * FS_INT)
    t = np.arange(n) / FS_INT
    turb = inst["k"] * (q ** inst["p"]) * rng.uniform(0.9, 1.1)
    y = _resonant_noise(rng, n, FS_INT, inst["modes"], turb) if q > 0 else np.zeros(n)
    # ambient: mains hum + building background, independent of flow
    for h in (1, 2, 3):
        y += inst["hum"] / h * np.sin(2 * np.pi * h * inst["line"] * t + rng.uniform(0, 6.3))
    y += _resonant_noise(rng, n, FS_INT, [(rng.uniform(30, 120), 3)], inst["amb"])
    return y


def pipe_installation(rng):
    return {
        "k": rng.uniform(0.002, 0.006), "p": rng.uniform(1.2, 1.8),
        "modes": [(rng.uniform(200, 3500), rng.uniform(4, 15)) for _ in range(int(rng.integers(3, 7)))],
        "hum": rng.uniform(0.0005, 0.003), "line": rng.choice([50.0, 60.0]),
        "amb": rng.uniform(0.0005, 0.002), "qmax": float(rng.choice([10, 20, 40])),
    }


def piezo_mount(rng):
    return {"fres": rng.uniform(2500, 6000), "q": rng.uniform(2, 6), "gain": 10 ** rng.uniform(-0.5, 1.0)}


def through_sensor(rng, y, sensor: str, mount: dict | None = None):
    """Apply the sensor model and resample from the internal rate.

    mount fixes the piezo's gain and resonance (one physical installation);
    by default they are drawn at random.
    """
    fs, bw, noise, lsb, units = SENSORS[sensor]
    N = 1
    while N < len(y):
        N *= 2
    Y = np.fft.rfft(y, N)
    f = np.fft.rfftfreq(N, 1 / FS_INT)
    H = 1.0 / np.sqrt(1 + (f / bw) ** 8)  # 4th-order anti-alias
    gain = 1.0
    if units == "arb":
        # piezo: AC coupled (~15 Hz), mounting resonance boost, unknown gain
        fc = 15.0
        H = H * (f / fc) / np.sqrt(1 + (f / fc) ** 2)
        mount = mount or piezo_mount(rng)
        fres, q = mount["fres"], mount["q"]
        H = H * (1 + 1.5 / np.sqrt(1 + (q * (f / fres - fres / np.maximum(f, 1e-3))) ** 2))
        gain = mount["gain"]  # unknown coupling/amp gain
    z = np.fft.irfft(Y * H, N)[:len(y)] * gain
    # resample to sensor rate by linear interpolation of the band-limited signal
    tn = np.arange(0, len(y) / FS_INT, 1 / fs)
    z = np.interp(tn, np.arange(len(y)) / FS_INT, z)
    if units == "arb":
        z += rng.normal(0, 0.0004 * gain, len(z)) + rng.normal(0, 1, len(z)) * 0.0002
        full = 0.8 * gain  # ADC range
        z = np.round(np.clip(z, -full, full) / (2 * full / 4096)) * (2 * full / 4096)
    else:
        z += rng.normal(0, noise, len(z))
        z = np.round(np.clip(z, -2, 2) / lsb) * lsb
    return z, fs, units
