"""One call from raw samples to a plain-English answer."""
from __future__ import annotations

import math

import numpy as np

from .features import rotating_features, velocity_rms_mm_s
from .model import Bundle

LABELS = {
    "healthy": "Looks healthy",
    "imbalance": "Imbalance",
    "misalignment": "Misalignment",
    "looseness": "Mechanical looseness",
    "bearing": "Bearing wear",
}

ADVICE = {
    "healthy": "No fault pattern stands out. Record a baseline now so later changes are easy to spot.",
    "imbalance": "Strong vibration at exactly once per revolution. Check for dirt build-up, a bent blade or a missing balance weight.",
    "misalignment": "Strong vibration at twice per revolution. Check the coupling and shaft alignment, and that the mounting feet sit flat.",
    "looseness": "Many harmonics and half-order peaks. Check mounting bolts, the base and bearing housings for play.",
    "bearing": "Repeating impacts at a non-integer multiple of running speed: the classic sign of a damaged bearing. Plan a replacement and keep an eye on the trend.",
}

RACE_TEXT = {
    "outer": "outer race", "inner": "inner race", "ball": "rolling element (ball)", "cage": "cage",
}

# ISO 10816-1, class I (small machines, < 15 kW), velocity RMS mm/s 10-1000 Hz
ISO_ZONES = [(0.71, "A", "good"), (1.8, "B", "acceptable"), (4.5, "C", "unsatisfactory"), (1e9, "D", "unacceptable")]

_bundle = None


def bundle() -> Bundle:
    global _bundle
    if _bundle is None:
        _bundle = Bundle.load()
    return _bundle


def iso_zone(v: float) -> dict:
    for lim, z, txt in ISO_ZONES:
        if v < lim:
            return {"zone": z, "meaning": txt}
    return {"zone": "D", "meaning": "unacceptable"}


def bearing_orders(n_balls: int, ball_d: float, pitch_d: float, angle_deg: float = 0.0) -> dict:
    """Defect frequencies as multiples of shaft speed (standard formulas)."""
    r = ball_d / pitch_d * math.cos(math.radians(angle_deg))
    return {
        "outer": n_balls / 2 * (1 - r),
        "inner": n_balls / 2 * (1 + r),
        "ball": pitch_d / (2 * ball_d) * (1 - r * r) * 2,  # 2x BSF: a ball spot hits both races
        "cage": 0.5 * (1 - r),
    }


def match_race(order: float, orders: dict, tol: float = 0.03) -> str | None:
    best, err = None, tol
    for name, o in orders.items():
        for h in (1, 2):
            e = abs(order - h * o) / (h * o)
            if e < err:
                best, err = name, e
    return best


def _windows(x, fs, sec=2.0, max_n=5):
    x = np.asarray(x, float)
    n = int(sec * fs)
    if len(x) < 1.5 * n:
        return [x]
    return [x[i * n:(i + 1) * n] for i in range(min(max_n, len(x) // n))]


def analyze(x, fs: float, rpm: float | None = None, units: str = "arb", bearing: dict | None = None) -> dict:
    """Diagnose a rotating machine from a clip (2-10 s; longer clips are split into 2-s windows).

    units: 'g' for a calibrated accelerometer (adds ISO 10816 severity).
    bearing: optional {'outer': o, 'inner': o, ...} defect orders, or
             {'n_balls', 'ball_d', 'pitch_d', 'angle_deg'} geometry, to name the damaged part.
    """
    b = bundle()
    wins = _windows(x, fs)
    analyses = [rotating_features(w, fs, rpm) for w in wins]
    if rpm is None and len(analyses) > 1:  # use the median speed for every window
        fr = float(np.median([a.fr for a in analyses]))
        analyses = [rotating_features(w, fs, fr * 60) for w in wins]
    feats = {k: float(np.mean([a.features[k] for a in analyses])) for k in analyses[0].features}
    a0 = analyses[0]
    res = b.classify(feats, fs)
    cond = res["condition"]
    notes = []
    if not res["bearing_check_ok"]:
        notes.append(f"At {fs:.0f} Hz the bearing check is weak: bearing impacts ring at 2-7 kHz. Sample at 4 kHz or faster (a piezo on a sound card works well).")
    if rpm is None and a0.fr_conf < 0.5:
        notes.append("Running speed was hard to find. Enter the RPM for a more reliable result.")
    if 0.4 <= res["p_bearing"] < b.threshold:
        notes.append("Some early signs of bearing impacts. Record again in a few days and compare.")
    if cond == "bearing" and res["shaft_condition"] != "healthy":
        notes.append(f"Also showing signs of {LABELS[res['shaft_condition']].lower()}.")
    tones = [a.env.get("defect_hz", 0) for a in analyses if a.env.get("defect_hz")]
    tone = float(np.median(tones)) if tones else None
    fr = a0.fr
    out = {
        "condition": cond,
        "label": LABELS[cond],
        "confidence": res["probabilities"][cond],
        "advice": ADVICE[cond],
        "probabilities": res["probabilities"],
        "bearing_wear": res["p_bearing"],
        "shaft_condition": res["shaft_condition"],
        "speed_rpm": fr * 60.0,
        "speed_source": "given" if rpm else "estimated",
        "speed_confidence": a0.fr_conf,
        "bearing_tone_hz": tone,
        "bearing_tone_order": tone / fr if tone else None,
        "envelope_band_hz": list(a0.env["band"]),
        "windows": len(wins),
        "features": feats,
        "notes": notes,
    }
    if bearing and tone:
        orders = bearing if "outer" in bearing else bearing_orders(**bearing)
        race = match_race(tone / fr, orders)
        out["bearing_part"] = race
        if cond == "bearing" and race:
            out["label"] = f"Bearing wear ({RACE_TEXT[race]})"
    if units == "g":
        v = float(np.mean([velocity_rms_mm_s(w, fs) for w in wins]))
        out["velocity_rms_mm_s"] = v
        out["iso10816_class1"] = iso_zone(v)
    return out
