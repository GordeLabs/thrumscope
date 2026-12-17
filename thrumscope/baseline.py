"""Learn what 'normal' looks like for one machine, then flag change.

Absolute thresholds don't work with a $1 piezo whose gain you don't know.
Comparing a machine with its own healthy self does: record a minute of
normal running, and every later clip is scored against it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from .features import ROT_FEATURES, rotating_features

PLAIN = {
    "h1": "1x running-speed vibration", "h2": "2x running speed", "h3": "3x running speed",
    "hhi": "high harmonics (4x-10x)", "hsub": "half-order peaks", "h05": "0.5x peak",
    "nharm": "number of harmonics", "r1": "share of energy at 1x", "r2": "share of energy at 2x",
    "kurt": "impulsiveness (kurtosis)", "crest": "crest factor", "hfk": "high-frequency impulsiveness",
    "env_pk": "bearing-tone in envelope", "env_sb": "1x sidebands in envelope",
    "env_h2": "bearing-tone harmonic", "env_1x": "1x in envelope", "env_ord": "bearing-tone order",
    "level_db": "overall vibration level",
}


def windows(x, fs, seconds=2.0, hop=1.0):
    n = int(seconds * fs)
    h = int(hop * fs)
    for i in range(0, max(len(x) - n, 0) + 1, h):
        yield x[i:i + n]


def level_db(x) -> float:
    x = np.asarray(x, float)
    x = x - x.mean()
    return 20 * math.log10(math.sqrt(float(np.mean(x * x))) + 1e-12)


@dataclass
class Baseline:
    names: list
    mu: list
    sd: list
    rpm: float | None = None

    @classmethod
    def learn(cls, x, fs, rpm=None, seconds=2.0) -> "Baseline":
        rows = []
        for seg in windows(np.asarray(x, float), fs, seconds):
            a = rotating_features(seg, fs, rpm)
            rows.append(a.vector + [level_db(seg)])
        if len(rows) < 3:
            raise ValueError("need at least 4 s of normal running to learn a baseline")
        R = np.array(rows)
        # floor the spread so one quiet recording doesn't make everything an alarm
        floors = np.array([3.0] * len(ROT_FEATURES) + [2.0])
        return cls(ROT_FEATURES + ["level_db"], R.mean(0).tolist(),
                   np.maximum(R.std(0), floors * 0.5).tolist(), rpm)

    def score(self, x, fs) -> dict:
        a = rotating_features(x, fs, self.rpm)
        v = np.array(a.vector + [level_db(x)])
        z = (v - np.array(self.mu)) / np.array(self.sd)
        s = float(math.sqrt(float(np.mean(np.minimum(z * z, 100.0)))))
        order = np.argsort(-np.abs(z))[:3]
        changes = [
            {"feature": self.names[i], "plain": PLAIN.get(self.names[i], self.names[i]),
             "z": float(z[i]), "now": float(v[i]), "normal": float(self.mu[i])}
            for i in order if abs(z[i]) > 3
        ]
        state = "normal" if s < 2.0 else "changed" if s < 4.0 else "alarm"
        return {"score": s, "state": state, "changes": changes}

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, s: str) -> "Baseline":
        return cls(**json.loads(s))
