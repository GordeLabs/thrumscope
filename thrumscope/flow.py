"""Flow from pipe-wall vibration.

Turbulent flow shakes the pipe wall. The vibration energy in the turbulence
band grows roughly as a power of flow rate, on top of a constant background:

    E(Q) = E0 + c * Q**p          (p ~ 2.4..3.6 for energy, i.e. rms ~ Q^1.2..1.8)

E0 comes from a no-flow recording. One known flow fixes c (with p = 3);
two or more known flows also fit p. A cheap piezo's gain is unknown, but it
cancels out because everything is measured relative to the same sensor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .features import flow_level

DEFAULT_P = 3.0


@dataclass
class FlowMeter:
    e0: float | None = None
    points: list = field(default_factory=list)  # (Q, E)
    c: float | None = None
    p: float = DEFAULT_P
    band: tuple = (100.0, 4000.0)

    def level(self, x, fs) -> float:
        return flow_level(x, fs, *self.band)

    def set_zero(self, x, fs):
        self.e0 = self.level(x, fs)
        self._fit()

    def add_point(self, q: float, x, fs):
        self.points.append((float(q), self.level(x, fs)))
        self._fit()

    def _fit(self):
        if self.e0 is None:
            return
        pts = [(q, e - self.e0) for q, e in self.points if q > 0 and e > self.e0]
        if not pts:
            return
        if len(pts) >= 2 and len({q for q, _ in pts}) >= 2:
            lq = np.log([q for q, _ in pts])
            le = np.log([d for _, d in pts])
            p, lc = np.polyfit(lq, le, 1)
            self.p = float(min(max(p, 1.0), 6.0))
            self.c = float(math.exp(float(np.mean(le - self.p * lq))))
        else:
            q, d = pts[0]
            self.p = DEFAULT_P
            self.c = d / q ** self.p

    def index_db(self, e: float) -> float:
        """Vibration level above the no-flow background, dB."""
        return 10 * math.log10(e / self.e0) if self.e0 else float("nan")

    def estimate(self, x, fs) -> dict:
        e = self.level(x, fs)
        out = {"level": e}
        if self.e0 is None:
            out["note"] = "record a no-flow clip first (set_zero) to detect flow"
            return out
        idx = self.index_db(e)
        out["above_zero_db"] = idx
        out["flowing"] = bool(idx > 1.5)
        if self.c:
            d = max(e - self.e0, 0.0)
            out["flow"] = (d / self.c) ** (1.0 / self.p) if d > 0 else 0.0
            out["exponent"] = self.p
        return out
