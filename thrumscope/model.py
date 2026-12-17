"""A tiny, portable classifier: standardise -> one hidden layer (tanh) -> softmax.

Weights are stored as plain JSON so the browser demo runs the very same model.
Training uses full-batch Adam in numpy; no ML framework needed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("model.json")


class Model:
    def __init__(self, d: dict):
        self.d = d
        self.classes = d["classes"]
        self.features = d["features"]
        self.mu = np.array(d["mu"])
        self.sd = np.array(d["sd"])
        self.W1 = np.array(d["W1"])
        self.b1 = np.array(d["b1"])
        self.W2 = np.array(d["W2"])
        self.b2 = np.array(d["b2"])

    def proba_from(self, feats: dict) -> np.ndarray:
        return self.proba([[feats[k] for k in self.features]])[0]

    def proba(self, X) -> np.ndarray:
        X = (np.atleast_2d(np.asarray(X, dtype=float)) - self.mu) / self.sd
        H = np.tanh(X @ self.W1 + self.b1) if self.W1.size else X
        Z = H @ self.W2 + self.b2
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X) -> list[str]:
        return [self.classes[i] for i in self.proba(X).argmax(axis=1)]


def train(X, y, classes, features, hidden=16, l2=1e-3, epochs=3000, lr=0.01, seed=0) -> Model:
    X = np.asarray(X, dtype=float)
    yi = np.array([classes.index(v) for v in y])
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xs = (X - mu) / sd
    rng = np.random.default_rng(seed)
    n, d = Xs.shape
    k = len(classes)
    Y = np.eye(k)[yi]
    # class-balanced weights
    cw = n / (k * np.bincount(yi, minlength=k).clip(1))
    sw = cw[yi][:, None]
    lin = hidden == 0  # plain softmax regression
    params = {
        "W1": np.zeros((0, 0)) if lin else rng.normal(0, 1 / math.sqrt(d), (d, hidden)),
        "b1": np.zeros(0 if lin else hidden),
        "W2": rng.normal(0, 1 / math.sqrt(d if lin else hidden), (d if lin else hidden, k)),
        "b2": np.zeros(k),
    }
    m = {p: np.zeros_like(v) for p, v in params.items()}
    v = {p: np.zeros_like(v) for p, v in params.items()}
    b1_, b2_ = 0.9, 0.999
    for t in range(1, epochs + 1):
        H = Xs if lin else np.tanh(Xs @ params["W1"] + params["b1"])
        Z = H @ params["W2"] + params["b2"]
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * sw / n
        g = {
            "W2": H.T @ G + l2 * params["W2"], "b2": G.sum(axis=0),
        }
        if lin:
            g["W1"], g["b1"] = params["W1"], params["b1"]
        else:
            GH = (G @ params["W2"].T) * (1 - H * H)
            g["W1"] = Xs.T @ GH + l2 * params["W1"]
            g["b1"] = GH.sum(axis=0)
        for p in params:
            m[p] = b1_ * m[p] + (1 - b1_) * g[p]
            v[p] = b2_ * v[p] + (1 - b2_) * g[p] ** 2
            mh = m[p] / (1 - b1_ ** t)
            vh = v[p] / (1 - b2_ ** t)
            params[p] -= lr * mh / (np.sqrt(vh) + 1e-8)
    d = {
        "classes": list(classes), "features": list(features),
        "mu": mu.tolist(), "sd": sd.tolist(),
        **{p: np.round(params[p], 6).tolist() for p in params},
    }
    return Model(d)


class Bundle:
    """Two-stage diagnosis: a bearing detector and a shaft-condition classifier."""

    def __init__(self, d: dict):
        self.d = d
        self.bearing = Model(d["bearing"])
        self.shaft = Model(d["shaft"])
        self.threshold = d["bearing_threshold"]
        self.min_fs_bearing = d["min_fs_bearing"]

    @classmethod
    def load(cls, path=MODEL_PATH) -> "Bundle":
        return cls(json.loads(Path(path).read_text()))

    def save(self, path=MODEL_PATH):
        Path(path).write_text(json.dumps(self.d, separators=(",", ":")))

    def classify(self, feats: dict, fs: float) -> dict:
        pb = float(self.bearing.proba_from(feats)[1])
        ps = self.shaft.proba_from(feats)
        probs = {c: float(v) * (1 - pb) for c, v in zip(self.shaft.classes, ps)}
        probs["bearing"] = pb
        shaft_top = self.shaft.classes[int(np.argmax(ps))]
        cond = "bearing" if pb >= self.threshold else shaft_top
        return {"condition": cond, "probabilities": probs, "p_bearing": pb,
                "shaft_condition": shaft_top, "bearing_check_ok": fs >= self.min_fs_bearing}
