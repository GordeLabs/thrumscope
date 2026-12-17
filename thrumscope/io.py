"""Load and save vibration clips: WAV (16/24/32-bit PCM) or CSV."""
from __future__ import annotations

import csv
import wave

import numpy as np


def read_wav(path: str, channel: int = 0) -> tuple[np.ndarray, float]:
    with wave.open(path, "rb") as w:
        fs = float(w.getframerate())
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float64) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x.reshape(-1, nch)[:, channel], fs


def write_wav(path: str, x: np.ndarray, fs: float, full_scale: float | None = None) -> float:
    """Write a 16-bit WAV and return the scale (input units per count).

    By default the clip is normalised to its own peak. Pass full_scale (the
    input value that maps to 32767) to keep levels comparable between
    recordings, which baseline and flow measurements need.
    """
    x = np.asarray(x, dtype=np.float64)
    peak = full_scale or float(np.max(np.abs(x))) or 1.0
    scale = peak / 32767.0
    x = np.clip(x, -peak, peak)
    q = np.round(x / scale).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes(q.tobytes())
    return scale


def read_csv(path: str, fs: float | None = None, column: int | None = None) -> tuple[np.ndarray, float]:
    """CSV with one value per row, or 'time,value' / 'time,x,y,z'.

    If a time column is present (first column, monotonically increasing),
    the sample rate is derived from it unless fs is given.
    """
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r:
                continue
            try:
                rows.append([float(v) for v in r])
            except ValueError:
                continue  # header
    a = np.array(rows, dtype=np.float64)
    if a.ndim == 1 or a.shape[1] == 1:
        if fs is None:
            raise ValueError("single-column CSV needs --fs")
        return a.ravel(), fs
    t = a[:, 0]
    has_time = np.all(np.diff(t) > 0)
    if has_time and fs is None:
        dt = np.median(np.diff(t))
        fs = 1.0 / dt if dt < 1 else 1000.0 / dt  # seconds or milliseconds
    if fs is None:
        raise ValueError("cannot infer sample rate; pass --fs")
    cols = a[:, 1:] if has_time else a
    if column is not None:
        return cols[:, column], fs
    if cols.shape[1] >= 3:
        # tri-axial: use the axis with most AC energy
        c = cols - cols.mean(axis=0)
        return cols[:, int(np.argmax((c * c).sum(axis=0)))], fs
    return cols[:, 0], fs


def load(path: str, fs: float | None = None) -> tuple[np.ndarray, float]:
    if path.lower().endswith(".wav"):
        return read_wav(path)
    return read_csv(path, fs=fs)
