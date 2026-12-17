"""Bundle the model and demo clips for the web demo.

    python tools/build_web.py

Writes web/model.js and web/samples.js (loaded by web/index.html), and
web/dist/index.html, a single self-contained file of the whole demo.
"""
import base64
import csv
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from thrumscope.io import read_wav  # noqa: E402

DATA = os.path.join(ROOT, "dataset")
WEB = os.path.join(ROOT, "web")

# Hand-picked, clear examples from the synthetic dataset (all simulated).
ROT = [
    ("healthy", "piezo_soundcard", "Healthy fan"),
    ("imbalance", "piezo_adc", "Unbalanced rotor"),
    ("misalignment", "piezo_soundcard", "Misaligned coupling"),
    ("looseness", "piezo_adc", "Loose mounting"),
    ("bearing_outer", "piezo_soundcard", "Worn bearing, outer race"),
    ("bearing_inner", "piezo_soundcard", "Worn bearing, inner race"),
    ("bearing_outer", "mpu6050", "Same kind of bearing fault, slow MEMS sensor"),
]


def b64_int16(x):
    peak = float(np.max(np.abs(x))) or 1.0
    q = np.round(x / peak * 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode(), peak / 32767


def pick_rotating(rows):
    from thrumscope import diagnose
    out = []
    for label, sensor, title in ROT:
        cands = [r for r in rows if r["task"] == "rotating" and r["label"] == label and r["sensor"] == sensor]
        cands.sort(key=lambda r: -float(r["severity"] or 0))
        chosen = None
        for r in cands:
            x, fs = _clip(r)
            res = diagnose.analyze(x, fs, rpm=float(r["rpm"]))
            want = "bearing" if label.startswith("bearing") else label
            ok = res["condition"] == want
            if sensor == "mpu6050":
                ok = not ok  # show the limitation honestly: this one is missed
            if ok and 0.3 < float(r["severity"] or 0.5) < 0.9 or (ok and label == "healthy"):
                chosen = (r, x, fs)
                break
        if chosen is None:
            continue
        r, x, fs = chosen
        data, scale = b64_int16(x)
        out.append({"id": r["file"][:-4], "title": title, "kind": "rotating", "fs": fs, "rpm": float(r["rpm"]),
                    "units": r["units"], "sensor": r["sensor"], "truth": label, "machine": r["machine"],
                    "bpfo_order": float(r["bpfo_hz"]) / (float(r["rpm"]) / 60),
                    "bpfi_order": float(r["bpfi_hz"]) / (float(r["rpm"]) / 60),
                    "scale": scale, "data": data})
    return out


def _clip(r):
    x, fs = read_wav(os.path.join(DATA, "clips", r["file"]))
    return x * 32768.0 * float(r["scale"]), fs


def _two_point_error(rs):
    """Mean abs error (fraction of full scale) of a 2-point calibration on rep-1 clips."""
    from thrumscope.flow import FlowMeter
    by = {(float(r["flow_lpm"]), r["file"].endswith("_1.wav")): r for r in rs}
    qs = sorted({q for q, _ in by})
    fm = FlowMeter()
    fm.set_zero(*_clip(by[(0.0, False)]))
    for q in (qs[2], qs[6]):
        fm.add_point(q, *_clip(by[(q, False)]))
    return float(np.mean([abs(fm.estimate(*_clip(by[(q, True)]))["flow"] - q) for q in qs[1:]]) / qs[-1])


def pick_pipe(rows):
    """A piezo installation with typical (median) calibration error, not the best one."""
    inst = [r for r in rows if r["task"] == "pipe" and r["sensor"].startswith("piezo")]
    ids = sorted({r["installation"] for r in inst})
    errs = sorted((_two_point_error([r for r in inst if r["installation"] == i]), i) for i in ids)
    chosen = errs[len(errs) // 2][1]
    rs = [r for r in inst if r["installation"] == chosen]
    out = []
    for r in rs:
        rep = r["file"].endswith("_1.wav")
        q = float(r["flow_lpm"])
        qs = sorted({float(t["flow_lpm"]) for t in rs})
        if q > 0 and rep is False and q not in (qs[2], qs[6]):
            continue  # rep 0 only for the two calibration flows
        x, fs = _clip(r)
        data, scale = b64_int16(x)
        out.append({"id": r["file"][:-4], "title": (f"{q:g} L/min" if q else "No flow") + (" (calibration)" if not rep else ""), "kind": "pipe",
                    "fs": fs, "flow": q, "calib": not rep, "units": r["units"], "sensor": r["sensor"],
                    "scale": scale, "data": data})
    return out


def main():
    rows = list(csv.DictReader(open(os.path.join(DATA, "labels.csv"))))
    samples = pick_rotating(rows) + pick_pipe(rows)
    model = json.load(open(os.path.join(ROOT, "thrumscope", "model.json")))
    with open(os.path.join(WEB, "model.js"), "w") as f:
        f.write("window.THRUM_MODEL=" + json.dumps(model, separators=(",", ":")) + ";\n")
    with open(os.path.join(WEB, "samples.js"), "w") as f:
        f.write("window.THRUM_SAMPLES=" + json.dumps(samples, separators=(",", ":")) + ";\n")
    html = open(os.path.join(WEB, "index.html")).read()
    for name in ("thrumscope.js", "model.js", "samples.js"):
        js = open(os.path.join(WEB, name)).read().replace("</script", "<\\/script")
        html = re.sub(r'<script src="%s"></script>' % re.escape(name), lambda m: "<script>\n" + js + "\n</script>", html)
    os.makedirs(os.path.join(WEB, "dist"), exist_ok=True)
    with open(os.path.join(WEB, "dist", "index.html"), "w") as f:
        f.write(html)
    print(f"{len(samples)} samples; dist {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
