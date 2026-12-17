"""Extract features, train the classifier, and evaluate everything.

    python tools/train_eval.py --data dataset [--cwru path/to/CWRU_Bearing_NumPy/Data]

Writes thrumscope/model.json, dataset/features.csv and docs/RESULTS.md.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from thrumscope import features as F  # noqa: E402
from thrumscope import model as M  # noqa: E402
from thrumscope.flow import FlowMeter  # noqa: E402
from thrumscope.io import read_wav  # noqa: E402
from thrumscope.diagnose import match_race, bearing_orders  # noqa: E402

SHAFT = ["h05", "h1", "h2", "h3", "hhi", "hsub", "nharm", "r1", "r2"]
BRG = ["kurt", "hfk", "env_pk", "env_h2"]
CLASSES = ["healthy", "imbalance", "misalignment", "looseness", "bearing"]
MIN_FS_BEARING = 4000.0
THRESHOLD = 0.6
CWRU_6205 = bearing_orders(9, 0.3126, 1.537)


def five(label):
    return "bearing" if label.startswith("bearing") else label


def fdict(v):
    return dict(zip(F.ROT_FEATURES, v))


def load_clip(data, r):
    x, fs = read_wav(os.path.join(data, "clips", r["file"]))
    return x * 32768.0 * float(r["scale"]), fs


def confusion(y, p, classes):
    m = np.zeros((len(classes), len(classes)), int)
    for a, b in zip(y, p):
        m[classes.index(a), classes.index(b)] += 1
    return m


def md_confusion(m, classes):
    short = [c.replace("bearing_", "brg_")[:10] for c in classes]
    s = "| true \\ predicted | " + " | ".join(short) + " |\n|---|" + "---|" * len(classes) + "\n"
    for i, c in enumerate(short):
        s += f"| {c} | " + " | ".join(str(v) for v in m[i]) + " |\n"
    return s


def decimate4(x):
    """48 kHz -> 12 kHz with an FFT brick-wall anti-alias filter."""
    X = np.fft.rfft(x)
    X[len(X) // 4:] = 0
    return np.fft.irfft(X, len(x))[::4]


def cwru_eval(path, b):
    rows = []
    for f in sorted(glob.glob(os.path.join(path, "*", "*.npz"))):
        name = os.path.basename(f)[:-4]
        if not ("_Normal" in name or "_DE12" in name):
            continue
        rpm = int(name[:4])
        x = np.load(f, allow_pickle=False)["DE"].ravel().astype(float)
        fs = 12000.0
        if "_Normal" in name:
            x = decimate4(x)
            truth = "healthy"
        elif "_IR_" in name:
            truth = "inner"
        elif "_OR" in name:
            truth = "outer"
        else:
            truth = "ball"
        n = int(2 * fs)
        for k in range(min(5, len(x) // n)):
            a = F.rotating_features(x[k * n:(k + 1) * n], fs, rpm)
            r = b.classify(a.features, fs)
            part = match_race(a.env["defect_hz"] / a.fr, CWRU_6205) if a.env["defect_hz"] else None
            rows.append({"file": name, "truth": truth, "p_bearing": r["p_bearing"], "part": part})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--cwru", default=None)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.data, "labels.csv"))))
    rot = [r for r in rows if r["task"] == "rotating"]
    feats, feats_auto, spd_err = [], [], []
    for r in rot:
        x, fs = load_clip(a.data, r)
        rpm = float(r["rpm"])
        an = F.rotating_features(x, fs, rpm)
        au = F.rotating_features(x, fs)
        feats.append(an.vector)
        feats_auto.append(au.vector)
        spd_err.append(abs(au.fr * 60 - rpm) / rpm)
    X = np.array(feats)
    XA = np.array(feats_auto)
    y = [r["label"] for r in rot]
    tr = np.array([r["split"] == "train" for r in rot])
    te = ~tr
    with open(os.path.join(a.data, "features.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "split"] + F.ROT_FEATURES)
        for r, v in zip(rot, feats):
            w.writerow([r["file"], r["label"], r["split"]] + [f"{t:.4f}" for t in v])
    Y = np.array([five(v) for v in y])
    isb = Y == "bearing"
    fsv = np.array([float(r["fs"]) for r in rot])
    hi = fsv >= MIN_FS_BEARING
    sel = lambda A, cols: A[:, [F.ROT_FEATURES.index(c) for c in cols]]  # noqa: E731
    mb = M.train(sel(X[tr & hi], BRG), np.where(isb[tr & hi], "bearing", "none"), ["none", "bearing"], BRG,
                 hidden=0, l2=1e-2)
    ms = M.train(sel(X[tr & ~isb], SHAFT), Y[tr & ~isb], CLASSES[:4], SHAFT, hidden=8, l2=1e-2)
    b = M.Bundle({"bearing": mb.d, "shaft": ms.d, "bearing_threshold": THRESHOLD,
                  "min_fs_bearing": MIN_FS_BEARING})
    if not a.no_save:
        b.save()

    def pred(A, idx):
        return np.array([b.classify(fdict(A[i]), fsv[i])["condition"] for i in idx])
    ti = np.where(te)[0]
    pg, pa = pred(X, ti), pred(XA, ti)
    yt = Y[ti]
    acc_g = float(np.mean(pg == yt))
    acc_a = float(np.mean(pa == yt))
    acc_tr = float(np.mean(pred(X, np.where(tr)[0]) == Y[tr]))
    by_sensor = defaultdict(list)
    for i, p in zip(ti, pg):
        by_sensor[rot[i]["sensor"]].append(p == Y[i])
    spd_ok = float(np.mean(np.array(spd_err) < 0.02))
    cm = confusion(list(yt), list(pg), CLASSES)
    # bearing detection on sensors fast enough to see it, and part naming from geometry
    thi = ti[hi[ti]]
    pb = np.array([b.classify(fdict(X[i]), fsv[i])["p_bearing"] for i in thi])
    det = float(np.mean(pb[isb[thi]] >= THRESHOLD))
    fa = float(np.mean(pb[~isb[thi]] >= THRESHOLD))
    parts = []
    for i in thi[isb[thi]]:
        r = rot[i]
        xc, fsc = load_clip(a.data, r)
        an = F.rotating_features(xc, fsc, float(r["rpm"]))
        fr = an.fr
        orders = {"outer": float(r["bpfo_hz"]) / fr, "inner": float(r["bpfi_hz"]) / fr}
        got = match_race(an.env["defect_hz"] / fr, orders) if an.env["defect_hz"] else None
        parts.append(got == r["label"].split("_")[1])
    # ---- pipes
    pipes = defaultdict(list)
    for r in rows:
        if r["task"] == "pipe":
            pipes[r["installation"]].append(r)
    err1, err3, fdet = [], [], []
    for inst, rs in pipes.items():
        clips = {(float(r["flow_lpm"]), r["file"].endswith("_1.wav")): r for r in rs}
        qs = sorted({float(r["flow_lpm"]) for r in rs})
        qmax = max(qs)

        def get(q, rep):
            return load_clip(a.data, clips[(q, rep)])
        fm1, fm3 = FlowMeter(), FlowMeter()
        x0, fs = get(0.0, False)
        fm1.set_zero(x0, fs)
        fm3.set_zero(x0, fs)
        mid = qs[len(qs) // 2]
        fm1.add_point(mid, *get(mid, False))
        for q in (qs[2], mid, qmax):
            fm3.add_point(q, *get(q, False))
        for q in qs:
            x, fs = get(q, True)
            e1 = fm1.estimate(x, fs)
            e3 = fm3.estimate(x, fs)
            fdet.append(e1["flowing"] == (q > 0))
            if q > 0:
                err1.append(abs(e1["flow"] - q) / qmax)
                err3.append(abs(e3["flow"] - q) / qmax)

    res = {
        "rotating": {
            "train_clips": int(tr.sum()), "test_clips": int(te.sum()),
            "train_accuracy": acc_tr,
            "test_accuracy_rpm_given": acc_g, "test_accuracy_rpm_auto": acc_a,
            "speed_within_2pct": spd_ok,
            "test_accuracy_by_sensor": {k: float(np.mean(v)) for k, v in sorted(by_sensor.items())},
            "confusion": cm.tolist(), "classes": CLASSES,
            "bearing_detect_fast_sensors": det, "bearing_false_alarm_fast_sensors": fa,
            "bearing_part_named_with_geometry": float(np.mean(parts)),
        },
        "pipe": {
            "installations": len(pipes),
            "flow_detect_accuracy": float(np.mean(fdet)),
            "mae_pct_fullscale_1pt": 100 * float(np.mean(err1)),
            "mae_pct_fullscale_3pt": 100 * float(np.mean(err3)),
        },
    }
    if a.cwru:
        cw = cwru_eval(a.cwru, b)
        h = [r for r in cw if r["truth"] == "healthy"]
        races = [r for r in cw if r["truth"] in ("inner", "outer")]
        ball = [r for r in cw if r["truth"] == "ball"]
        flagged = [r for r in cw if r["truth"] != "healthy" and r["p_bearing"] >= THRESHOLD]
        res["cwru"] = {
            "segments": len(cw),
            "healthy_correct": float(np.mean([r["p_bearing"] < THRESHOLD for r in h])),
            "race_fault_detected": float(np.mean([r["p_bearing"] >= THRESHOLD for r in races])),
            "ball_fault_detected": float(np.mean([r["p_bearing"] >= THRESHOLD for r in ball])),
            "part_named_correctly_when_flagged": float(np.mean([r["part"] == r["truth"] for r in flagged])),
            "per_file": {f: f"{np.mean([r['p_bearing'] >= THRESHOLD for r in cw if r['file'] == f]):.0%} flagged, part="
                         + str(Counter(r["part"] for r in cw if r["file"] == f).most_common(1)[0][0])
                         for f in sorted({r["file"] for r in cw})},
        }
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:6000])
    if a.no_save:
        return
    json.dump(res, open(os.path.join(ROOT, "docs", "results.json"), "w"), indent=1)
    write_md(res, cm)


def write_md(res, cm):
    r, p = res["rotating"], res["pipe"]
    s = "# Results\n\nGenerated by `tools/train_eval.py`. Re-run it after any change to features or data.\n\n"
    s += "## Machine condition (synthetic dataset, held-out test split)\n\n"
    s += f"- Test clips: {r['test_clips']} (trained on {r['train_clips']}), 5 classes: healthy, imbalance, misalignment, looseness, bearing\n"
    s += f"- Accuracy with RPM given: **{100*r['test_accuracy_rpm_given']:.1f}%**\n"
    s += f"- Accuracy with RPM estimated from the signal: **{100*r['test_accuracy_rpm_auto']:.1f}%**\n"
    s += f"- Running speed found within 2%: {100*r['speed_within_2pct']:.1f}% of clips\n"
    s += (f"- Bearing faults caught with a sensor sampling at 4 kHz or more: **{100*r['bearing_detect_fast_sensors']:.0f}%**, "
          f"false alarms {100*r['bearing_false_alarm_fast_sensors']:.0f}%\n")
    s += f"- Damaged bearing part named correctly when the bearing geometry is given: {100*r['bearing_part_named_with_geometry']:.0f}%\n\n"
    s += "Accuracy by sensor (slow MEMS sensors cannot hear bearing impacts, which ring at 2-7 kHz):\n\n"
    s += "| sensor | accuracy |\n|---|---|\n" + "".join(
        f"| {k} | {100*v:.1f}% |\n" for k, v in r["test_accuracy_by_sensor"].items())
    s += "\nConfusion matrix (RPM given):\n\n" + md_confusion(cm, r["classes"])
    s += "\n## Pipe flow (synthetic, 16 installations)\n\n"
    s += f"- Flow / no-flow detection: **{100*p['flow_detect_accuracy']:.1f}%**\n"
    s += f"- Flow error, 1 known flow + no-flow clip: {p['mae_pct_fullscale_1pt']:.1f}% of full scale (mean absolute)\n"
    s += f"- Flow error, 3 known flows + no-flow clip: **{p['mae_pct_fullscale_3pt']:.1f}%** of full scale\n"
    if "cwru" in res:
        c = res["cwru"]
        s += "\n## Real bearings: CWRU Bearing Data Center (never used for training)\n\n"
        s += ("Drive-end accelerometer at 12 kHz, 2-s segments, 4 motor loads, seeded faults 0.007-0.021 in "
              "(Normal baseline decimated from 48 kHz). The model was trained only on simulated data. "
              "Bearing geometry (SKF 6205) was given for naming the damaged part.\n\n"
              "Honest caveat: these files were looked at while building the simulator. The first model "
              "flagged every healthy CWRU bearing, which showed the simulated backgrounds were too clean; "
              "the simulator's noise, harmonic and random-knock ranges were then widened. No CWRU data or "
              "labels are used in training, but the simulator's ranges were informed by this mismatch.\n\n")
        s += f"- Segments: {c['segments']}\n"
        s += f"- Healthy bearings left unflagged: **{100*c['healthy_correct']:.0f}%**\n"
        s += f"- Inner/outer race faults flagged as bearing wear: **{100*c['race_fault_detected']:.0f}%**\n"
        s += f"- Ball faults flagged as bearing wear: {100*c['ball_fault_detected']:.0f}%\n"
        s += f"- Damaged part named correctly, of the flagged faults: {100*c['part_named_correctly_when_flagged']:.0f}%\n\n"
        s += "| file | result |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in c["per_file"].items())
    open(os.path.join(ROOT, "docs", "RESULTS.md"), "w").write(s)


if __name__ == "__main__":
    main()
