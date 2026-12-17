"""Build the Thrumscope synthetic dataset (deterministic for a given seed).

    python tools/build_dataset.py --out dataset --per-class 100 --pipes 16
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from thrumscope import synth  # noqa: E402
from thrumscope.io import write_wav  # noqa: E402

COLS = ["file", "task", "label", "sensor", "units", "fs", "scale", "rpm", "machine",
        "severity", "flow_lpm", "installation", "bpfo_hz", "bpfi_hz", "split"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--pipes", type=int, default=16)
    ap.add_argument("--dur", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    sensors = list(synth.SENSORS)
    i = 0
    for cond in synth.ROT_CLASSES:
        for j in range(a.per_class):
            m = synth.machine(rng)
            sev = 0.0 if cond == "healthy" else float(rng.uniform(0.15, 1.0))
            sensor = sensors[int(rng.integers(len(sensors)))]
            y = synth.rotating_signal(rng, cond, m, a.dur, sev)
            z, fs, units = synth.through_sensor(rng, y, sensor)
            name = f"rot_{i:04d}_{cond}.wav"
            scale = write_wav(os.path.join(a.out, "clips", name), z, fs)
            split = "test" if j % 10 >= 7 else "train"
            rows.append([name, "rotating", cond, sensor, units, fs, f"{scale:.6e}", f"{m['fr']*60:.1f}",
                         m["kind"], f"{sev:.2f}", "", "", f"{m['bpfo']:.2f}", f"{m['bpfi']:.2f}", split])
            i += 1
    for p in range(a.pipes):
        inst = synth.pipe_installation(rng)
        sensor = sensors[p % len(sensors)]
        mount = synth.piezo_mount(rng)  # one physical installation = one gain
        flows = [0.0] + list(np.linspace(0.1, 1.0, 7) * inst["qmax"])
        for q in flows:
            for rep in range(2):
                y = synth.pipe_signal(rng, inst, q, a.dur)
                z, fs, units = synth.through_sensor(rng, y, sensor, mount)
                name = f"pipe_{p:02d}_q{q:05.1f}_{rep}.wav"
                scale = write_wav(os.path.join(a.out, "clips", name), z, fs)
                rows.append([name, "pipe", "flow" if q > 0 else "no_flow", sensor, units, fs, f"{scale:.6e}",
                             "", "pipe", "", f"{q:.2f}", p, "", "", "test"])
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    print(f"wrote {len(rows)} clips to {a.out}")


if __name__ == "__main__":
    main()
