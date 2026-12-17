"""Command line: thrumscope analyze | baseline | flow | record."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .baseline import Baseline
from .diagnose import analyze
from .flow import FlowMeter
from .io import load, write_wav


def _bearing(args):
    if args.bearing:
        n, d, D, *ang = [float(v) for v in args.bearing.split(",")]
        return {"n_balls": int(n), "ball_d": d, "pitch_d": D, "angle_deg": ang[0] if ang else 0.0}
    return None


def cmd_analyze(a):
    x, fs = load(a.file, a.fs)
    x = x * a.scale
    r = analyze(x, fs, rpm=a.rpm, units=a.units, bearing=_bearing(a))
    if a.json:
        print(json.dumps(r, indent=1, default=float))
        return
    print(f"{r['label']}  ({r['confidence']:.0%} sure)")
    print(r["advice"])
    print(f"Running speed: {r['speed_rpm']:.0f} RPM ({r['speed_source']})")
    if r["bearing_wear"] >= 0.4 and r["bearing_tone_hz"]:
        print(f"Impacts at {r['bearing_tone_hz']:.1f} Hz = {r['bearing_tone_order']:.2f}x running speed")
    if "velocity_rms_mm_s" in r:
        z = r["iso10816_class1"]
        print(f"Velocity: {r['velocity_rms_mm_s']:.2f} mm/s RMS, ISO 10816 class I zone {z['zone']} ({z['meaning']})")
    for n in r["notes"]:
        print("Note:", n)
    print("Probabilities: " + ", ".join(f"{k} {v:.0%}" for k, v in r["probabilities"].items()))


def cmd_baseline(a):
    if a.action == "learn":
        x, fs = load(a.file, a.fs)
        b = Baseline.learn(x, fs, rpm=a.rpm)
        open(a.state, "w").write(b.to_json())
        print(f"Learned normal from {a.file}; saved {a.state}")
    else:
        b = Baseline.from_json(open(a.state).read())
        x, fs = load(a.file, a.fs)
        r = b.score(x, fs)
        print(f"{r['state'].upper()}  (score {r['score']:.1f}; under 2 is normal)")
        for c in r["changes"]:
            print(f"  {c['plain']}: {c['now']:.1f} (normal {c['normal']:.1f})")


def cmd_flow(a):
    if a.action == "calibrate":
        fm = FlowMeter()
        fm.set_zero(*load(a.zero, a.fs))
        for p in a.point or []:
            q, path = p.split(":", 1)
            fm.add_point(float(q), *load(path, a.fs))
        json.dump({"e0": fm.e0, "points": fm.points, "c": fm.c, "p": fm.p}, open(a.state, "w"))
        msg = f"exponent {fm.p:.2f}" if fm.c else "flow detection only (add --point FLOW:file for litres)"
        print(f"Calibrated: {msg}; saved {a.state}")
    else:
        d = json.load(open(a.state))
        fm = FlowMeter(e0=d["e0"], points=[tuple(p) for p in d["points"]], c=d["c"], p=d["p"])
        r = fm.estimate(*load(a.file, a.fs))
        state = "FLOWING" if r["flowing"] else "NO FLOW"
        extra = f", about {r['flow']:.2f} (calibration units)" if "flow" in r and r["flowing"] else ""
        print(f"{state}: {r['above_zero_db']:.1f} dB above the no-flow background{extra}")


def cmd_record(a):
    """Capture from the ESP32 sketch in hardware/ over USB serial."""
    try:
        import serial  # pyserial
    except ImportError:
        sys.exit("pip install pyserial  (needed for 'record')")
    import numpy as np
    with serial.Serial(a.port, 921600, timeout=a.seconds + 5) as s:
        s.reset_input_buffer()
        s.write(f"R {a.seconds}\n".encode())
        line = s.readline().decode(errors="replace").strip()
        while line and not line.startswith("TS1"):
            line = s.readline().decode(errors="replace").strip()
        if not line:
            sys.exit("no answer from the board; is the Thrumscope sketch flashed?")
        hdr = dict(kv.split("=") for kv in line.split()[1:])
        n, fs, lsb = int(hdr["n"]), float(hdr["fs"]), float(hdr.get("lsb", 1))
        raw = s.read(2 * n)
        x = np.frombuffer(raw, dtype="<i2").astype(float)
    # raw ADC counts, never normalised, so levels compare between recordings
    write_wav(a.out, x, fs, full_scale=32767.0)
    units = hdr.get("units", "arb")
    print(f"Saved {a.out}: {n} samples at {fs:.0f} Hz, raw counts")
    if units == "g":
        print(f"For mm/s severity: thrumscope analyze {a.out} --units g --scale {lsb * 32768:.6g}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="thrumscope", description="Vibration to insight from one cheap sensor.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="diagnose a fan, motor or pump recording")
    an.add_argument("file")
    an.add_argument("--rpm", type=float, help="running speed (found automatically if left out)")
    an.add_argument("--fs", type=float, help="sample rate for single-column CSV")
    an.add_argument("--units", default="arb", choices=["arb", "g"], help="'g' for a calibrated accelerometer")
    an.add_argument("--bearing", help="balls,ball_diameter,pitch_diameter[,angle] to name the damaged part")
    an.add_argument("--scale", type=float, default=1.0,
                    help="multiply samples by this (e.g. 32768*scale from the dataset's labels.csv to get g)")
    an.add_argument("--json", action="store_true")
    an.set_defaults(fn=cmd_analyze)

    bl = sub.add_parser("baseline", help="learn normal, then check for change")
    bl.add_argument("action", choices=["learn", "check"])
    bl.add_argument("file")
    bl.add_argument("--state", default="baseline.json")
    bl.add_argument("--rpm", type=float)
    bl.add_argument("--fs", type=float)
    bl.set_defaults(fn=cmd_baseline)

    fl = sub.add_parser("flow", help="pipe flow from pipe-wall vibration")
    fl.add_argument("action", choices=["calibrate", "measure"])
    fl.add_argument("file", nargs="?")
    fl.add_argument("--zero", help="no-flow recording (calibrate)")
    fl.add_argument("--point", action="append", help="FLOW:recording, e.g. 12:tap_half.wav (repeatable)")
    fl.add_argument("--state", default="flow.json")
    fl.add_argument("--fs", type=float)
    fl.set_defaults(fn=cmd_flow)

    rc = sub.add_parser("record", help="record from the ESP32 capture sketch")
    rc.add_argument("--port", required=True)
    rc.add_argument("--seconds", type=float, default=5)
    rc.add_argument("-o", "--out", default="capture.wav")
    rc.set_defaults(fn=cmd_record)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
