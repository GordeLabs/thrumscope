"""The browser demo (web/thrumscope.js) must give the same answers as Python."""
import csv
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from thrumscope import diagnose
from thrumscope.io import read_wav
from thrumscope.features import flow_level
from thrumscope.model import MODEL_PATH

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "dataset")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python():
    rows = list(csv.DictReader(open(os.path.join(DATA, "labels.csv"))))
    pick = [r for r in rows if r["task"] == "rotating"][::37][:12] + [r for r in rows if r["task"] == "pipe"][::50]
    args = []
    for r in pick:
        p = os.path.join(DATA, "clips", r["file"])
        args.append(p + (f":{r['rpm']}" if r["rpm"] and len(args) % 2 == 0 else ""))
    out = subprocess.run(["node", os.path.join(ROOT, "tests", "parity_node.js"), str(MODEL_PATH)] + args,
                         capture_output=True, text=True, check=True).stdout
    for line, arg in zip(out.strip().splitlines(), args):
        js = json.loads(line)
        path, _, rpm = arg.partition(":")
        x, fs = read_wav(path)
        py = diagnose.analyze(x, fs, rpm=float(rpm) if rpm else None, units="g")
        assert abs(js["speed_rpm"] - py["speed_rpm"]) < 1e-6 * py["speed_rpm"], path
        for k, v in py["features"].items():
            assert js["features"][k] == pytest.approx(v, abs=1e-6, rel=1e-6), (path, k)
        assert js["p_bearing"] == pytest.approx(py["bearing_wear"], abs=1e-9)
        assert js["condition"] == py["condition"]
        assert js["velocity"] == pytest.approx(py["velocity_rms_mm_s"], rel=1e-9)
        assert js["flow_level"] == pytest.approx(flow_level(x, fs), rel=1e-9)
