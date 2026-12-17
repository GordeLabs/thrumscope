import json
import os

import numpy as np
import pytest

from thrumscope import synth, features as F
from thrumscope.baseline import Baseline
from thrumscope.diagnose import analyze, bearing_orders, match_race
from thrumscope.flow import FlowMeter
from thrumscope.io import read_csv, read_wav, write_wav


def clip(cond, sensor="piezo_soundcard", seed=1, sev=0.8, kind="motor"):
    rng = np.random.default_rng(seed)
    m = synth.machine(rng, kind)
    y = synth.rotating_signal(rng, cond, m, 3.0, sev)
    x, fs, units = synth.through_sensor(rng, y, sensor)
    return x, fs, m


def test_speed_found_from_harmonics():
    fs = 4000.0
    t = np.arange(int(2 * fs)) / fs
    x = np.sin(2 * np.pi * 24.6 * t) + 0.4 * np.sin(2 * np.pi * 49.2 * t) + 0.05 * np.random.default_rng(0).normal(size=len(t))
    sp = F.spectrum(F.prep(x, fs), fs)
    fr, conf = F.estimate_speed(sp, fs)
    assert fr == pytest.approx(24.6, rel=0.01)
    assert conf > 0.5


def test_features_ignore_sensor_gain():
    x, fs, m = clip("misalignment")
    a = F.rotating_features(x, fs, m["fr"] * 60).vector
    b = F.rotating_features(x * 37.0, fs, m["fr"] * 60).vector
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("cond,want", [("imbalance", "imbalance"), ("misalignment", "misalignment"),
                                       ("bearing_inner", "bearing"), ("bearing_outer", "bearing")])
def test_clear_faults_are_named(cond, want):
    x, fs, m = clip(cond, sev=1.0, seed=7)
    r = analyze(x, fs, rpm=m["fr"] * 60)
    assert r["condition"] == want, r["probabilities"]


def test_bearing_part_from_geometry():
    # SKF 6205 (CWRU): BPFO 3.585x, BPFI 5.415x
    o = bearing_orders(9, 0.3126, 1.537)
    assert o["outer"] == pytest.approx(3.585, abs=0.01)
    assert o["inner"] == pytest.approx(5.415, abs=0.01)
    assert match_race(5.40, o) == "inner"
    assert match_race(7.17, o) == "outer"  # 2nd harmonic
    assert match_race(4.0, o) is None


def test_iso_velocity_of_known_sine():
    # 1 g peak at 100 Hz -> v_peak = 9.80665/(2*pi*100) m/s = 15.6 mm/s, rms 11.04 mm/s
    fs = 4000.0
    t = np.arange(int(4 * fs)) / fs
    v = F.velocity_rms_mm_s(np.sin(2 * np.pi * 100 * t), fs)
    assert v == pytest.approx(9806.65 / (2 * np.pi * 100) / np.sqrt(2), rel=0.02)


def test_long_clip_is_windowed():
    x, fs, m = clip("imbalance")
    r = analyze(np.tile(x, 3), fs, rpm=m["fr"] * 60)
    assert r["windows"] >= 3


def test_flow_meter_recovers_power_law():
    rng = np.random.default_rng(3)
    inst = synth.pipe_installation(rng)
    mount = synth.piezo_mount(rng)

    def rec(q):
        return synth.through_sensor(rng, synth.pipe_signal(rng, inst, q, 4.0), "piezo_soundcard", mount)[:2]
    qmax = inst["qmax"]
    fm = FlowMeter()
    fm.set_zero(*rec(0))
    for q in (0.3 * qmax, 0.9 * qmax):
        fm.add_point(q, *rec(q))
    assert fm.p == pytest.approx(2 * inst["p"], abs=0.6)
    est = fm.estimate(*rec(0.6 * qmax))
    assert est["flowing"]
    assert est["flow"] == pytest.approx(0.6 * qmax, rel=0.25)
    assert not fm.estimate(*rec(0))["flowing"]


def test_baseline_flags_change():
    rng = np.random.default_rng(5)
    m = synth.machine(rng, "fan")
    normal = synth.through_sensor(rng, synth.rotating_signal(rng, "healthy", m, 8.0, 0), "lis3dh")
    b = Baseline.learn(normal[0], normal[1], rpm=m["fr"] * 60)
    again = synth.through_sensor(rng, synth.rotating_signal(rng, "healthy", m, 2.0, 0), "lis3dh")
    m2 = dict(m)
    bad = synth.through_sensor(rng, synth.rotating_signal(rng, "imbalance", m2, 2.0, 1.0), "lis3dh")
    assert b.score(*bad[:2])["score"] > b.score(*again[:2])["score"]
    assert Baseline.from_json(b.to_json()).mu == b.mu


def test_io_roundtrip(tmp_path):
    x = np.sin(np.linspace(0, 100, 5000)) * 0.3
    p = str(tmp_path / "a.wav")
    scale = write_wav(p, x, 8000)
    y, fs = read_wav(p)
    assert fs == 8000
    assert np.allclose(y * 32768 * scale, x, atol=2 * scale)
    c = tmp_path / "a.csv"
    c.write_text("t,x,y,z\n" + "\n".join(f"{i/1000},{0.01},{np.sin(i/5)},{0.02}" for i in range(2000)))
    v, fs = read_csv(str(c))
    assert fs == pytest.approx(1000)
    assert np.std(v) > 0.5  # picked the moving axis


def test_cli_runs(tmp_path, capsys):
    from thrumscope.cli import main
    x, fs, m = clip("bearing_inner", sev=1.0, seed=7)
    p = str(tmp_path / "b.wav")
    write_wav(p, x, fs)
    main(["analyze", p, "--rpm", str(m["fr"] * 60), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["condition"] == "bearing"


def test_dataset_labels_consistent():
    root = os.path.join(os.path.dirname(__file__), "..", "dataset")
    import csv
    rows = list(csv.DictReader(open(os.path.join(root, "labels.csv"))))
    assert len(rows) == 856
    assert all(os.path.exists(os.path.join(root, "clips", r["file"])) for r in rows)
    assert {r["label"] for r in rows if r["task"] == "rotating"} == set(synth.ROT_CLASSES)


def test_record_protocol(tmp_path, monkeypatch):
    """`thrumscope record` speaks the same protocol as hardware/thrumscope_capture."""
    import sys
    import types
    samples = (np.sin(np.arange(8000) / 3) * 1000).astype("<i2")

    class FakeSerial:
        def __init__(self, *a, **k):
            self.lines = [b"# Thrumscope capture ready\n", b"TS1 fs=8000.0 n=8000 units=arb lsb=0.00048828\n"]
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def reset_input_buffer(self):
            pass
        def write(self, b):
            assert b.startswith(b"R ")
        def readline(self):
            return self.lines.pop(0)
        def read(self, n):
            return samples.tobytes()[:n]
    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=FakeSerial))
    from thrumscope.cli import main
    out = str(tmp_path / "c.wav")
    main(["record", "--port", "fake", "--seconds", "1", "-o", out])
    x, fs = read_wav(out)
    assert fs == 8000 and len(x) == 8000
