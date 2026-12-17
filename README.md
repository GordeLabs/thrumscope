# Thrumscope

**Vibration to insight from one cheap sensor.** Glue a $1 piezo disc (or clip a $3 accelerometer) to a fan, motor, pump or pipe. Thrumscope tells you what the machine is doing:

| On a... | It tells you |
|---|---|
| Fan, motor or pump | healthy, **imbalance**, **misalignment**, **looseness** or **bearing wear** (and which part of the bearing, if you give its size) |
| Pipe | whether water is **flowing**, and **how much** after a one-minute calibration |
| Anything | whether it has **changed from its own normal**, which works even when you don't know the sensor's gain |

It comes with a labelled dataset of 856 recordings, a web demo that runs entirely in the browser, an ESP32 capture sketch, and a check on real bearing recordings it never trained on.

## Results in one glance

Full numbers, confusion matrix and per-file results: [docs/RESULTS.md](docs/RESULTS.md).

| Test | Result |
|---|---|
| Real bearings ([CWRU](https://engineering.case.edu/bearingdatacenter), 197 segments, never trained on): inner/outer race faults caught | **97%** |
| Real bearings: healthy bearings left alone | **94%** |
| Real bearings: ball faults caught | 90% |
| Simulated test set, piezo on a USB sound card, 5 conditions | **93%** |
| Simulated test set, all five sensor types | 78% |
| Pipe flow, 3-point calibration, mean error | **3.0%** of full scale |
| Flow / no-flow detection | 98% |

The biggest lesson is about sensors: **a cheap piezo on a sound card beats a slow MEMS accelerometer.** Bearing impacts ring at 2 to 7 kHz. An MPU6050 sampling at 1 kHz simply cannot hear them (57% accuracy), while a piezo at 16 kHz gets 93%.

## Try it

**Web demo:** [gordelabs.github.io/thrumscope](https://gordelabs.github.io/thrumscope/), or open `web/dist/index.html` (one self-contained file), or serve `web/`. Pick an example, or open your own WAV or CSV. On a page served over https you can also record from a microphone input, which is how a piezo on a sound card or phone headset jack gets in.

**Python** (only needs numpy):

```bash
pip install .            # or: pip install -e ".[test]"
thrumscope analyze motor.wav --rpm 1750
thrumscope analyze motor.wav --rpm 1750 --bearing 9,7.94,39.04      # name the damaged part (6205 bearing)
thrumscope analyze accel.csv --units g                              # adds ISO 10816 velocity severity
```

On a real CWRU recording (inner-race fault, 0.014 in, 1750 RPM):

```
Bearing wear (inner race)  (100% sure)
Repeating impacts at a non-integer multiple of running speed: the classic sign of a damaged bearing. ...
Running speed: 1750 RPM (given)
Impacts at 158.0 Hz = 5.42x running speed
```

```python
import thrumscope
from thrumscope.io import load

x, fs = load("fan.wav")
r = thrumscope.analyze(x, fs, rpm=1450)
print(r["label"], r["confidence"], r["advice"])
```

### Learn normal, then watch for change

Recordings must keep their real levels (`thrumscope record` does; don't normalise them in an audio editor). A cheap piezo's gain depends on the glue, the disc and the amplifier, so absolute thresholds are meaningless. Comparing a machine with its own healthy self is not:

```bash
thrumscope baseline learn fan_today.wav --state fan.json      # 10-60 s of normal running
thrumscope baseline check fan_next_week.wav --state fan.json   # simulated fan, rotor now unbalanced
# CHANGED  (score 3.3; under 2 is normal)
#   1x running-speed vibration: 57.2 (normal 40.4)
#   share of energy at 1x: -4.7 (normal -13.4)
```

### Pipe flow

```bash
thrumscope flow calibrate --zero tap_closed.wav --point 5:half.wav --point 10:full.wav --state pipe.json
thrumscope flow measure now.wav --state pipe.json
# FLOWING: 41.6 dB above the no-flow background, about 7.12 (calibration units)   <- true flow 7 L/min
```

One no-flow clip turns on flow detection. One known flow gives litres per minute (assuming energy grows as flow cubed). Two or more known flows also fit the exponent for your pipe, which is noticeably more accurate.

## Hardware

| Option | Cost | Sample rate | Good for |
|---|---|---|---|
| Piezo disc into a USB sound card or phone headset input | ~$6 | 16-48 kHz | everything, best for bearings |
| Piezo disc into an ESP32 ADC ([sketch](hardware/thrumscope_capture/)) | ~$5 | 8 kHz | everything, standalone |
| ADXL345 on an ESP32 ([sketch](hardware/thrumscope_capture/)) | ~$8 | 3.2 kHz | shaft faults, ISO severity in mm/s |
| MPU6050 / phone accelerometer | ~$3 | 0.1-1 kHz | imbalance and misalignment only |

Wiring, mounting tips and the serial protocol are in [docs/hardware.md](docs/hardware.md). Then:

```bash
pip install ".[record]"
thrumscope record --port /dev/ttyUSB0 --seconds 5 -o fan.wav
```

The capture sketch compiles for ESP32 (Arduino core 2.0.9) in both sensor modes. It has not been run on a physical board yet.

## How it works

1. **Running speed.** A harmonic-sum search over 4 to 120 Hz finds the shaft frequency, with a guard against locking onto half speed. Giving the RPM is more reliable (about 85% of clips land within 2% automatically).
2. **Shaft features.** How far 0.5x, 1x, 1.5x, 2x, 3x and 4x-10x stand above the local noise floor (in dB), and the share of energy at 1x and 2x. Imbalance lifts 1x, misalignment 2x, looseness brings a comb of harmonics and half orders.
3. **Bearing features.** Pick the octave band with the most impulsive signal (highest kurtosis), take its envelope, and look for the strongest peak at a non-integer multiple of speed, plus its harmonic and 1x sidebands. With bearing geometry, the peak is matched to the outer race, inner race or ball defect frequency.
4. **Two small models.** A logistic-regression bearing detector (4 features) and a tiny neural network for shaft condition (9 features). Every feature is relative (dB above floor, ratios, kurtosis), so sensor gain cancels out. Both models are plain JSON and run identically in Python and JavaScript (`tests/test_parity.py` checks this to 6 decimal places).
5. **Flow.** Band energy from 100 Hz to 4 kHz, minus the no-flow background, fitted to `E = E0 + c·Q^p`.

## The dataset

`dataset/` holds 856 two-second WAV clips with `labels.csv` and precomputed `features.csv`:

- **600 rotating-machine clips**: 6 conditions (healthy, imbalance, misalignment, looseness, outer-race and inner-race bearing faults) × 100, on simulated fans, motors and pumps, seen through 5 sensor models (ADXL345, LIS3DH, MPU6050, piezo on ESP32 ADC, piezo on a sound card). Fault severity varies from barely visible to obvious. 70/30 train/test split.
- **256 pipe clips**: 16 installations × 8 flow rates × 2 repeats.

The clips are **simulated**, from a physics-based generator (`thrumscope/synth.py`): shaft harmonics with speed wander, structural resonances, random knocks, bearing impacts at the real defect frequencies with slip and load-zone modulation, turbulence noise scaling with flow, and sensor models with anti-alias filters, AC coupling, unknown piezo gain, noise and ADC quantisation. WAVs are normalised; multiply by `32768 × scale` from `labels.csv` to get g (accelerometers) or volts-ish (piezo). Regenerate or make a bigger one with:

```bash
python tools/build_dataset.py --out dataset --per-class 100 --pipes 16 --seed 2026
python tools/train_eval.py                       # retrain, rewrite docs/RESULTS.md
sh tools/fetch_cwru.sh cwru && python tools/train_eval.py --cwru cwru/Data   # real-bearing check
python tools/build_web.py                        # rebuild the web demo
```

## Limits, plainly

- The model is trained only on simulated data. The real-data check covers rolling-element bearings on one test rig (CWRU). Imbalance, misalignment, looseness and pipe flow have so far been checked only in simulation.
- Without the bearing's size, it says "bearing wear" but not which part. Naming the part on CWRU was right 60% of the time; most misses are ball faults.
- Pipe flow needs calibration on your pipe. Readings from a 2-second clip wobble by roughly ±10%; average longer recordings.
- This is a screening tool. For safety-critical machines, get a vibration specialist.

## Project layout

```
thrumscope/     features.py  model.py  diagnose.py  flow.py  baseline.py  synth.py  io.py  cli.py  model.json
web/            index.html  thrumscope.js (port of the Python)  dist/index.html (single-file build)
dataset/        clips/*.wav  labels.csv  features.csv
hardware/       thrumscope_capture/ (ESP32 sketch)
tools/          build_dataset.py  train_eval.py  build_web.py  fetch_cwru.sh
tests/          pytest suite, including the Python/JavaScript parity test
docs/           RESULTS.md  results.json  hardware.md
```

## License

MIT. The CWRU bearing data is not included; `tools/fetch_cwru.sh` downloads it from a public mirror. Credit for that data belongs to the Case Western Reserve University Bearing Data Center.
