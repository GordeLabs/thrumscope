# Hardware

## Mounting matters more than the sensor

- Mount on metal, as close to the bearing as you can, on a flat spot. Painted covers and plastic guards hide bearing impacts.
- Glue beats tape: cyanoacrylate or two-part epoxy for a piezo disc; a strong magnet for an accelerometer board on steel.
- Point the sensitive axis radially at the shaft (horizontal radial usually shows imbalance best).
- On a pipe, clamp the piezo to bare pipe with a hose clamp, at least 10 pipe diameters away from valves and elbows if you can.
- Keep the cable still. A swinging cable makes low-frequency noise.

## Option A: piezo disc into a sound card (no soldering beyond two wires)

A 27 mm piezo buzzer disc (no driver circuit) to a USB sound card's mic input, or a phone's headset jack through a TRRS adapter. Put a 1 Mohm resistor across the disc. Record 5-10 s as WAV at 16 kHz or more with any recorder, or use the web demo's microphone button. Turn off noise suppression and automatic gain if the recorder has them.

## Option B: ESP32 + piezo, or ESP32 + ADXL345

Sketch: [`hardware/thrumscope_capture/thrumscope_capture.ino`](../hardware/thrumscope_capture/thrumscope_capture.ino). Choose the sensor with `#define SENSOR` at the top.

**Piezo on the ESP32 ADC (8 kHz):**

```
             3.3V
              |
            100k
              |
  piezo - ----+---- 10uF -- GND        (mid-rail bias, ~1.65 V)
              |
            100k
              |
             GND

  piezo + ---+--- 10k --- GPIO34 (ADC1)
             |
            1M
             |
           (to the mid-rail node)
```

The ESP32's ADC is not very linear, which matters little here: all Thrumscope features are relative.

**ADXL345 breakout on SPI (3.2 kHz, calibrated in g):** VCC 3.3V, GND, CS GPIO5, SDO GPIO19, SDA GPIO23, SCL GPIO18.

Flash with Arduino IDE or `arduino-cli` (ESP32 board package). Then:

```bash
pip install ".[record]"
thrumscope record --port /dev/ttyUSB0 --seconds 5 -o fan.wav       # COM3 on Windows
thrumscope analyze fan.wav --rpm 1450
```

Status: the sketch compiles for ESP32 (Arduino core 2.0.9) in both modes, and `thrumscope record` is tested against a simulated serial port. It has not been run on a physical board.

## Serial protocol

Send `R <seconds>\n` at 921600 baud. The board answers one line, then raw samples:

```
TS1 fs=<Hz> n=<samples> units=<g|arb> lsb=<units per count>
<n little-endian int16>
END
```

## Choosing a sample rate

| Want to detect | Needs |
|---|---|
| Imbalance, misalignment, looseness | 10x the running speed: 500 Hz is plenty for a 1500 RPM fan |
| Bearing wear | 4 kHz or more; bearing impacts ring at 2-7 kHz |
| Pipe flow | 1 kHz works; more is better |
