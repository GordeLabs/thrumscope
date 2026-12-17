/*
  Thrumscope capture sketch for ESP32 (Arduino core 2.x or 3.x).

  Records a burst of vibration and sends it over USB serial to
  `thrumscope record --port ...`, which saves a WAV you can analyze.

  Pick ONE sensor below.

  PIEZO (cheapest, best for bearings):
    27 mm piezo disc glued or clamped to the machine or pipe.
    Disc red  -> 1 Mohm to GND, and through a 10 kohm resistor to GPIO34
    Disc black-> mid-rail: two 100 kohm resistors from 3.3V and GND, with 10 uF to GND
    (the disc floats around 1.65 V so the ADC sees both swings; add 2x BAT54S
    clamps to 3.3V/GND if the machine can knock the disc hard)

  ADXL345 breakout on SPI (calibrated, in g):
    VCC 3.3V, GND, CS GPIO5, SDO/MISO GPIO19, SDA/MOSI GPIO23, SCL/SCK GPIO18

  Protocol: send "R <seconds>\n". The board answers one text line
    TS1 fs=<Hz> n=<samples> units=<g|arb> lsb=<units per count>
  then n little-endian int16 samples, then "\nEND\n".
*/
#include <Arduino.h>
#include <SPI.h>

#define SENSOR_PIEZO 1
#define SENSOR_ADXL345 2
#define SENSOR SENSOR_PIEZO  // <- choose

#if SENSOR == SENSOR_PIEZO
const int PIEZO_PIN = 34;     // ADC1 channel (works with Wi-Fi on)
const float FS = 8000.0f;     // Hz
const float MAX_SECONDS = 10;
#else
const int CS_PIN = 5;
const float FS = 3200.0f;     // ADXL345 maximum output data rate
const float MAX_SECONDS = 20;
const float LSB_G = 0.0039f;  // full-resolution mode, 3.9 mg/LSB
#endif

int16_t *buf = nullptr;
size_t bufLen = 0;

#if SENSOR == SENSOR_ADXL345
void adxlWrite(uint8_t reg, uint8_t v) {
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(reg & 0x3F);
  SPI.transfer(v);
  digitalWrite(CS_PIN, HIGH);
}
uint8_t adxlRead(uint8_t reg) {
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(0x80 | (reg & 0x3F));
  uint8_t v = SPI.transfer(0);
  digitalWrite(CS_PIN, HIGH);
  return v;
}
void adxlSetup() {
  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);
  SPI.begin(18, 19, 23, CS_PIN);
  SPI.beginTransaction(SPISettings(5000000, MSBFIRST, SPI_MODE3));
  adxlWrite(0x2D, 0x00);  // standby
  adxlWrite(0x31, 0x0B);  // full resolution, +-16 g
  adxlWrite(0x2C, 0x0F);  // 3200 Hz
  adxlWrite(0x38, 0x80);  // FIFO stream mode
  adxlWrite(0x2D, 0x08);  // measure
}
// Read one x,y,z sample from the FIFO and return Z. Mount the board with Z
// pointing radially at the shaft (or across the pipe).
int16_t adxlZ() {
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(0xC0 | 0x32);  // multi-byte read from DATAX0
  uint8_t b[6];
  for (int i = 0; i < 6; i++) b[i] = SPI.transfer(0);
  digitalWrite(CS_PIN, HIGH);
  return (int16_t)((b[5] << 8) | b[4]);
}
#endif

void setup() {
  Serial.begin(921600);
#if SENSOR == SENSOR_PIEZO
  analogReadResolution(12);
  analogSetPinAttenuation(PIEZO_PIN, ADC_11db);
#else
  adxlSetup();
  if (adxlRead(0x00) != 0xE5) Serial.println("# ADXL345 not found: check wiring");
#endif
  bufLen = (size_t)(FS * MAX_SECONDS);
  buf = (int16_t *)malloc(bufLen * sizeof(int16_t));
  while (!buf && bufLen > 1000) {  // not enough RAM: try smaller
    bufLen /= 2;
    buf = (int16_t *)malloc(bufLen * sizeof(int16_t));
  }
  Serial.printf("# Thrumscope capture ready, fs=%.0f Hz, max %u samples\n", FS, (unsigned)bufLen);
}

size_t capture(size_t n) {
#if SENSOR == SENSOR_PIEZO
  const uint32_t period = (uint32_t)(1000000.0f / FS);
  uint32_t next = micros();
  for (size_t i = 0; i < n; i++) {
    while ((int32_t)(micros() - next) < 0) {}
    next += period;
    buf[i] = (int16_t)(analogRead(PIEZO_PIN) - 2048);
  }
#else
  size_t i = 0;
  while (i < n) {
    uint8_t avail = adxlRead(0x39) & 0x3F;  // FIFO entries
    for (uint8_t k = 0; k < avail && i < n; k++) buf[i++] = adxlZ();
  }
#endif
  return n;
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (!line.startsWith("R")) return;
  float seconds = line.length() > 2 ? line.substring(2).toFloat() : 5.0f;
  size_t n = (size_t)(seconds * FS);
  if (n < 256) n = 256;
  if (n > bufLen) n = bufLen;
  capture(n);
#if SENSOR == SENSOR_PIEZO
  Serial.printf("TS1 fs=%.1f n=%u units=arb lsb=%.8f\n", FS, (unsigned)n, 1.0 / 2048.0);
#else
  Serial.printf("TS1 fs=%.1f n=%u units=g lsb=%.8f\n", FS, (unsigned)n, LSB_G);
#endif
  Serial.write((const uint8_t *)buf, n * sizeof(int16_t));  // ESP32 is little-endian
  Serial.print("\nEND\n");
}
