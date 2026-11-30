/*
 * CardioPatch — Standalone ESP32 + AD8232 BLE Test Sketch (Arduino IDE)
 *
 * Zero external libraries required (uses built-in ESP32 Arduino BLE stack).
 * Works with ESP32 DevKit V1, ESP32-S3, and ESP32-C3.
 * Pairs directly with the CardioPatch Web App ("Pair BLE" in Chrome/Edge).
 *
 * Serial Monitor Commands (115200 baud) to test without sensors attached:
 *   s = Synthetic Normal Sinus (72 BPM)
 *   p = Synthetic PVC / Ectopic Beat test
 *   t = Synthetic VTach (174 BPM) critical alert test
 *   r = Real AD8232 ADC input (default)
 *   h = Print help
 *
 * Phone BLE Injection (via CardioPatch Web App -> Device -> Phone -> ESP32 Test Data):
 *   Opcodes 0x05 (select source: 0=ADC, 1=BLE) and 0x06 (250 Hz 12-bit ADC burst injection)
 */

#include <Arduino.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <math.h>
#include <string.h>

// Set to 1 to boot directly in synthetic ECG test mode (no AD8232 needed)
#define START_IN_SIM_MODE 0

// ============================================================================
// Board-Aware Safe ADC1 & GPIO Pinout (3.3V ONLY — NEVER power AD8232 at 5V)
// ============================================================================
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  static const int PIN_ECG_ADC  = 4;   // ADC1_CH3
  static const int PIN_LO_PLUS  = 5;
  static const int PIN_LO_MINUS = 6;
  static const int PIN_SDN      = 7;   // Tie to 3.3V or GPIO
  static const int PIN_LED      = 48;  // Built-in LED (or 2)
#elif defined(CONFIG_IDF_TARGET_ESP32C3)
  static const int PIN_ECG_ADC  = 2;   // ADC1_CH2
  static const int PIN_LO_PLUS  = 4;
  static const int PIN_LO_MINUS = 5;
  static const int PIN_SDN      = 6;
  static const int PIN_LED      = 8;
#else
  // Standard ESP32 DevKit V1 (30/38-pin)
  static const int PIN_ECG_ADC  = 34;  // ADC1_CH6 (input-only, ideal for analog)
  static const int PIN_LO_PLUS  = 23;
  static const int PIN_LO_MINUS = 22;
  static const int PIN_SDN      = 26;
  static const int PIN_LED      = 2;   // On-board blue LED
#endif

// ============================================================================
// Shared BLE GATT UUIDs (Matches web/js/protocol.js)
// ============================================================================
#define BLE_NAME          "CardioPatch"
#define SERVICE_UUID      "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define CHAR_ECG_UUID     "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
#define CHAR_TEL_UUID     "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
#define CHAR_DIAG_UUID    "6e400004-b5a3-f393-e0a9-e50e24dcca9e"
#define CHAR_CMD_UUID     "6e400005-b5a3-f393-e0a9-e50e24dcca9e"

// ============================================================================
// Constants & Enumerations
// ============================================================================
static const int FS = 250;
static const uint32_t SAMPLE_PERIOD_US = 1000000UL / FS; // 4000 us
static const int RING_SIZE = 1024;
static const int RING_MASK = RING_SIZE - 1;
static const int BURST_LEN = 25;   // 100 ms per BLE ECG packet
static const int DIAG_PTS  = 150;  // Downsampled beat overlay points

enum SqaStatus   : uint8_t { SQA_CLEAN = 0, SQA_NOISY = 1, SQA_LEAD_OFF = 2 };
enum TriageState : uint8_t { TRIAGE_NORMAL = 0, TRIAGE_SUPPRESS = 1, TRIAGE_DEFER = 2, TRIAGE_RETAIN = 3 };
enum RhythmClass : uint8_t {
  RHYTHM_NSR = 0, RHYTHM_PVC = 1, RHYTHM_BIGEMINY = 2, RHYTHM_AFIB = 3,
  RHYTHM_VTACH = 4, RHYTHM_BRADY = 5, RHYTHM_TACHY = 6, RHYTHM_APB = 7,
  RHYTHM_LBBB = 8, RHYTHM_ST_DEV = 9, RHYTHM_ARTIFACT = 10
};

// ============================================================================
// Biquad IIR Filter
// ============================================================================
struct Biquad {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  float z1 = 0, z2 = 0;

  void setNotch(float fs, float f0, float q) {
    float w0 = 2.0f * (float)M_PI * f0 / fs;
    float alpha = sinf(w0) / (2.0f * q);
    float cosw = cosf(w0);
    float a0 = 1.0f + alpha;
    b0 = 1.0f / a0; b1 = (-2.0f * cosw) / a0; b2 = 1.0f / a0;
    a1 = (-2.0f * cosw) / a0; a2 = (1.0f - alpha) / a0;
    z1 = z2 = 0;
  }

  void setHighPass(float fs, float fc, float q = 0.70710678f) {
    float w0 = 2.0f * (float)M_PI * fc / fs;
    float alpha = sinf(w0) / (2.0f * q);
    float cosw = cosf(w0);
    float a0 = 1.0f + alpha;
    b0 = (1.0f + cosw) / (2.0f * a0);
    b1 = -(1.0f + cosw) / a0;
    b2 = (1.0f + cosw) / (2.0f * a0);
    a1 = (-2.0f * cosw) / a0;
    a2 = (1.0f - alpha) / a0;
    z1 = z2 = 0;
  }

  void setLowPass(float fs, float fc, float q = 0.70710678f) {
    float w0 = 2.0f * (float)M_PI * fc / fs;
    float alpha = sinf(w0) / (2.0f * q);
    float cosw = cosf(w0);
    float a0 = 1.0f + alpha;
    b0 = (1.0f - cosw) / (2.0f * a0);
    b1 = (1.0f - cosw) / a0;
    b2 = (1.0f - cosw) / (2.0f * a0);
    a1 = (-2.0f * cosw) / a0;
    a2 = (1.0f - alpha) / a0;
    z1 = z2 = 0;
  }

  float process(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

// ============================================================================
// BLE State & Packet Helpers
// ============================================================================
static BLECharacteristic* gCharEcg  = nullptr;
static BLECharacteristic* gCharTel  = nullptr;
static BLECharacteristic* gCharDiag = nullptr;
static volatile bool gBleConnected  = false;
static volatile uint8_t gPowerMode  = 1;     // 1=Live, 0=Low Power
static volatile float gTheta        = 0.085f; // Template MAE anomaly threshold

static volatile uint16_t gRetainedCnt   = 0;
static volatile uint16_t gDeferredCnt   = 0;
static volatile uint16_t gSuppressedCnt = 0;

// Synthetic / input source mode (0=real ADC, 1=NSR, 2=PVC, 3=VTach, 4=Phone BLE Injection)
static volatile int  simMode = START_IN_SIM_MODE ? 1 : 0;
static volatile bool gResetDetectorRequested = false;

static const size_t BLE_INJ_BUF_SIZE = 512;
static const size_t BLE_INJ_BUF_MASK = BLE_INJ_BUF_SIZE - 1;
static portMUX_TYPE gBleInjMux       = portMUX_INITIALIZER_UNLOCKED;
static uint16_t     gBleInjAdc[BLE_INJ_BUF_SIZE];
static uint8_t      gBleInjLo[BLE_INJ_BUF_SIZE];
static size_t       gBleInjHead      = 0;
static size_t       gBleInjTail      = 0;
static uint16_t     gBleInjLastAdc   = 2048;
static bool         gBleInjLastLo    = false;

static void bleInjClear() {
  portENTER_CRITICAL(&gBleInjMux);
  gBleInjHead = 0;
  gBleInjTail = 0;
  gBleInjLastAdc = 2048;
  gBleInjLastLo = false;
  portEXIT_CRITICAL(&gBleInjMux);
}

static void bleInjPushBatch(const uint8_t* payload, uint8_t count, bool leadOff) {
  portENTER_CRITICAL(&gBleInjMux);
  for (uint8_t i = 0; i < count; i++) {
    uint16_t v = (uint16_t)payload[i * 2] | ((uint16_t)payload[i * 2 + 1] << 8);
    if (v > 4095) v = 4095;
    gBleInjAdc[gBleInjHead & BLE_INJ_BUF_MASK] = v;
    gBleInjLo[gBleInjHead & BLE_INJ_BUF_MASK]  = leadOff ? 1 : 0;
    gBleInjHead++;
  }
  if ((gBleInjHead - gBleInjTail) > 400) {
    gBleInjTail = gBleInjHead - 400;
  }
  portEXIT_CRITICAL(&gBleInjMux);
}

static void bleInjPop(uint16_t& adcOut, bool& leadOffOut) {
  portENTER_CRITICAL(&gBleInjMux);
  if (gBleInjTail != gBleInjHead) {
    size_t idx = gBleInjTail & BLE_INJ_BUF_MASK;
    gBleInjLastAdc = gBleInjAdc[idx];
    gBleInjLastLo  = (gBleInjLo[idx] != 0);
    gBleInjTail++;
  }
  adcOut = gBleInjLastAdc;
  leadOffOut = gBleInjLastLo;
  portEXIT_CRITICAL(&gBleInjMux);
}

static inline void putU16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; }
static inline void putI16(uint8_t* p, int16_t v)  { putU16(p, (uint16_t)v); }
static inline void putU32(uint8_t* p, uint32_t v) {
  p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; p[3] = (v >> 24) & 0xFF;
}

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* /*pServer*/) override {
    gBleConnected = true;
    Serial.println("[BLE] Connected");
  }
  void onDisconnect(BLEServer* pServer) override {
    gBleConnected = false;
    if (simMode == 4) {
      simMode = 0;
      bleInjClear();
      gResetDetectorRequested = true;
      Serial.println("[MODE] BLE disconnected -> Reverted to Real AD8232 ADC");
    }
    Serial.println("[BLE] Disconnected — advertising");
    pServer->getAdvertising()->start();
  }
};

class CmdCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* pChar) override {
    // getData()/getLength() works across both ESP32 Arduino Core 2.x and 3.x
    const uint8_t* data = pChar->getData();
    size_t len = pChar->getLength();
    if (!data || len == 0) return;

    uint8_t cmd = data[0];
    if (cmd == 0x01 && len >= 2) {
      gPowerMode = (data[1] == 0) ? 0 : 1;
    } else if (cmd == 0x02 && len >= 3) {
      uint16_t th = (uint16_t)data[1] | ((uint16_t)data[2] << 8);
      gTheta = constrain((float)th / 10000.0f, 0.01f, 0.25f);
    } else if (cmd == 0x04) {
      gRetainedCnt = gDeferredCnt = gSuppressedCnt = 0;
    } else if (cmd == 0x05 && len >= 2) {
      if (data[1] == 1) {
        simMode = 4;
        bleInjClear();
        gResetDetectorRequested = true;
        Serial.println("[MODE] Phone BLE ECG Injection");
      } else {
        simMode = 0;
        bleInjClear();
        gResetDetectorRequested = true;
        Serial.println("[MODE] Real AD8232 ADC");
      }
    } else if (cmd == 0x06 && len >= 5) {
      bool leadOff = (data[1] & 0x01) != 0;
      uint8_t count = data[2];
      uint8_t avail = (uint8_t)((len - 3) / 2);
      if (count > avail) count = avail;
      if (count > 25) count = 25;
      if (simMode != 4) {
        simMode = 4;
        bleInjClear();
        gResetDetectorRequested = true;
      }
      if (count > 0) {
        bleInjPushBatch(data + 3, count, leadOff);
      }
    }
  }
};

// ============================================================================
// DSP, Pan-Tompkins, SQA & Template Anomaly Detector State
// ============================================================================
static Biquad fNotch, fHpf, fLpf, fHf, fQrsHpf, fQrsLpf;
static float filtRing[RING_SIZE];
static uint32_t sampleIdx = 0;

// Pan-Tompkins state
static float prevQrs = 0.0f;
static const int MWI_LEN = 30;
static float mwiBuf[MWI_LEN];
static int mwiIdx = 0;
static float mwiSum = 0.0f;
static float spki = 0.08f, npki = 0.005f;
static bool inPeak = false;
static float peakVal = 0.0f;
static uint32_t peakIdx = 0;
static int64_t lastRPeakIdx = -1000;
static const int REFRACTORY = 60; // 240 ms @ 250 Hz

// SQA state
static float sqaFiltE = 0.05f, sqaHfE = 0.0f, sqaSatE = 0.0f;
static int leadOffCount = 0;
static uint8_t sqaStatus = SQA_CLEAN;
static uint8_t sqaScore  = 98;

// Beat / HRV / Template state
static uint16_t beatId = 0;
static uint16_t rrHist[12];
static int rrHistCount = 0;
static uint16_t lastRrMs = 833;
static float currentHrBpm = 72.0f;
static uint16_t hrvRmssdMs = 32;
static float lastMae = 0.015f;
static uint16_t lastLatUs = 250;
static uint8_t lastTriage = TRIAGE_NORMAL;
static uint8_t lastRhythm = RHYTHM_NSR;
static uint16_t lastRpaUv = 1100;

static float normTemplate[DIAG_PTS];
static int templateBeats = 0;

// Synthetic test generator phase state
static float simPhase = 0.0f;
static uint32_t simBeat = 0;

static float gauss(float x, float mu, float sig, float amp) {
  float z = (x - mu) / sig;
  return amp * expf(-0.5f * z * z);
}

static uint16_t nextSimAdcSample() {
  float hr = (simMode == 3) ? 174.0f : 72.0f;
  float rr = 60.0f / hr;
  if (simMode == 2 && (simBeat % 4 == 0)) rr *= 0.70f;
  simPhase += (1.0f / FS) / rr;
  if (simPhase >= 1.0f) {
    simPhase -= 1.0f;
    simBeat++;
  }

  float p = simPhase;
  float dR = (p > 0.5f) ? (p - 1.0f) : p;
  float mv = 0.0f;

  if (simMode == 3) { // VTach
    mv = gauss(dR, 0.0f, 0.075f, 1.1f) + gauss(p, 0.28f, 0.11f, -0.7f);
  } else if (simMode == 2 && (simBeat % 4 == 0)) { // PVC
    mv = gauss(dR, 0.0f, 0.036f, 1.1f) + gauss(dR, 0.055f, 0.042f, -0.8f) + gauss(p, 0.28f, 0.085f, -0.45f);
  } else { // NSR
    mv = gauss(p, 0.83f, 0.031f, 0.14f)
       + gauss(dR, -0.027f, 0.0085f, -0.10f)
       + gauss(dR, 0.0f, 0.0125f, 1.15f)
       + gauss(dR, 0.027f, 0.0105f, -0.24f)
       + gauss(p, 0.33f, 0.058f, 0.30f);
  }
  int adc = (int)lroundf(2048.0f + mv * 600.0f);
  return (uint16_t)constrain(adc, 0, 4095);
}

static void sendTelemetryPacket() {
  if (!gBleConnected || !gCharTel) return;
  uint8_t pkt[32];
  memset(pkt, 0, sizeof(pkt));
  pkt[0] = 0x02;
  pkt[1] = sqaStatus;
  pkt[2] = sqaScore;
  pkt[3] = 100; // USB / Battery placeholder
  putU16(pkt + 4,  (uint16_t)lroundf(currentHrBpm * 10.0f));
  putU16(pkt + 8,  lastRrMs);
  putU16(pkt + 10, hrvRmssdMs);
  pkt[15] = gPowerMode;
  putU16(pkt + 16, lastLatUs);
  putU16(pkt + 18, (uint16_t)lroundf(fminf(6.5f, lastMae) * 10000.0f));
  putU16(pkt + 20, (uint16_t)lroundf(fminf(6.5f, gTheta) * 10000.0f));
  pkt[22] = lastTriage;
  pkt[23] = lastRhythm;
  putU16(pkt + 24, lastRpaUv);
  putU16(pkt + 26, gRetainedCnt);
  putU16(pkt + 28, gDeferredCnt);
  putU16(pkt + 30, gSuppressedCnt);
  gCharTel->setValue(pkt, sizeof(pkt));
  gCharTel->notify();
}

static void sendDiagPacket(const uint8_t* in150, const uint8_t* rec150) {
  if (!gBleConnected || !gCharDiag) return;
  uint8_t pkt[16 + DIAG_PTS * 2];
  pkt[0] = 0x03;
  pkt[1] = lastTriage;
  pkt[2] = lastRhythm;
  pkt[3] = sqaScore;
  putU16(pkt + 4,  beatId);
  putU16(pkt + 6,  lastRrMs);
  putU16(pkt + 8,  (uint16_t)lroundf(fminf(6.5f, lastMae) * 10000.0f));
  putU16(pkt + 10, (uint16_t)lroundf(fminf(6.5f, gTheta) * 10000.0f));
  putU16(pkt + 12, lastLatUs);
  putU16(pkt + 14, (uint16_t)lroundf(currentHrBpm * 10.0f));
  memcpy(pkt + 16, in150, DIAG_PTS);
  memcpy(pkt + 16 + DIAG_PTS, rec150, DIAG_PTS);
  gCharDiag->setValue(pkt, sizeof(pkt));
  gCharDiag->notify();
}

static void processCompletedBeat(uint32_t startIdx, uint32_t endIdx, float rPeakMv) {
  uint32_t rrSamples = endIdx - startIdx;
  if (rrSamples < 50 || rrSamples > 625) return;

  uint32_t t0 = micros();
  beatId++;
  lastRrMs = (uint16_t)((rrSamples * 1000UL) / FS);
  lastRpaUv = (uint16_t)constrain(lroundf(rPeakMv * 1000.0f), 0L, 65535L);

  if (rrHistCount < 12) {
    rrHist[rrHistCount++] = lastRrMs;
  } else {
    memmove(rrHist, rrHist + 1, sizeof(uint16_t) * 11);
    rrHist[11] = lastRrMs;
  }

  // Median of last 5 R-R for stable BPM + RMSSD + CV
  int nMed = min(rrHistCount, 5);
  uint16_t tmp[5];
  for (int i = 0; i < nMed; i++) tmp[i] = rrHist[rrHistCount - nMed + i];
  for (int i = 0; i < nMed - 1; i++) {
    for (int j = i + 1; j < nMed; j++) {
      if (tmp[j] < tmp[i]) { uint16_t t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; }
    }
  }
  uint16_t medRr = max((uint16_t)240, tmp[nMed / 2]);
  currentHrBpm = 60000.0f / (float)medRr;

  float meanRr = 0.0f;
  for (int i = 0; i < rrHistCount; i++) meanRr += rrHist[i];
  meanRr /= (float)rrHistCount;

  float var = 0.0f, rmssdSum = 0.0f;
  for (int i = 0; i < rrHistCount; i++) {
    float d = rrHist[i] - meanRr;
    var += d * d;
    if (i > 0) {
      float dr = (float)rrHist[i] - (float)rrHist[i - 1];
      rmssdSum += dr * dr;
    }
  }
  float rrCv = sqrtf(var / (float)rrHistCount) / fmaxf(1.0f, meanRr);
  if (rrHistCount > 1) hrvRmssdMs = (uint16_t)lroundf(sqrtf(rmssdSum / (float)(rrHistCount - 1)));

  // Resample R-R to 150 normalized points
  static float seg[DIAG_PTS];
  float minV = 1e9f, maxV = -1e9f;
  for (int i = 0; i < DIAG_PTS; i++) {
    float pos = (float)startIdx + ((float)i * (float)(rrSamples - 1)) / (float)(DIAG_PTS - 1);
    uint32_t i0 = (uint32_t)pos;
    float frac = pos - (float)i0;
    float v0 = filtRing[i0 & RING_MASK];
    float v1 = filtRing[(i0 + 1) & RING_MASK];
    float v = v0 + frac * (v1 - v0);
    seg[i] = v;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  float span = fmaxf(1e-4f, maxV - minV);
  for (int i = 0; i < DIAG_PTS; i++) seg[i] = (seg[i] - minV) / span;

  static uint8_t in150[DIAG_PTS], rec150[DIAG_PTS];
  for (int i = 0; i < DIAG_PTS; i++) in150[i] = (uint8_t)constrain(lroundf(seg[i] * 255.0f), 0L, 255L);

  if (sqaStatus != SQA_CLEAN) {
    lastTriage = TRIAGE_SUPPRESS;
    lastRhythm = RHYTHM_ARTIFACT;
    gSuppressedCnt++;
    for (int i = 0; i < DIAG_PTS; i++) rec150[i] = (uint8_t)constrain(lroundf(normTemplate[i] * 255.0f), 0L, 255L);
    sendDiagPacket(in150, rec150);
    return;
  }

  // Learn normal beat template on first 6 clean beats; refine slowly on normal beats
  if (templateBeats < 6) {
    float w = 1.0f / (float)(templateBeats + 1);
    for (int i = 0; i < DIAG_PTS; i++) {
      normTemplate[i] = (1.0f - w) * normTemplate[i] + w * seg[i];
    }
    templateBeats++;
  }

  // Compute MAE against baseline template
  float mae = 0.0f;
  for (int i = 0; i < DIAG_PTS; i++) mae += fabsf(seg[i] - normTemplate[i]);
  mae /= (float)DIAG_PTS;
  lastMae = mae;

  // Slowly adapt template if beat closely matches normal morphology
  if (mae < gTheta * 0.75f && currentHrBpm >= 52.0f && currentHrBpm <= 115.0f) {
    for (int i = 0; i < DIAG_PTS; i++) {
      normTemplate[i] = 0.95f * normTemplate[i] + 0.05f * seg[i];
    }
  }
  for (int i = 0; i < DIAG_PTS; i++) {
    rec150[i] = (uint8_t)constrain(lroundf(normTemplate[i] * 255.0f), 0L, 255L);
  }

  // Classify & 3-Way Triage
  bool aeAnom = (templateBeats >= 4) && (mae > gTheta);
  bool irregular = (rrHistCount >= 5) && (rrCv > 0.15f);
  bool premature = (rrHistCount >= 3) && (lastRrMs < meanRr * 0.80f);

  RhythmClass rCls = RHYTHM_NSR;
  TriageState tri  = TRIAGE_NORMAL;

  if (currentHrBpm >= 150.0f) {
    rCls = RHYTHM_VTACH;
    tri  = TRIAGE_RETAIN;
    gRetainedCnt++;
  } else if (currentHrBpm <= 49.0f) {
    rCls = RHYTHM_BRADY;
    tri  = (rrHistCount >= 3) ? TRIAGE_RETAIN : TRIAGE_DEFER;
    if (tri == TRIAGE_RETAIN) gRetainedCnt++; else gDeferredCnt++;
  } else if (irregular && currentHrBpm > 88.0f) {
    rCls = RHYTHM_AFIB;
    tri  = TRIAGE_RETAIN;
    gRetainedCnt++;
  } else if (aeAnom) {
    rCls = RHYTHM_PVC;
    tri  = TRIAGE_DEFER;
    gDeferredCnt++;
  } else if (currentHrBpm >= 122.0f) {
    rCls = RHYTHM_TACHY;
    tri  = TRIAGE_DEFER;
    gDeferredCnt++;
  } else if (premature) {
    rCls = RHYTHM_APB;
    tri  = TRIAGE_DEFER;
    gDeferredCnt++;
  }

  lastRhythm = rCls;
  lastTriage = tri;
  lastLatUs  = (uint16_t)min(65535UL, (unsigned long)(micros() - t0));

  digitalWrite(PIN_LED, (tri == TRIAGE_RETAIN) ? HIGH : LOW);

  if (gPowerMode == 1 || tri == TRIAGE_RETAIN || tri == TRIAGE_DEFER || (beatId % 5 == 0)) {
    sendDiagPacket(in150, rec150);
  }
}

static void handleSerialCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == 's' || c == 'S') {
      simMode = 1;
      Serial.println("[MODE] Synthetic NSR (72 BPM)");
    } else if (c == 'p' || c == 'P') {
      simMode = 2;
      Serial.println("[MODE] Synthetic PVC Ectopy");
    } else if (c == 't' || c == 'T') {
      simMode = 3;
      Serial.println("[MODE] Synthetic VTach (174 BPM)");
    } else if (c == 'r' || c == 'R') {
      simMode = 0;
      Serial.println("[MODE] Real AD8232 ADC");
    } else if (c == 'h' || c == 'H') {
      Serial.println("Commands: [r] Real AD8232  [s] Sim NSR  [p] Sim PVC  [t] Sim VTach");
    }
  }
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG_ADC, ADC_11db);

  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  pinMode(PIN_SDN, OUTPUT);
  digitalWrite(PIN_SDN, HIGH);
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, LOW);

  fNotch.setNotch(FS, 50.0f, 12.0f);
  fHpf.setHighPass(FS, 0.5f);
  fLpf.setLowPass(FS, 40.0f);
  fHf.setHighPass(FS, 38.0f);
  fQrsHpf.setHighPass(FS, 5.0f);
  fQrsLpf.setLowPass(FS, 18.0f);

  // BLE Setup
  BLEDevice::init(BLE_NAME);
  BLEDevice::setMTU(512);
  BLEServer* server = BLEDevice::createServer();
  server->setCallbacks(new ServerCallbacks());

  BLEService* svc = server->createService(SERVICE_UUID);
  gCharEcg = svc->createCharacteristic(CHAR_ECG_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  gCharEcg->addDescriptor(new BLE2902());

  gCharTel = svc->createCharacteristic(CHAR_TEL_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  gCharTel->addDescriptor(new BLE2902());

  gCharDiag = svc->createCharacteristic(CHAR_DIAG_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  gCharDiag->addDescriptor(new BLE2902());

  BLECharacteristic* cCmd = svc->createCharacteristic(
    CHAR_CMD_UUID,
    BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR
  );
  cCmd->setCallbacks(new CmdCallbacks());

  svc->start();
  BLEAdvertising* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SERVICE_UUID);
  adv->setScanResponse(true);
  BLEDevice::startAdvertising();

  Serial.println("CardioPatch Ready. Advertising BLE as 'CardioPatch'.");
  Serial.println("Serial commands: [r] Real AD8232  [s] Sim NSR  [p] Sim PVC  [t] Sim VTach");
}

void loop() {
  static uint32_t nextUs = micros();
  static int16_t burstUv[BURST_LEN];
  static uint8_t burstIdx = 0;
  static uint32_t burstStart = 0;
  static uint16_t telDiv = 0;
  static uint16_t logDiv = 0;

  handleSerialCommands();

  // Wait for exact 250 Hz tick
  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextUs) < 0) {
    delayMicroseconds(100);
    return;
  }
  nextUs += SAMPLE_PERIOD_US;
  if ((int32_t)(micros() - nextUs) > 20000) {
    nextUs = micros() + SAMPLE_PERIOD_US;
  }

  // Reset detector/template state safely on main loop when switching input source
  if (gResetDetectorRequested) {
    gResetDetectorRequested = false;
    templateBeats = 0;
    memset(normTemplate, 0, sizeof(normTemplate));
    rrHistCount = 0;
    leadOffCount = 0;
    sqaFiltE = 0.05f;
    sqaHfE = 0.0f;
    sqaSatE = 0.0f;
    sqaStatus = SQA_CLEAN;
    sqaScore = 98;
    spki = 0.08f;
    npki = 0.005f;
    inPeak = false;
    lastRPeakIdx = (int64_t)sampleIdx;
    gRetainedCnt = gDeferredCnt = gSuppressedCnt = 0;
    lastTriage = TRIAGE_NORMAL;
    lastRhythm = RHYTHM_NSR;
    burstIdx = 0;
  }

  // Acquire 12-bit sample
  bool hwLeadOff = false;
  uint16_t adc = 2048;
  if (simMode == 4) {
    bleInjPop(adc, hwLeadOff);
  } else if (simMode == 0) {
    hwLeadOff = (digitalRead(PIN_LO_PLUS) == HIGH) || (digitalRead(PIN_LO_MINUS) == HIGH);
    adc = (uint16_t)analogRead(PIN_ECG_ADC);
  } else {
    adc = nextSimAdcSample();
  }

  float rawMv = ((float)adc - 2048.0f) / 600.0f;
  float notched = fNotch.process(rawMv);
  float filtMv = fLpf.process(fHpf.process(notched));

  sampleIdx++;
  filtRing[sampleIdx & RING_MASK] = filtMv;

  // SQA gate
  float hf = fHf.process(notched);
  float fe = filtMv * filtMv, he = hf * hf;
  sqaFiltE = (fe > sqaFiltE ? 0.975f : 0.995f) * sqaFiltE + (fe > sqaFiltE ? 0.025f : 0.005f) * fe;
  sqaHfE   = (he > sqaHfE   ? 0.960f : 0.995f) * sqaHfE   + (he > sqaHfE   ? 0.040f : 0.005f) * he;
  bool sat = (adc <= 40 || adc >= 4055 || fabsf(notched) > 2.4f);
  sqaSatE  = 0.96f * sqaSatE + 0.04f * (sat ? 1.0f : 0.0f);

  if (hwLeadOff) leadOffCount = min(250, leadOffCount + 2);
  else leadOffCount = max(0, leadOffCount - 3);

  if (leadOffCount > 40) {
    sqaStatus = SQA_LEAD_OFF;
    sqaScore  = 0;
  } else {
    float sigRms = sqrtf(fmaxf(1e-6f, sqaFiltE));
    float hfRms  = sqrtf(fmaxf(0.0f, sqaHfE));
    float score  = 100.0f;
    float hfRatio = hfRms / fmaxf(0.08f, sigRms);
    if (hfRatio > 0.45f) score -= min(70.0f, (hfRatio - 0.45f) * 110.0f);
    if (sqaSatE > 0.08f) score -= min(75.0f, sqaSatE * 220.0f);
    if (sigRms < 0.04f)  score -= 75.0f;
    if (sigRms > 0.85f)  score -= min(70.0f, (sigRms - 0.85f) * 100.0f);
    sqaScore  = (uint8_t)constrain(lroundf(score), 0L, 100L);
    sqaStatus = (sqaScore < 58) ? SQA_NOISY : SQA_CLEAN;
  }

  // Pan-Tompkins R-Peak Detection
  float qrsBp = fQrsLpf.process(fQrsHpf.process(filtMv));
  float deriv = qrsBp - prevQrs;
  prevQrs = qrsBp;
  float sq = deriv * deriv;

  mwiSum -= mwiBuf[mwiIdx];
  mwiBuf[mwiIdx] = sq;
  mwiSum += sq;
  mwiIdx = (mwiIdx + 1) % MWI_LEN;
  float mwi = mwiSum / (float)MWI_LEN;

  float thresh = npki + 0.22f * (spki - npki);
  bool peakPassed = inPeak && (mwi < peakVal * 0.65f || (sampleIdx - peakIdx) >= 14);

  if (mwi > thresh && !peakPassed && ((int64_t)sampleIdx - lastRPeakIdx) > REFRACTORY) {
    if (!inPeak) { inPeak = true; peakVal = mwi; peakIdx = sampleIdx; }
    else if (mwi > peakVal) { peakVal = mwi; peakIdx = sampleIdx; }
  } else if (inPeak) {
    inPeak = false;
    spki = 0.125f * peakVal + 0.875f * spki;

    uint32_t bestIdx = peakIdx;
    float bestAmp = -1e9f;
    for (uint32_t d = 0; d <= 34; d++) {
      if (peakIdx < d) break;
      int64_t idx = (int64_t)(peakIdx - d);
      if (idx <= lastRPeakIdx) break;
      float v = filtRing[(uint32_t)idx & RING_MASK];
      if (v > bestAmp) { bestAmp = v; bestIdx = (uint32_t)idx; }
    }

    if (((int64_t)bestIdx - lastRPeakIdx) >= REFRACTORY) {
      if (lastRPeakIdx > 0) {
        processCompletedBeat((uint32_t)lastRPeakIdx, bestIdx, bestAmp);
      }
      lastRPeakIdx = (int64_t)bestIdx;
    }
  } else {
    npki = 0.125f * mwi + 0.875f * npki;
    spki = fmaxf(npki * 2.2f, spki * 0.9992f);
  }

  // Buffer 25-sample ECG BLE burst (100 ms)
  if (burstIdx == 0) burstStart = sampleIdx;
  burstUv[burstIdx++] = (int16_t)constrain(lroundf(filtMv * 1000.0f), -32767L, 32767L);
  if (burstIdx >= BURST_LEN) {
    if (gBleConnected && gCharEcg && (gPowerMode == 1 || lastTriage == TRIAGE_RETAIN)) {
      uint8_t pkt[6 + BURST_LEN * 2];
      pkt[0] = 0x01;
      pkt[1] = BURST_LEN;
      putU32(pkt + 2, burstStart);
      for (int i = 0; i < BURST_LEN; i++) putI16(pkt + 6 + i * 2, burstUv[i]);
      gCharEcg->setValue(pkt, sizeof(pkt));
      gCharEcg->notify();
    }
    burstIdx = 0;
  }

  // 2 Hz BLE Telemetry
  if (++telDiv >= FS / 2) {
    telDiv = 0;
    sendTelemetryPacket();
  }

  // 1 Hz Serial Status
  if (++logDiv >= FS) {
    logDiv = 0;
    const char* srcStr = (simMode == 4) ? "BLE_INJ" : (simMode == 0 ? "ADC" : "SIM");
    Serial.printf("SRC=%s | HR=%.0f BPM | RR=%u ms | SQA=%u%% | MAE=%.3f | TRI=%u | RHY=%u | BLE=%s\n",
      srcStr, currentHrBpm, lastRrMs, sqaScore, lastMae, lastTriage, lastRhythm,
      gBleConnected ? "Connected" : "Waiting");
  }
}
