#pragma once
#include <stdint.h>

// ============================================================================
// ESP32-S3 2-Lead Wearable Chest Patch Hardware Pinout (AD8232 / MAX30003 AFE)
// ============================================================================
#ifdef BOARD_XIAO_ESP32S3
// Seeed Studio XIAO ESP32S3 / XIAO ESP32S3 Plus (all on right-side row: GND, 3V3, D10, D9, D8, D7)
static constexpr int PIN_ECG_ADC        = 9;   // D10 (GPIO 9, ADC1_CH8): AD8232 OUTPUT
static constexpr int PIN_LEAD_OFF_MINUS = 8;   // D9  (GPIO 8): AD8232 LO-
static constexpr int PIN_LEAD_OFF_PLUS  = 7;   // D8  (GPIO 7): AD8232 LO+
static constexpr int PIN_AFE_SDN        = -1;  // AD8232 SDN not connected to a GPIO
static constexpr int PIN_BATTERY_ADC    = -1;  // No external battery voltage divider wired
static constexpr int PIN_STATUS_LED     = 21;  // XIAO ESP32S3 built-in user LED (active LOW)
static constexpr int STATUS_LED_ON      = 0;
static constexpr int STATUS_LED_OFF     = 1;
#else
// ESP32-S3-DevKitC-1-N8
static constexpr int PIN_ECG_ADC        = 4;   // ADC1_CH3: Unipolar 0-3.3V conditioned ECG output
static constexpr int PIN_LEAD_OFF_PLUS  = 5;   // AD8232 LO+ digital comparator
static constexpr int PIN_LEAD_OFF_MINUS = 6;   // AD8232 LO- digital comparator
static constexpr int PIN_AFE_SDN        = 7;   // Active-low AFE shutdown for deep sleep
static constexpr int PIN_BATTERY_ADC    = 8;   // 1:2 resistive divider from 3.7V Li-Po cell
static constexpr int PIN_STATUS_LED     = 48;  // DevKitC-1 on-board status / alarm LED
static constexpr int STATUS_LED_ON      = 1;
static constexpr int STATUS_LED_OFF     = 0;
#endif

// ============================================================================
// Signal Acquisition & TinyML Constants
// ============================================================================
static constexpr int   ECG_SAMPLE_RATE_HZ   = 250;
static constexpr int   ECG_SAMPLE_PERIOD_US = 1000000 / ECG_SAMPLE_RATE_HZ; // 4000 us
static constexpr int   ECG_RING_SIZE        = 1024;
static constexpr int   ECG_RING_MASK        = ECG_RING_SIZE - 1;
static constexpr int   ECG_SEGMENT_LEN      = 300; // Resampled R-to-R segment length
static constexpr int   ECG_DIAG_POINTS      = 150; // Downsampled overlay for BLE MTU
static constexpr int   ECG_BURST_SAMPLES    = 25;  // 100 ms burst @ 250 Hz
static constexpr float ADC_MID_RAIL         = 2048.0f;
static constexpr float ADC_LSB_PER_MV       = 600.0f;

// ============================================================================
// BLE 5.0 GATT Service & Characteristic UUIDs (CardioPatch-S3)
// Shared identically with web/js/transport.js and testbench/server.mjs
// ============================================================================
static constexpr const char* BLE_DEVICE_NAME    = "CardioPatch-S3";
static constexpr const char* BLE_SVC_UUID       = "6e400001-b5a3-f393-e0a9-e50e24dcca9e";
static constexpr const char* BLE_CHAR_ECG_UUID  = "6e400002-b5a3-f393-e0a9-e50e24dcca9e";
static constexpr const char* BLE_CHAR_TEL_UUID  = "6e400003-b5a3-f393-e0a9-e50e24dcca9e";
static constexpr const char* BLE_CHAR_DIAG_UUID = "6e400004-b5a3-f393-e0a9-e50e24dcca9e";
static constexpr const char* BLE_CHAR_CMD_UUID  = "6e400005-b5a3-f393-e0a9-e50e24dcca9e";

// ============================================================================
// Shared Enumerations
// ============================================================================
enum SqaStatus : uint8_t {
  SQA_CLEAN    = 0,
  SQA_NOISY    = 1,
  SQA_LEAD_OFF = 2
};

enum TriageState : uint8_t {
  TRIAGE_NORMAL = 0, // Normal Sinus / clean or unflagged segment
  TRIAGE_DEFER  = 2, // Detected anomaly (PVC, APB, LBBB, ST-Dev, Tachy)
  TRIAGE_RETAIN = 3  // Critical arrhythmia (VTach, AFib, Bigeminy, sustained Brady)
};

enum RhythmClass : uint8_t {
  RHYTHM_NSR      = 0, // Normal Sinus Rhythm
  RHYTHM_SLOW     = 1, // Bradycardia (<= 52 BPM)
  RHYTHM_FAST     = 2, // Tachycardia (>= 120 BPM)
  RHYTHM_IRREG    = 3, // Atrial Fibrillation / Irregular Rhythm
  RHYTHM_EXTRA    = 4, // Premature / Ectopic Beats (PVC / PAC / Bigeminy)
  RHYTHM_WIDE     = 5, // Wide QRS / Bundle Branch Block / Paced
  RHYTHM_ARTIFACT = 6  // Motion / Lead-Off Noise
};

enum PowerMode : uint8_t {
  POWER_EVENT_BURST = 0, // Low-power 24/7 mode: BLE bursts on anomaly/telemetry only
  POWER_LIVE_STREAM = 1  // Continuous 250 Hz ECG waveform BLE streaming
};

// FreeRTOS Queue payload passed from Core 0 (DSP) -> Core 1 (TinyML)
struct RrSegmentMsg {
  uint32_t beatId;
  uint32_t endSampleIdx;
  uint16_t rrMs;
  float    rPeakAmpMv;
  uint8_t  sqaStatus;
  uint8_t  sqaScore;
  bool     segmentCorrupted;
  float    seg300[ECG_SEGMENT_LEN];
};

// Beat diagnostic event produced by Core 1 for BLE notification
struct BeatDiagEvent {
  uint16_t beatId;
  uint16_t rrMs;
  uint16_t hrBpmX10;
  uint16_t maeX10000;
  uint16_t thetaX10000;
  uint16_t inferLatencyUs;
  uint8_t  triageState;
  uint8_t  rhythmClass;
  uint8_t  sqaScore;
  uint8_t  input150[ECG_DIAG_POINTS];
  uint8_t  recon150[ECG_DIAG_POINTS];
};
