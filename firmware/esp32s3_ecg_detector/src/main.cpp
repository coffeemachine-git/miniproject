/**
 * ESP32-S3 Wearable 2-Lead Continuous Chest ECG Detector
 * Dual-Core FreeRTOS Implementation (Synopsis Section 3.1 & Figure 2a):
 *   - Core 0 (dsp_acquisition_task): 250 Hz SAR ADC sampling, 50 Hz Notch, 0.5-40 Hz Bandpass,
 *                                    SQA motion-artifact gate, Pan-Tompkins R-peak & BLE burst TX
 *   - Core 1 (tinyml_inference_task): 300-sample INT8 Quantized DNN Autoencoder (~9 ms) & 3-Way Alarm Triage
 */

#include <Arduino.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>

#include "detector/ecg_config.h"
#include "detector/dsp_pipeline.h"
#ifdef USE_ESPDL_MODEL
#include "detector/autoencoder_espdl.h"
#else
#include "detector/autoencoder_int8.h"
#endif
#include "detector/alarm_triage.h"
#include "ble_telemetry.h"
#include "wifi_web_server.h"

static EcgDspPipeline        gDsp;
#ifdef USE_ESPDL_MODEL
static EspdlAutoencoder      gAutoencoder;
#else
static Int8Autoencoder       gAutoencoder;
#endif
static AlarmTriageEngine     gTriage;
static BleTelemetryServer    gBle;
static WifiWebServer         gWifi;

static QueueHandle_t gSegmentQueue = nullptr;
static volatile PowerMode gPowerMode = POWER_LIVE_STREAM;
static volatile float     gLastMae   = 0.01f;
static volatile uint16_t  gLastLatUs = 9000;
static volatile uint16_t  gLastRpaUv = 1000;

enum InputSource : uint8_t {
  INPUT_HW_ADC     = 0,
  INPUT_BLE_INJECT = 1
};

static volatile InputSource gInputSource       = INPUT_HW_ADC;
static volatile bool        gResetDspRequested = false;

static constexpr size_t BLE_INJ_BUF_SIZE = 512;
static constexpr size_t BLE_INJ_BUF_MASK = BLE_INJ_BUF_SIZE - 1;
static portMUX_TYPE     gBleInjMux       = portMUX_INITIALIZER_UNLOCKED;
static uint16_t         gBleInjAdc[BLE_INJ_BUF_SIZE];
static uint8_t          gBleInjLo[BLE_INJ_BUF_SIZE];
static size_t           gBleInjHead      = 0;
static size_t           gBleInjTail      = 0;
static uint16_t         gBleInjLastAdc   = 2048;
static bool             gBleInjLastLo    = false;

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
  for (uint8_t i = 0; i < count; ++i) {
    uint16_t v = static_cast<uint16_t>(payload[i * 2]) |
                 (static_cast<uint16_t>(payload[i * 2 + 1]) << 8);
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

static uint8_t readBatteryPercent() {
  int raw = analogRead(PIN_BATTERY_ADC);
  // 1:2 voltage divider on 3.7V Li-Po (3.3V empty -> 4.2V full)
  float vBat = (static_cast<float>(raw) / 4095.0f) * 3.3f * 2.0f;
  float pct = (vBat - 3.3f) / (4.2f - 3.3f) * 100.0f;
  if (pct < 0.0f) pct = 0.0f;
  if (pct > 100.0f) pct = 100.0f;
  return static_cast<uint8_t>(lroundf(pct));
}

static void handleBleCommand(const uint8_t* data, size_t len) {
  if (len == 0) return;
  uint8_t cmd = data[0];
  if (cmd == 0x01 && len >= 2) {
    gPowerMode = (data[1] == 0) ? POWER_EVENT_BURST : POWER_LIVE_STREAM;
  } else if (cmd == 0x02 && len >= 3) {
    uint16_t thetaX10000 = static_cast<uint16_t>(data[1]) | (static_cast<uint16_t>(data[2]) << 8);
    gAutoencoder.setTheta(static_cast<float>(thetaX10000) / 10000.0f);
  } else if (cmd == 0x04) {
    gTriage.resetCounters();
  } else if (cmd == 0x05 && len >= 2) {
    gInputSource = (data[1] == 1) ? INPUT_BLE_INJECT : INPUT_HW_ADC;
    bleInjClear();
    gResetDspRequested = true;
    Serial.printf("[CardioPatch-S3] Input source -> %s\n",
      (gInputSource == INPUT_BLE_INJECT) ? "BLE_INJ" : "HW_ADC");
  } else if (cmd == 0x06 && len >= 5) {
    bool leadOff = (data[1] & 0x01) != 0;
    uint8_t count = data[2];
    uint8_t avail = static_cast<uint8_t>((len - 3) / 2);
    if (count > avail) count = avail;
    if (count > 25) count = 25;
    if (gInputSource != INPUT_BLE_INJECT) {
      gInputSource = INPUT_BLE_INJECT;
      bleInjClear();
      gResetDspRequested = true;
    }
    if (count > 0) {
      bleInjPushBatch(data + 3, count, leadOff);
    }
  }
}

static void handleClientDisconnect() {
  if (!gBle.isConnected() && !gWifi.isConnected() && gInputSource == INPUT_BLE_INJECT) {
    gInputSource = INPUT_HW_ADC;
    bleInjClear();
    gResetDspRequested = true;
    Serial.println("[CardioPatch-S3] Client disconnected -> Input source reverted to HW_ADC");
  }
}

// ============================================================================
// CORE 0 TASK: 250 Hz Acquisition, Digital Filtering, SQA & BLE Telemetry TX
// ============================================================================
static void dspAcquisitionTask(void* /*pv*/) {
  int16_t burstUv[ECG_BURST_SAMPLES];
  uint8_t burstIdx = 0;
  uint32_t burstStartSample = 0;
  uint32_t telemetryDivider = 0;
  uint32_t logDivider = 0;

  int64_t nextSampleUs = esp_timer_get_time();

  for (;;) {
    // Wait until exact 4000 us (250 Hz) tick
    int64_t nowUs = esp_timer_get_time();
    if (nowUs < nextSampleUs) {
      int64_t waitUs = nextSampleUs - nowUs;
      if (waitUs > 1000) {
        vTaskDelay(pdMS_TO_TICKS(waitUs / 1000));
      }
      while (esp_timer_get_time() < nextSampleUs) {
        taskYIELD();
      }
    }
    nextSampleUs += ECG_SAMPLE_PERIOD_US;
    if (esp_timer_get_time() - nextSampleUs > 20000) {
      nextSampleUs = esp_timer_get_time() + ECG_SAMPLE_PERIOD_US;
    }

    if (gResetDspRequested) {
      gResetDspRequested = false;
      gDsp.init();
      burstIdx = 0;
    }

    uint16_t adcVal = 2048;
    bool hwLeadOff = false;

    if (gInputSource == INPUT_BLE_INJECT) {
      bleInjPop(adcVal, hwLeadOff);
    } else {
#ifdef SIM_SERIAL_INPUT
      // Hardware-in-the-loop USB serial sample injection (newline-delimited 12-bit integer)
      if (Serial.available()) {
        adcVal = static_cast<uint16_t>(constrain(Serial.parseInt(), 0, 4095));
      }
#else
      hwLeadOff = (digitalRead(PIN_LEAD_OFF_PLUS) == HIGH) || (digitalRead(PIN_LEAD_OFF_MINUS) == HIGH);
      adcVal = static_cast<uint16_t>(analogRead(PIN_ECG_ADC));
#endif
    }

    float filtMv = 0.0f;
    RrSegmentMsg segMsg;
    bool segReady = gDsp.processSample(adcVal, hwLeadOff, filtMv, segMsg);

    if (segReady && gSegmentQueue != nullptr) {
      // Non-blocking enqueue to Core 1 TinyML task
      xQueueSend(gSegmentQueue, &segMsg, 0);
    }

    // Buffer filtered ECG burst for BLE Live Stream mode
    if (burstIdx == 0) burstStartSample = gDsp.getSampleIdx();
    int32_t uv = lroundf(filtMv * 1000.0f);
    if (uv < -32767) uv = -32767;
    if (uv > 32767) uv = 32767;
    burstUv[burstIdx++] = static_cast<int16_t>(uv);

    if (burstIdx >= ECG_BURST_SAMPLES) {
      if (gPowerMode == POWER_LIVE_STREAM || gTriage.getLastTriage() == TRIAGE_RETAIN) {
        gBle.notifyEcgBurst(burstStartSample, burstUv, burstIdx);
        gWifi.notifyEcgBurst(burstStartSample, burstUv, burstIdx);
      }
      burstIdx = 0;
    }

    // 2 Hz Vital Telemetry Summary BLE + Wi-Fi WebSocket notification
    if (++telemetryDivider >= (ECG_SAMPLE_RATE_HZ / 2)) {
      telemetryDivider = 0;
      uint8_t bat = readBatteryPercent();
      float hr = gTriage.getHrBpm();
      uint16_t rr = gTriage.getLastRrMs();
      uint16_t hrv = gTriage.getHrvRmssdMs();
      uint8_t pm = static_cast<uint8_t>(gPowerMode);
      uint8_t tr = static_cast<uint8_t>(gTriage.getLastTriage());
      uint8_t rh = static_cast<uint8_t>(gTriage.getLastRhythm());
      uint16_t retCnt = gTriage.getRetainedCount();
      uint16_t defCnt = gTriage.getDeferredCount();
      uint16_t supCnt = gTriage.getSuppressedCount();
      uint8_t sqaSt = static_cast<uint8_t>(gDsp.getSqaStatus());
      uint8_t sqaSc = gDsp.getSqaScore();
      float th = gAutoencoder.getTheta();

      gBle.notifyTelemetry(
        sqaSt, sqaSc, bat, hr, rr, hrv, pm, gLastLatUs, gLastMae, th,
        tr, rh, gLastRpaUv, retCnt, defCnt, supCnt
      );
      gWifi.notifyTelemetry(
        sqaSt, sqaSc, bat, hr, rr, hrv, pm, gLastLatUs, gLastMae, th,
        tr, rh, gLastRpaUv, retCnt, defCnt, supCnt
      );
    }

#ifndef SIM_SERIAL_INPUT
    // 1 Hz USB Serial status output for live monitoring during Phone BLE / Wi-Fi testing
    if (++logDivider >= ECG_SAMPLE_RATE_HZ) {
      logDivider = 0;
      Serial.printf(
        "[CardioPatch-S3] SRC=%s | HR=%.0f BPM | RR=%u ms | SQA=%u%% | MAE=%.4f | TRIAGE=%u | RHYTHM=%u | LAT=%.1f ms | BLE=%s | WIFI=%d | HEAP=%u\n",
        (gInputSource == INPUT_BLE_INJECT) ? "NET_INJ" : "HW_ADC",
        gTriage.getHrBpm(),
        gTriage.getLastRrMs(),
        gDsp.getSqaScore(),
        gLastMae,
        static_cast<unsigned>(gTriage.getLastTriage()),
        static_cast<unsigned>(gTriage.getLastRhythm()),
        static_cast<float>(gLastLatUs) / 1000.0f,
        gBle.isConnected() ? "Connected" : "Advertising",
        gWifi.clientCount(),
        static_cast<unsigned>(esp_get_free_heap_size())
      );
    }
#endif
  }
}

// ============================================================================
// CORE 1 TASK: INT8 Quantized Autoencoder Inference & Triage
// ============================================================================
static void tinyMlInferenceTask(void* /*pv*/) {
  RrSegmentMsg seg;
  static float recon300[ECG_SEGMENT_LEN];
  BeatDiagEvent diagEvent;

  for (;;) {
    if (xQueueReceive(gSegmentQueue, &seg, portMAX_DELAY) == pdTRUE) {
      gLastRpaUv = static_cast<uint16_t>(fmaxf(0.0f, fminf(65535.0f, seg.rPeakAmpMv * 1000.0f)));

      float mae = gLastMae;
      uint16_t latUs = 0;

      if (seg.sqaStatus == SQA_CLEAN && !seg.segmentCorrupted) {
        int64_t t0 = esp_timer_get_time();
        mae = gAutoencoder.infer(seg.seg300, recon300);
        int64_t dt = esp_timer_get_time() - t0;
        latUs = static_cast<uint16_t>(dt > 65535 ? 65535 : dt);
        gLastMae = mae;
        gLastLatUs = latUs;
      }

      gTriage.evaluateBeat(seg, mae, gAutoencoder.getTheta(), latUs, recon300, diagEvent);

      // Visual LED alert on RETAIN critical arrhythmia
      digitalWrite(PIN_STATUS_LED, (diagEvent.triageState == TRIAGE_RETAIN) ? HIGH : LOW);

      // Broadcast Beat Diagnostic + Autoencoder Reconstruction Overlay over BLE & Wi-Fi
      // In EVENT_BURST power mode, only transmit anomalous or periodic beats to save battery
      if (gPowerMode == POWER_LIVE_STREAM ||
          diagEvent.triageState == TRIAGE_RETAIN ||
          diagEvent.triageState == TRIAGE_DEFER ||
          (seg.beatId % 5 == 0)) {
        gBle.notifyBeatDiag(diagEvent);
        gWifi.notifyBeatDiag(diagEvent);
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG_ADC, ADC_11db);

  pinMode(PIN_LEAD_OFF_PLUS, INPUT);
  pinMode(PIN_LEAD_OFF_MINUS, INPUT);
  pinMode(PIN_AFE_SDN, OUTPUT);
  digitalWrite(PIN_AFE_SDN, HIGH); // Enable AD8232 / MAX30003 AFE
  pinMode(PIN_STATUS_LED, OUTPUT);
  digitalWrite(PIN_STATUS_LED, LOW);

  gDsp.init();
  gAutoencoder.init();
  gTriage.init();
  gWifi.init(handleBleCommand, handleClientDisconnect);
  gBle.init(handleBleCommand, handleClientDisconnect);

  gSegmentQueue = xQueueCreate(4, sizeof(RrSegmentMsg));

  // Pin DSP & BLE to Core 0, TinyML INT8 Autoencoder to Core 1 (Synopsis Section 3.1)
  xTaskCreatePinnedToCore(dspAcquisitionTask, "dsp_core0", 8192, nullptr, 5, nullptr, 0);
  xTaskCreatePinnedToCore(tinyMlInferenceTask, "tinyml_core1", 12288, nullptr, 4, nullptr, 1);

  Serial.println("[CardioPatch-S3] Dual-Core ESP32-S3 ECG Detector Ready (BLE 5.0 + INT8 TinyML)");
  Serial.printf("[CardioPatch-S3] Wi-Fi AP Ready: SSID=CardioPatch-S3 PASS=cardiopatch URL=http://%s | FreeHeap=%u B\n",
    gWifi.getIpStr(), static_cast<unsigned>(esp_get_free_heap_size()));
}

void loop() {
  // All real-time work executes inside pinned FreeRTOS tasks on Core 0 and Core 1
  vTaskDelay(pdMS_TO_TICKS(1000));
}
