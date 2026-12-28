/**
 * ESP32-S3 Wearable 2-Lead Continuous Chest ECG Detector
 * Dual-Core FreeRTOS Implementation (Synopsis Section 3.1 & Figure 2a):
 *   - Core 0 (dsp_acquisition_task): 250 Hz SAR ADC sampling, 50 Hz Notch, 0.5-40 Hz Bandpass,
 *                                    SQA motion-artifact gate, Pan-Tompkins R-peak & BLE burst TX
 *   - Core 1 (tinyml_inference_task): 300-sample INT8 Quantized DNN Autoencoder (~9 ms) & 3-Way Alarm Triage
 */

#include <Arduino.h>
#include <esp_timer.h>
#include <esp_sleep.h>
#include <esp_wifi.h>
#include <driver/gpio.h>
#include <driver/rtc_io.h>
#include <NimBLEDevice.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#ifdef USE_WIFI_WEB_SERVER
#include <driver/temperature_sensor.h>
#endif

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
static volatile float     gLastMae       = 0.01f;
static volatile uint16_t  gLastLatUs     = 9000;
static volatile uint16_t  gLastRpaUv     = 1000;
static volatile float     gChipTempC     = 0.0f;
static volatile uint8_t   gThermalLevel  = 0; // 0=normal, 1=throttle (>=80C), 2=cutoff (>=90C)
static constexpr uint32_t INACTIVITY_SLEEP_MS = 300000UL; // 5 minutes of AD8232 inactivity
static constexpr int      PIN_BOOT_BUTTON     = 0;        // Built-in B (Boot) button on XIAO ESP32S3 (active LOW)
static volatile uint32_t  gLastActiveMs       = 0;
static uint32_t           gBootMs             = 0;

#ifdef USE_WIFI_WEB_SERVER
static temperature_sensor_handle_t gTempSensor = nullptr;
static constexpr float TEMP_THROTTLE_ON_C  = 80.0f;
static constexpr float TEMP_THROTTLE_OFF_C = 74.0f;
static constexpr float TEMP_CUTOFF_ON_C    = 90.0f;
static constexpr float TEMP_CUTOFF_OFF_C   = 80.0f;
#endif

enum InputSource : uint8_t {
  INPUT_HW_ADC     = 0,
  INPUT_BLE_INJECT = 1
};

static volatile InputSource gInputSource       = INPUT_HW_ADC;
static volatile bool        gResetDspRequested = false;

static constexpr size_t BLE_INJ_BUF_SIZE = 1024;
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
  if ((gBleInjHead - gBleInjTail) > 750) {
    gBleInjTail = gBleInjHead - 750;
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
  if (PIN_BATTERY_ADC < 0) return 100;
  int raw = analogRead(PIN_BATTERY_ADC);
  // If no 1:2 divider is wired (pin pulled low / < 0.8V), report 100% fallback cleanly
  if (raw < 1000) return 100;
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
      bool isTestInj = (gInputSource == INPUT_BLE_INJECT);
      gDsp.init();
      gTriage.init(isTestInj);
#ifdef USE_ESPDL_MODEL
      gAutoencoder.resetCalibration(isTestInj);
#endif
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
      // 4x SAR ADC oversampling cuts ESP32-S3 thermal & Wi-Fi RF jitter by ~6 dB
      uint32_t adcSum = static_cast<uint32_t>(analogRead(PIN_ECG_ADC))
                      + static_cast<uint32_t>(analogRead(PIN_ECG_ADC))
                      + static_cast<uint32_t>(analogRead(PIN_ECG_ADC))
                      + static_cast<uint32_t>(analogRead(PIN_ECG_ADC));
      adcVal = static_cast<uint16_t>((adcSum + 2U) >> 2);
#endif
    }

    float filtMv = 0.0f;
    RrSegmentMsg segMsg;
    bool segReady = gDsp.processSample(adcVal, hwLeadOff, filtMv, segMsg);

    if (segReady && gSegmentQueue != nullptr) {
      // Non-blocking enqueue to Core 1 TinyML task
      xQueueSend(gSegmentQueue, &segMsg, 0);
    }

    // Only keep awake for active Test Signal OR a real clean physiological heartbeat from AD8232
    bool cleanHeartbeat = segReady &&
                          (segMsg.sqaStatus == SQA_CLEAN) &&
                          !segMsg.segmentCorrupted &&
                          (segMsg.rrMs >= 300) &&
                          (segMsg.rrMs <= 1800);
    if (gInputSource == INPUT_BLE_INJECT || cleanHeartbeat) {
      gLastActiveMs = millis();
    }

    // Buffer filtered ECG burst for BLE Live Stream mode
    if (burstIdx == 0) burstStartSample = gDsp.getSampleIdx();
    int32_t uv = lroundf(filtMv * 1000.0f);
    if (uv < -32767) uv = -32767;
    if (uv > 32767) uv = 32767;
    burstUv[burstIdx++] = static_cast<int16_t>(uv);

    if (burstIdx >= ECG_BURST_SAMPLES) {
      if (gThermalLevel < 2 && (gPowerMode == POWER_LIVE_STREAM || gTriage.getLastTriage() == TRIAGE_RETAIN)) {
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
      uint8_t sqaSt = static_cast<uint8_t>(gDsp.getSqaStatus());
      uint8_t sqaSc = gDsp.getSqaScore();
      uint8_t tr = (sqaSt != SQA_CLEAN) ? static_cast<uint8_t>(TRIAGE_NORMAL)
                                        : static_cast<uint8_t>(gTriage.getLastTriage());
      uint8_t rh = (sqaSt != SQA_CLEAN) ? static_cast<uint8_t>(RHYTHM_ARTIFACT)
                                        : static_cast<uint8_t>(gTriage.getLastRhythm());
      uint16_t retCnt = gTriage.getRetainedCount();
      uint16_t defCnt = gTriage.getDeferredCount();
      float th = gAutoencoder.getTheta();

      gBle.notifyTelemetry(
        sqaSt, sqaSc, bat, hr, rr, hrv, pm, gLastLatUs, gLastMae, th,
        tr, rh, gLastRpaUv, retCnt, defCnt
      );
      gWifi.notifyTelemetry(
        sqaSt, sqaSc, bat, hr, rr, hrv, pm, gLastLatUs, gLastMae, th,
        tr, rh, gLastRpaUv, retCnt, defCnt
      );
    }

#ifndef SIM_SERIAL_INPUT
    // 1 Hz USB Serial status output for live monitoring during Phone BLE / Wi-Fi testing
    if (++logDivider >= ECG_SAMPLE_RATE_HZ) {
      logDivider = 0;
      float humR = 0.0f, lfR = 0.0f, hfR = 0.0f, qrsR = 0.0f;
      gDsp.getSqaDebug(humR, lfR, hfR, qrsR);
      uint8_t sqaStNow = static_cast<uint8_t>(gDsp.getSqaStatus());
      uint8_t rhyNow = (sqaStNow != SQA_CLEAN) ? static_cast<uint8_t>(RHYTHM_ARTIFACT)
                                               : static_cast<uint8_t>(gTriage.getLastRhythm());
      Serial.printf(
        "[miniprojekt] SRC=%s | HR=%.0f BPM | RR=%u ms | SQA=%u%% (H=%.2f L=%.2f F=%.2f Q=%.2f) | MAE=%.4f/%.4f | RHY=%u TRI=%u | TEMP=%.1fC\n",
        (gInputSource == INPUT_BLE_INJECT) ? "TEST_INJ" : "HW_ADC",
        gTriage.getHrBpm(),
        gTriage.getLastRrMs(),
        gDsp.getSqaScore(),
        humR, lfR, hfR, qrsR,
        gLastMae,
        gAutoencoder.getTheta(),
        static_cast<unsigned>(rhyNow),
        static_cast<unsigned>(gTriage.getLastTriage()),
        gChipTempC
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

      bool runInference = (seg.sqaStatus == SQA_CLEAN && !seg.segmentCorrupted) &&
                          (gThermalLevel == 0 || (gThermalLevel == 1 && (seg.beatId % 2 == 0)));
      if (runInference) {
        int64_t t0 = esp_timer_get_time();
        mae = gAutoencoder.infer(seg.seg300, recon300);
        int64_t dt = esp_timer_get_time() - t0;
        latUs = static_cast<uint16_t>(dt > 65535 ? 65535 : dt);
        gLastMae = mae;
        gLastLatUs = latUs;
#ifdef USE_ESPDL_MODEL
        if (gInputSource == INPUT_HW_ADC) {
          gAutoencoder.calibrateBaseline(mae, gTriage.getHrBpm());
        }
#endif
      }

      gTriage.evaluateBeat(seg, mae, gAutoencoder.getTheta(), latUs, recon300, diagEvent);

      // Visual LED alert on RETAIN critical arrhythmia
      digitalWrite(PIN_STATUS_LED, (diagEvent.triageState == TRIAGE_RETAIN) ? STATUS_LED_ON : STATUS_LED_OFF);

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

static void enterUltraLowPowerSleep(const char* reason) {
  Serial.printf("[POWER] %s -> entering deep sleep (press B or R button to wake)\n", reason);
  Serial.flush();

  // 3 quick LED blinks to confirm entering sleep
  for (int i = 0; i < 3; ++i) {
    digitalWrite(PIN_STATUS_LED, STATUS_LED_ON);
    vTaskDelay(pdMS_TO_TICKS(60));
    digitalWrite(PIN_STATUS_LED, STATUS_LED_OFF);
    vTaskDelay(pdMS_TO_TICKS(60));
  }

  // Wait for Boot button release so holding it down doesn't trigger immediate wakeup
  while (digitalRead(PIN_BOOT_BUTTON) == LOW) {
    vTaskDelay(pdMS_TO_TICKS(20));
  }
  vTaskDelay(pdMS_TO_TICKS(150));

  if (PIN_AFE_SDN >= 0) {
    digitalWrite(PIN_AFE_SDN, LOW);
    gpio_hold_en(static_cast<gpio_num_t>(PIN_AFE_SDN));
    gpio_deep_sleep_hold_en();
  }

  // Cleanly stop BLE & Wi-Fi radios before deep sleep
  NimBLEDevice::deinit(true);
  esp_wifi_stop();

  // Wake on built-in Boot button (GPIO 0, active LOW); Reset button (R) also wakes natively
  rtc_gpio_pullup_en(GPIO_NUM_0);
  rtc_gpio_pulldown_dis(GPIO_NUM_0);
  esp_sleep_enable_ext0_wakeup(GPIO_NUM_0, 0);

  vTaskDelay(pdMS_TO_TICKS(50));
  esp_deep_sleep_start();
}

void setup() {
  Serial.begin(115200);
  rtc_gpio_deinit(GPIO_NUM_0);
  pinMode(PIN_BOOT_BUTTON, INPUT_PULLUP);
  if (PIN_AFE_SDN >= 0) {
    gpio_deep_sleep_hold_dis();
    gpio_hold_dis(static_cast<gpio_num_t>(PIN_AFE_SDN));
  }

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  (void)analogRead(PIN_ECG_ADC); // Initialize ADC1 channel with 11 dB (0-3.3V) range

  pinMode(PIN_LEAD_OFF_PLUS, INPUT_PULLDOWN);
  pinMode(PIN_LEAD_OFF_MINUS, INPUT_PULLDOWN);
  if (PIN_AFE_SDN >= 0) {
    pinMode(PIN_AFE_SDN, OUTPUT);
    digitalWrite(PIN_AFE_SDN, HIGH); // Enable AD8232 / MAX30003 AFE
  }
  pinMode(PIN_STATUS_LED, OUTPUT);
  // 2 quick blinks on wake/boot so power-on is immediately visible
  for (int i = 0; i < 2; ++i) {
    digitalWrite(PIN_STATUS_LED, STATUS_LED_ON);
    delay(80);
    digitalWrite(PIN_STATUS_LED, STATUS_LED_OFF);
    delay(80);
  }
  gBootMs = millis();
  gLastActiveMs = gBootMs;

  gDsp.init();
  gAutoencoder.init();
  gTriage.init();
  gWifi.init(handleBleCommand, handleClientDisconnect);
  gBle.init(handleBleCommand, handleClientDisconnect);

#ifdef USE_WIFI_WEB_SERVER
  temperature_sensor_config_t tempCfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(20, 100);
  if (temperature_sensor_install(&tempCfg, &gTempSensor) == ESP_OK) {
    temperature_sensor_enable(gTempSensor);
    float tInit = 0.0f;
    if (temperature_sensor_get_celsius(gTempSensor, &tInit) == ESP_OK) {
      gChipTempC = tInit;
      gWifi.setThermalState(tInit, 0);
    }
  }
#endif

  gSegmentQueue = xQueueCreate(4, sizeof(RrSegmentMsg));

  // Pin DSP & BLE to Core 0, TinyML INT8 Autoencoder to Core 1 (Synopsis Section 3.1)
  xTaskCreatePinnedToCore(dspAcquisitionTask, "dsp_core0", 8192, nullptr, 5, nullptr, 0);
  xTaskCreatePinnedToCore(tinyMlInferenceTask, "tinyml_core1", 12288, nullptr, 4, nullptr, 1);

  Serial.println("[miniprojekt] Dual-Core ESP32-S3 Heart Monitor Ready (BLE + Wi-Fi + ESP-DL)");
  Serial.printf("[miniprojekt] Wi-Fi AP Ready: SSID=%s PASS=cardiopatch URL=http://%s | Temp=%.1fC | FreeHeap=%u B\n",
    gWifi.getSsid(), gWifi.getIpStr(), gChipTempC, static_cast<unsigned>(esp_get_free_heap_size()));
}

void loop() {
  static uint32_t lastThermalMs = 0;
  static uint32_t lastBlinkMs   = 0;
  static bool     ledPulseOn    = false;
  static uint8_t  btnLowTicks   = 0;

  uint32_t now = millis();

  // Single-click Boot button (B / GPIO 0) to put board to sleep (ignore first 1.5s after wake)
  if ((now - gBootMs) > 1500UL) {
    if (digitalRead(PIN_BOOT_BUTTON) == LOW) {
      if (btnLowTicks < 10) btnLowTicks++;
      if (btnLowTicks == 2) { // ~50 ms debounced press
        enterUltraLowPowerSleep("Boot button pressed");
      }
    } else {
      btnLowTicks = 0;
    }
  }

  // Auto ultra-low-power deep sleep after 5 minutes of AD8232 inactivity
  if (gInputSource == INPUT_HW_ADC && (now - gLastActiveMs) >= INACTIVITY_SLEEP_MS) {
    enterUltraLowPowerSleep("5 min AD8232 inactivity");
  }

  // Thermal safety monitor every 2s (high thresholds: 80C throttle, 90C emergency cutoff)
  if ((now - lastThermalMs) >= 2000UL) {
    lastThermalMs = now;
#ifdef USE_WIFI_WEB_SERVER
    if (gTempSensor != nullptr) {
      float tC = 0.0f;
      if (temperature_sensor_get_celsius(gTempSensor, &tC) == ESP_OK) {
        gChipTempC = tC;
        uint8_t prev = gThermalLevel;
        uint8_t next = prev;
        if (prev == 0) {
          if (tC >= TEMP_CUTOFF_ON_C) next = 2;
          else if (tC >= TEMP_THROTTLE_ON_C) next = 1;
        } else if (prev == 1) {
          if (tC >= TEMP_CUTOFF_ON_C) next = 2;
          else if (tC <= TEMP_THROTTLE_OFF_C) next = 0;
        } else {
          if (tC <= TEMP_CUTOFF_OFF_C) next = (tC >= TEMP_THROTTLE_ON_C) ? 1 : 0;
        }
        gThermalLevel = next;
        gWifi.setThermalState(tC, next);
        if (next != prev) {
          Serial.printf("[THERMAL] Chip temp %.1fC -> throttle level %u\n", tC, static_cast<unsigned>(next));
        }
      }
    }
#endif
  }

  // Non-blocking 2-second LED power heartbeat (solid ON when urgent alert active)
  if (gTriage.getLastTriage() != TRIAGE_RETAIN) {
    if (!ledPulseOn && (now - lastBlinkMs) >= 2000UL) {
      ledPulseOn = true;
      lastBlinkMs = now;
      digitalWrite(PIN_STATUS_LED, STATUS_LED_ON);
    } else if (ledPulseOn && (now - lastBlinkMs) >= 120UL) {
      ledPulseOn = false;
      digitalWrite(PIN_STATUS_LED, STATUS_LED_OFF);
    }
  }

  vTaskDelay(pdMS_TO_TICKS(25));
}
