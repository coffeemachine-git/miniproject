#include "ble_telemetry.h"
#include <NimBLEDevice.h>
#include <math.h>
#include <string.h>

static inline void writeU16LE(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

static inline void writeI16LE(uint8_t* p, int16_t v) {
  writeU16LE(p, static_cast<uint16_t>(v));
}

static inline void writeU32LE(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

class ServerCb : public NimBLEServerCallbacks {
public:
  ServerCb(bool* connFlag, DisconnectCallback onDisc)
    : connFlag_(connFlag), onDisc_(std::move(onDisc)) {}
  void onConnect(NimBLEServer* /*pServer*/) override { *connFlag_ = true; }
  void onDisconnect(NimBLEServer* /*pServer*/) override {
    *connFlag_ = false;
    if (onDisc_) onDisc_();
    NimBLEDevice::startAdvertising();
  }
private:
  bool* connFlag_;
  DisconnectCallback onDisc_;
};

class CmdCharCb : public NimBLECharacteristicCallbacks {
public:
  explicit CmdCharCb(CmdCallback cb) : cb_(std::move(cb)) {}
  void onWrite(NimBLECharacteristic* pChar) override {
    std::string val = pChar->getValue();
    if (!val.empty() && cb_) {
      cb_(reinterpret_cast<const uint8_t*>(val.data()), val.size());
    }
  }
private:
  CmdCallback cb_;
};

void BleTelemetryServer::init(CmdCallback onCmd, DisconnectCallback onDisconnect) {
  NimBLEDevice::init(BLE_DEVICE_NAME);
  NimBLEDevice::setMTU(512);
  NimBLEDevice::setPower(ESP_PWR_LVL_P3);

  NimBLEServer* server = NimBLEDevice::createServer();
  server->setCallbacks(new ServerCb(&connected_, std::move(onDisconnect)));

  NimBLEService* svc = server->createService(BLE_SVC_UUID);

  auto* cEcg = svc->createCharacteristic(BLE_CHAR_ECG_UUID, NIMBLE_PROPERTY::NOTIFY);
  auto* cTel = svc->createCharacteristic(BLE_CHAR_TEL_UUID, NIMBLE_PROPERTY::NOTIFY);
  auto* cDiag = svc->createCharacteristic(BLE_CHAR_DIAG_UUID, NIMBLE_PROPERTY::NOTIFY);
  auto* cCmd = svc->createCharacteristic(BLE_CHAR_CMD_UUID, NIMBLE_PROPERTY::WRITE | NIMBLE_PROPERTY::WRITE_NR);
  cCmd->setCallbacks(new CmdCharCb(std::move(onCmd)));

  charEcg_ = cEcg;
  charTel_ = cTel;
  charDiag_ = cDiag;

  svc->start();

  NimBLEAdvertising* adv = NimBLEDevice::getAdvertising();
  adv->addServiceUUID(BLE_SVC_UUID);
  adv->setScanResponse(true);
  adv->start();
}

void BleTelemetryServer::notifyEcgBurst(uint32_t startSampleIdx, const int16_t* samplesUv, uint8_t count) {
  if (!connected_ || !charEcg_ || count == 0 || count > ECG_BURST_SAMPLES) return;
  uint8_t pkt[6 + ECG_BURST_SAMPLES * 2];
  pkt[0] = 0x01;
  pkt[1] = count;
  writeU32LE(pkt + 2, startSampleIdx);
  for (uint8_t i = 0; i < count; ++i) {
    writeI16LE(pkt + 6 + i * 2, samplesUv[i]);
  }
  auto* ch = static_cast<NimBLECharacteristic*>(charEcg_);
  ch->setValue(pkt, 6 + count * 2);
  ch->notify();
}

void BleTelemetryServer::notifyTelemetry(
  uint8_t sqaStatus,
  uint8_t sqaScore,
  uint8_t batteryPct,
  float hrBpm,
  uint16_t lastRrMs,
  uint16_t hrvRmssdMs,
  uint8_t powerMode,
  uint16_t inferLatencyUs,
  float mae,
  float theta,
  uint8_t triageState,
  uint8_t rhythmClass,
  uint16_t rPeakAmpUv,
  uint16_t retainedCount,
  uint16_t deferredCount,
  uint16_t suppressedCount
) {
  if (!connected_ || !charTel_) return;
  uint8_t pkt[32];
  pkt[0] = 0x02;
  pkt[1] = sqaStatus;
  pkt[2] = sqaScore;
  pkt[3] = batteryPct;
  writeU16LE(pkt + 4,  static_cast<uint16_t>(lroundf(hrBpm * 10.0f)));
  writeU16LE(pkt + 6,  0);
  writeU16LE(pkt + 8,  lastRrMs);
  writeU16LE(pkt + 10, hrvRmssdMs);
  writeI16LE(pkt + 12, 0);
  pkt[14] = 0;
  pkt[15] = powerMode;
  writeU16LE(pkt + 16, inferLatencyUs);
  writeU16LE(pkt + 18, static_cast<uint16_t>(lroundf(fminf(6.5f, mae) * 10000.0f)));
  writeU16LE(pkt + 20, static_cast<uint16_t>(lroundf(fminf(6.5f, theta) * 10000.0f)));
  pkt[22] = triageState;
  pkt[23] = rhythmClass;
  writeU16LE(pkt + 24, rPeakAmpUv);
  writeU16LE(pkt + 26, retainedCount);
  writeU16LE(pkt + 28, deferredCount);
  writeU16LE(pkt + 30, suppressedCount);

  auto* ch = static_cast<NimBLECharacteristic*>(charTel_);
  ch->setValue(pkt, sizeof(pkt));
  ch->notify();
}

void BleTelemetryServer::notifyBeatDiag(const BeatDiagEvent& ev) {
  if (!connected_ || !charDiag_) return;
  uint8_t pkt[16 + ECG_DIAG_POINTS * 2];
  pkt[0] = 0x03;
  pkt[1] = ev.triageState;
  pkt[2] = ev.rhythmClass;
  pkt[3] = ev.sqaScore;
  writeU16LE(pkt + 4,  ev.beatId);
  writeU16LE(pkt + 6,  ev.rrMs);
  writeU16LE(pkt + 8,  ev.maeX10000);
  writeU16LE(pkt + 10, ev.thetaX10000);
  writeU16LE(pkt + 12, ev.inferLatencyUs);
  writeU16LE(pkt + 14, ev.hrBpmX10);
  memcpy(pkt + 16, ev.input150, ECG_DIAG_POINTS);
  memcpy(pkt + 16 + ECG_DIAG_POINTS, ev.recon150, ECG_DIAG_POINTS);

  auto* ch = static_cast<NimBLECharacteristic*>(charDiag_);
  ch->setValue(pkt, sizeof(pkt));
  ch->notify();
}
