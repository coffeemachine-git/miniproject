#pragma once
#include "ecg_config.h"
#include "ble_telemetry.h"

class WifiWebServer {
public:
#ifdef USE_WIFI_WEB_SERVER
  void init(CmdCallback onCmd, DisconnectCallback onDisconnect = nullptr);
  bool isConnected() const;
  int clientCount() const;
  const char* getIpStr() const { return "192.168.4.1"; }
  const char* getSsid() const { return "miniprojekt"; }
  void setThermalState(float tempC, uint8_t throttleLevel);

  void notifyEcgBurst(uint32_t startSampleIdx, const int16_t* samplesUv, uint8_t count);
  void notifyTelemetry(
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
    uint16_t deferredCount
  );
  void notifyBeatDiag(const BeatDiagEvent& ev);
#else
  void init(CmdCallback, DisconnectCallback = nullptr) {}
  bool isConnected() const { return false; }
  int clientCount() const { return 0; }
  const char* getIpStr() const { return "0.0.0.0"; }
  const char* getSsid() const { return "miniprojekt"; }
  void setThermalState(float, uint8_t) {}

  void notifyEcgBurst(uint32_t, const int16_t*, uint8_t) {}
  void notifyTelemetry(
    uint8_t, uint8_t, uint8_t, float, uint16_t, uint16_t, uint8_t,
    uint16_t, float, float, uint8_t, uint8_t, uint16_t, uint16_t, uint16_t
  ) {}
  void notifyBeatDiag(const BeatDiagEvent&) {}
#endif
};
