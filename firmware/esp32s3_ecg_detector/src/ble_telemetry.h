#pragma once
#include "ecg_config.h"
#include <functional>

using CmdCallback = std::function<void(const uint8_t* data, size_t len)>;
using DisconnectCallback = std::function<void()>;

class BleTelemetryServer {
public:
  void init(CmdCallback onCmd, DisconnectCallback onDisconnect = nullptr);
  bool isConnected() const { return connected_; }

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
    uint16_t deferredCount,
    uint16_t suppressedCount
  );
  void notifyBeatDiag(const BeatDiagEvent& ev);

private:
  bool connected_ = false;
  void* charEcg_  = nullptr;
  void* charTel_  = nullptr;
  void* charDiag_ = nullptr;
};
