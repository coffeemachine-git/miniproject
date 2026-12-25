#pragma once
#include "ecg_config.h"

/**
 * Multi-Class Pathology Classifier & Anomaly Detector
 *   - TRIAGE_RETAIN (Critical): High-confidence critical arrhythmia -> immediate alert
 *   - TRIAGE_DEFER  (Anomaly):  Detected ectopy / rhythm or morphology anomaly -> event log
 *   - TRIAGE_NORMAL (Normal):   Normal sinus or non-diagnostic noise
 */
class AlarmTriageEngine {
public:
  void init(bool testInjectMode = false);
  void resetCounters();

  void evaluateBeat(
    const RrSegmentMsg& seg,
    float mae,
    float theta,
    uint16_t inferLatencyUs,
    const float* recon300,
    BeatDiagEvent& outEvent
  );

  float       getHrBpm()           const { return currentHrBpm_; }
  uint16_t    getLastRrMs()        const { return lastRrMs_; }
  uint16_t    getHrvRmssdMs()      const { return hrvRmssdMs_; }
  TriageState getLastTriage()      const { return lastTriage_; }
  RhythmClass getLastRhythm()      const { return lastRhythm_; }
  uint16_t    getRetainedCount()   const { return retainedCount_; }
  uint16_t    getDeferredCount()   const { return deferredCount_; }

private:
  static constexpr int RR_HIST_LEN = 16;
  uint16_t rrHist_[RR_HIST_LEN] = {0};
  int      rrCount_ = 0;

  static constexpr int CLASS_HIST_LEN = 8;
  uint8_t classHist_[CLASS_HIST_LEN] = {0};
  int     classCount_ = 0;

  static constexpr int ANOM_HIST_LEN = 6;
  uint8_t anomHist_[ANOM_HIST_LEN] = {0};
  int     anomCount_ = 0;

  float       currentHrBpm_    = 72.0f;
  uint16_t    lastRrMs_        = 833;
  uint16_t    hrvRmssdMs_      = 32;
  TriageState lastTriage_      = TRIAGE_NORMAL;
  RhythmClass lastRhythm_      = RHYTHM_NSR;
  uint16_t    retainedCount_      = 0;
  uint16_t    deferredCount_      = 0;
  int         motionCooldown_     = 0;
  int         anomStreak_         = 0;
  bool        testInjectMode_     = false;
};
