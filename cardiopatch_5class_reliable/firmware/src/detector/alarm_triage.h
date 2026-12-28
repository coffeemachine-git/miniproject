#pragma once
#include "ecg_config.h"

/**
 * Streamlined 5-Issue Cardiac Rhythm Classifier & Triage Engine (Core 1)
 * Reliably separates Normal + 5 clinically distinct single-lead issues:
 *   0: Normal (Sinus 53-119 BPM, regular RR, narrow QRS)
 *   1: Slow   (Bradycardia <= 52 BPM)
 *   2: Fast   (Tachycardia >= 120 BPM)
 *   3: Irreg  (Atrial Fibrillation: chaotic RR with unimodal supraventricular QRS)
 *   4: Extra  (Premature / Ectopic beats: bimodal morphology + premature/compensatory RR)
 *   5: Wide   (Bundle Branch Block / Paced: regular RR with consistently wide QRS / high MAE)
 *   6: Noise  (Motion artifact or lead-off)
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

  float       getHrBpm()         const { return currentHrBpm_; }
  uint16_t    getLastRrMs()      const { return lastRrMs_; }
  uint16_t    getHrvRmssdMs()    const { return hrvRmssdMs_; }
  TriageState getLastTriage()    const { return lastTriage_; }
  RhythmClass getLastRhythm()    const { return lastRhythm_; }
  uint16_t    getRetainedCount() const { return retainedCount_; }
  uint16_t    getDeferredCount() const { return deferredCount_; }

private:
  static constexpr int RR_HIST_LEN  = 8;
  uint16_t rrHist_[RR_HIST_LEN]     = {0};
  int      rrCount_                 = 0;

  static constexpr int MORPH_LEN    = 6;
  float    qmsHist_[MORPH_LEN]      = {0.0f};
  float    maeHist_[MORPH_LEN]      = {0.0f};
  int      morphCount_              = 0;

  static constexpr int ANOM_HIST_LEN = 6;
  uint8_t  anomHist_[ANOM_HIST_LEN]  = {0};
  int      anomCount_                = 0;

  float       currentHrBpm_   = 72.0f;
  uint16_t    lastRrMs_       = 833;
  uint16_t    hrvRmssdMs_     = 28;
  TriageState lastTriage_     = TRIAGE_NORMAL;
  RhythmClass lastRhythm_     = RHYTHM_NSR;
  uint16_t    retainedCount_  = 0;
  uint16_t    deferredCount_  = 0;
  int         motionCooldown_ = 0;
  int         anomStreak_     = 0;
  bool        testInjectMode_ = false;
};
