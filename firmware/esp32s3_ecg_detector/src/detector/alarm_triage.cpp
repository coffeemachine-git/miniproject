#include "alarm_triage.h"
#include <math.h>
#include <string.h>

void AlarmTriageEngine::init(bool testInjectMode) {
  memset(rrHist_, 0, sizeof(rrHist_));
  memset(classHist_, 0, sizeof(classHist_));
  memset(anomHist_, 0, sizeof(anomHist_));
  rrCount_ = 0;
  classCount_ = 0;
  anomCount_ = 0;
  currentHrBpm_ = 72.0f;
  lastRrMs_ = 833;
  hrvRmssdMs_ = 32;
  lastTriage_ = TRIAGE_NORMAL;
  lastRhythm_ = RHYTHM_NSR;
  motionCooldown_ = 0;
  anomStreak_ = 0;
  testInjectMode_ = testInjectMode;
  resetCounters();
}

void AlarmTriageEngine::resetCounters() {
  retainedCount_ = 0;
  deferredCount_ = 0;
}

static uint8_t quantizeOverlayByte(float v) {
  int q = static_cast<int>(lroundf(v * 255.0f));
  if (q < 0) q = 0;
  if (q > 255) q = 255;
  return static_cast<uint8_t>(q);
}

void AlarmTriageEngine::evaluateBeat(
  const RrSegmentMsg& seg,
  float mae,
  float theta,
  uint16_t inferLatencyUs,
  const float* recon300,
  BeatDiagEvent& outEvent
) {
  // Fill overlay arrays (150 downsampled points)
  for (int i = 0; i < ECG_DIAG_POINTS; ++i) {
    outEvent.input150[i] = quantizeOverlayByte(seg.seg300[i * 2]);
    outEvent.recon150[i] = quantizeOverlayByte(recon300[i * 2]);
  }
  outEvent.beatId = static_cast<uint16_t>(seg.beatId & 0xFFFF);
  outEvent.rrMs = seg.rrMs;
  outEvent.hrBpmX10 = static_cast<uint16_t>(lroundf(currentHrBpm_ * 10.0f));
  outEvent.maeX10000 = static_cast<uint16_t>(lroundf(fminf(6.5f, mae) * 10000.0f));
  outEvent.thetaX10000 = static_cast<uint16_t>(lroundf(fminf(6.5f, theta) * 10000.0f));
  outEvent.inferLatencyUs = inferLatencyUs;
  outEvent.sqaScore = seg.sqaScore;

  // SQA / Motion Gate FIRST: never push noisy/motion RR intervals into rrHist_
  if (seg.sqaStatus != SQA_CLEAN || seg.segmentCorrupted) {
    motionCooldown_ = 2; // Ignore 2 settling beats after sudden movement noise
    anomStreak_ = 0;
    lastTriage_ = TRIAGE_NORMAL;
    lastRhythm_ = RHYTHM_ARTIFACT;
    outEvent.triageState = static_cast<uint8_t>(lastTriage_);
    outEvent.rhythmClass = static_cast<uint8_t>(lastRhythm_);
    outEvent.sqaScore = (seg.sqaScore < 35) ? seg.sqaScore : 35;
    return;
  }

  // Post-motion settling cooldown: let baseline & RR stabilize before flagging irregularities
  if (motionCooldown_ > 0) {
    motionCooldown_--;
    anomStreak_ = 0;
    lastTriage_ = TRIAGE_NORMAL;
    lastRhythm_ = RHYTHM_ARTIFACT;
    outEvent.triageState = static_cast<uint8_t>(lastTriage_);
    outEvent.rhythmClass = static_cast<uint8_t>(lastRhythm_);
    return;
  }

  lastRrMs_ = seg.rrMs;
  if (rrCount_ < RR_HIST_LEN) {
    rrHist_[rrCount_++] = seg.rrMs;
  } else {
    memmove(rrHist_, rrHist_ + 1, (RR_HIST_LEN - 1) * sizeof(uint16_t));
    rrHist_[RR_HIST_LEN - 1] = seg.rrMs;
  }

  // Median of last up to 5 RR intervals for robust instantaneous HR
  int nMed = (rrCount_ < 5) ? rrCount_ : 5;
  uint16_t tmp[5];
  for (int i = 0; i < nMed; ++i) tmp[i] = rrHist_[rrCount_ - nMed + i];
  for (int i = 0; i < nMed; ++i) {
    for (int j = i + 1; j < nMed; ++j) {
      if (tmp[j] < tmp[i]) { uint16_t sw = tmp[i]; tmp[i] = tmp[j]; tmp[j] = sw; }
    }
  }
  uint16_t medRr = tmp[nMed / 2];
  if (medRr < 240) medRr = 240;
  currentHrBpm_ = 60000.0f / static_cast<float>(medRr);
  outEvent.hrBpmX10 = static_cast<uint16_t>(lroundf(currentHrBpm_ * 10.0f));

  // HRV RMSSD & RR CV
  float meanRr = 0.0f;
  for (int i = 0; i < rrCount_; ++i) meanRr += static_cast<float>(rrHist_[i]);
  meanRr /= static_cast<float>(rrCount_);

  float rrVar = 0.0f;
  float rmssdSum = 0.0f;
  for (int i = 0; i < rrCount_; ++i) {
    float diff = static_cast<float>(rrHist_[i]) - meanRr;
    rrVar += diff * diff;
    if (i > 0) {
      float d = static_cast<float>(rrHist_[i]) - static_cast<float>(rrHist_[i - 1]);
      rmssdSum += d * d;
    }
  }
  float rrCv = sqrtf(rrVar / static_cast<float>(rrCount_)) / fmaxf(1.0f, meanRr);
  if (rrCount_ > 1) {
    hrvRmssdMs_ = static_cast<uint16_t>(lroundf(sqrtf(rmssdSum / static_cast<float>(rrCount_ - 1))));
  }

  // Morphological & Temporal feature extraction
  bool aeAnomaly = (mae > theta);
  int qrsWideCount = 0;
  for (int i = 0; i < 30; ++i)   if (seg.seg300[i] > 0.55f) qrsWideCount++;
  for (int i = 270; i < 300; ++i) if (seg.seg300[i] > 0.55f) qrsWideCount++;

  float stMean = 0.0f;
  for (int i = 34; i < 62; ++i) stMean += seg.seg300[i];
  stMean /= 28.0f;

  float baseMean = 0.0f;
  for (int i = 155; i < 205; ++i) baseMean += seg.seg300[i];
  baseMean /= 50.0f;

  float tMin = 1.0f, tMax = 0.0f;
  for (int i = 72; i < 130; ++i) {
    if (seg.seg300[i] < tMin) tMin = seg.seg300[i];
    if (seg.seg300[i] > tMax) tMax = seg.seg300[i];
  }
  bool tInverted   = (baseMean - tMin) > (tMax - baseMean) + 0.14f;
  bool stElevated  = (stMean - baseMean) > 0.14f;
  bool isWideQrs   = (qrsWideCount >= 18);
  bool isPremature = (rrCount_ >= 5) && (static_cast<float>(seg.rrMs) < meanRr * 0.72f);
  bool isIrregular = (rrCount_ >= 8) && (rrCv > 0.20f);

  RhythmClass cls = RHYTHM_NSR;
  if (currentHrBpm_ >= 150.0f && (aeAnomaly || isWideQrs)) {
    cls = RHYTHM_VTACH;
  } else if (currentHrBpm_ <= 49.0f) {
    cls = RHYTHM_BRADY;
  } else if (isIrregular && !isWideQrs && mae > theta * 0.80f && currentHrBpm_ > 85.0f) {
    cls = RHYTHM_AFIB;
  } else if (aeAnomaly && (tInverted || isWideQrs)) {
    bool prev2Ectopic = (classCount_ >= 2) &&
      (classHist_[classCount_ - 2] == RHYTHM_PVC || classHist_[classCount_ - 2] == RHYTHM_BIGEMINY);
    bool prev1Normal = (classCount_ >= 1) && (classHist_[classCount_ - 1] == RHYTHM_NSR);
    if (isPremature || prev2Ectopic) {
      cls = (prev1Normal && prev2Ectopic) ? RHYTHM_BIGEMINY : RHYTHM_PVC;
    } else {
      cls = RHYTHM_LBBB;
    }
  } else if (aeAnomaly && stElevated) {
    cls = RHYTHM_ST_DEV;
  } else if (currentHrBpm_ >= 122.0f) {
    cls = RHYTHM_TACHY;
  } else if (isPremature && !isWideQrs) {
    cls = RHYTHM_APB;
  } else if (aeAnomaly) {
    cls = RHYTHM_PVC;
  }

  if (classCount_ < CLASS_HIST_LEN) {
    classHist_[classCount_++] = static_cast<uint8_t>(cls);
  } else {
    memmove(classHist_, classHist_ + 1, CLASS_HIST_LEN - 1);
    classHist_[CLASS_HIST_LEN - 1] = static_cast<uint8_t>(cls);
  }

  uint8_t isAnom = (cls != RHYTHM_NSR) ? 1 : 0;
  if (isAnom) {
    anomStreak_++;
  } else {
    anomStreak_ = 0;
  }

  if (anomCount_ < ANOM_HIST_LEN) {
    anomHist_[anomCount_++] = isAnom;
  } else {
    memmove(anomHist_, anomHist_ + 1, ANOM_HIST_LEN - 1);
    anomHist_[ANOM_HIST_LEN - 1] = isAnom;
  }

  int recentAnoms = 0;
  for (int i = 0; i < anomCount_; ++i) recentAnoms += anomHist_[i];

  // Multi-second persistence gate on real sensor (>=3 anomalous beats, ~2.5-3s);
  // immediate response in Test Signal / Demo mode so simulated rhythms show up right away
  bool persistentIrregularity = testInjectMode_ || (anomStreak_ >= 3) || (recentAnoms >= 3);

  TriageState triage = TRIAGE_NORMAL;
  RhythmClass reportedCls = RHYTHM_NSR;
  if (cls == RHYTHM_NSR || !persistentIrregularity) {
    triage = TRIAGE_NORMAL;
    reportedCls = RHYTHM_NSR;
  } else if (
    cls == RHYTHM_VTACH ||
    cls == RHYTHM_AFIB ||
    cls == RHYTHM_BIGEMINY ||
    cls == RHYTHM_BRADY ||
    (recentAnoms >= 3 && mae > theta * 1.35f)
  ) {
    triage = TRIAGE_RETAIN;
    reportedCls = cls;
    retainedCount_++;
  } else {
    triage = TRIAGE_DEFER;
    reportedCls = cls;
    deferredCount_++;
  }

  lastTriage_ = triage;
  lastRhythm_ = reportedCls;
  outEvent.triageState = static_cast<uint8_t>(triage);
  outEvent.rhythmClass = static_cast<uint8_t>(reportedCls);
}
