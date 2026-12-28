#include "alarm_triage.h"
#include <math.h>
#include <string.h>

void AlarmTriageEngine::init(bool testInjectMode) {
  memset(rrHist_, 0, sizeof(rrHist_));
  memset(qmsHist_, 0, sizeof(qmsHist_));
  memset(maeHist_, 0, sizeof(maeHist_));
  memset(anomHist_, 0, sizeof(anomHist_));
  rrCount_ = 0;
  morphCount_ = 0;
  anomCount_ = 0;
  currentHrBpm_ = 72.0f;
  lastRrMs_ = 833;
  hrvRmssdMs_ = 28;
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

static float median3(float a, float b, float c) {
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { float t = b; b = c; c = t; }
  if (a > b) { float t = a; a = b; b = t; }
  return b;
}

void AlarmTriageEngine::evaluateBeat(
  const RrSegmentMsg& seg,
  float mae,
  float theta,
  uint16_t inferLatencyUs,
  const float* recon300,
  BeatDiagEvent& outEvent
) {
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

  // 1. SQA / Motion Gate FIRST: never push noisy RR intervals into history
  if (seg.sqaStatus != SQA_CLEAN || seg.segmentCorrupted) {
    motionCooldown_ = testInjectMode_ ? 0 : 2;
    anomStreak_ = 0;
    lastTriage_ = TRIAGE_NORMAL;
    lastRhythm_ = RHYTHM_ARTIFACT;
    outEvent.triageState = static_cast<uint8_t>(lastTriage_);
    outEvent.rhythmClass = static_cast<uint8_t>(lastRhythm_);
    outEvent.sqaScore = (seg.sqaScore < 35) ? seg.sqaScore : 35;
    return;
  }

  if (motionCooldown_ > 0) {
    motionCooldown_--;
    anomStreak_ = 0;
    lastTriage_ = TRIAGE_NORMAL;
    lastRhythm_ = RHYTHM_ARTIFACT;
    outEvent.triageState = static_cast<uint8_t>(lastTriage_);
    outEvent.rhythmClass = static_cast<uint8_t>(lastRhythm_);
    return;
  }

  // 2. Push RR interval & physical QRS half-width in milliseconds (rate-independent!)
  lastRrMs_ = seg.rrMs;
  if (rrCount_ < RR_HIST_LEN) {
    rrHist_[rrCount_++] = seg.rrMs;
  } else {
    memmove(rrHist_, rrHist_ + 1, (RR_HIST_LEN - 1) * sizeof(uint16_t));
    rrHist_[RR_HIST_LEN - 1] = seg.rrMs;
  }

  int qrsWideCount = 0;
  for (int i = 0; i < 30; ++i)    if (seg.seg300[i] > 0.55f) qrsWideCount++;
  for (int i = 270; i < 300; ++i) if (seg.seg300[i] > 0.55f) qrsWideCount++;
  float qms = (static_cast<float>(qrsWideCount) * static_cast<float>(seg.rrMs)) / 300.0f;

  if (morphCount_ < MORPH_LEN) {
    qmsHist_[morphCount_] = qms;
    maeHist_[morphCount_] = mae;
    morphCount_++;
  } else {
    memmove(qmsHist_, qmsHist_ + 1, (MORPH_LEN - 1) * sizeof(float));
    memmove(maeHist_, maeHist_ + 1, (MORPH_LEN - 1) * sizeof(float));
    qmsHist_[MORPH_LEN - 1] = qms;
    maeHist_[MORPH_LEN - 1] = mae;
  }

  // 3. Median of last up to 5 RR intervals for robust heart rate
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

  // 4. Rolling window RR variance, RMSSD, and beat-to-beat irregularity count
  float meanRr = 0.0f;
  for (int i = 0; i < rrCount_; ++i) meanRr += static_cast<float>(rrHist_[i]);
  meanRr /= static_cast<float>(rrCount_);

  float rrVar = 0.0f;
  float rmssdSum = 0.0f;
  int irregPairs = 0;
  for (int i = 0; i < rrCount_; ++i) {
    float diff = static_cast<float>(rrHist_[i]) - meanRr;
    rrVar += diff * diff;
    if (i > 0) {
      float d = static_cast<float>(rrHist_[i]) - static_cast<float>(rrHist_[i - 1]);
      rmssdSum += d * d;
      if (fabsf(d) > meanRr * 0.12f) irregPairs++;
    }
  }
  float rrCv = sqrtf(rrVar / static_cast<float>(rrCount_)) / fmaxf(1.0f, meanRr);
  if (rrCount_ > 1) {
    hrvRmssdMs_ = static_cast<uint16_t>(lroundf(sqrtf(rmssdSum / static_cast<float>(rrCount_ - 1))));
  }

  // 5. Bimodal morphology check (separates PVC/Ectopic beats from pure AFib)
  float minQms = 1e9f, maxQms = 0.0f;
  float minMae = 1e9f, maxMae = 0.0f;
  for (int i = 0; i < morphCount_; ++i) {
    if (qmsHist_[i] < minQms) minQms = qmsHist_[i];
    if (qmsHist_[i] > maxQms) maxQms = qmsHist_[i];
    if (maeHist_[i] < minMae) minMae = maeHist_[i];
    if (maeHist_[i] > maxMae) maxMae = maeHist_[i];
  }
  float qmsSpan = (morphCount_ >= 4) ? (maxQms - minQms) : 0.0f;
  float maeSpan = (morphCount_ >= 4) ? (maxMae - minMae) : 0.0f;
  bool bimodalEctopic = (qmsSpan >= 22.0f && maxQms >= 48.0f) ||
                        (maeSpan >= 0.0095f && maxMae > theta);

  bool isPremature = (rrCount_ >= 4) && (static_cast<float>(seg.rrMs) < meanRr * 0.80f);
  bool isCompPause = (rrCount_ >= 4) &&
                     (static_cast<float>(seg.rrMs) > meanRr * 1.20f) &&
                     (static_cast<float>(rrHist_[rrCount_ - 2]) < meanRr * 0.82f);

  float med3Qms = (morphCount_ >= 3)
    ? median3(qmsHist_[morphCount_ - 3], qmsHist_[morphCount_ - 2], qmsHist_[morphCount_ - 1])
    : qms;
  float med3Mae = (morphCount_ >= 3)
    ? median3(maeHist_[morphCount_ - 3], maeHist_[morphCount_ - 2], maeHist_[morphCount_ - 1])
    : mae;

  // 6. Clean 5-Issue Decision Tree (4-beat warmup prevents startup transient mislabels)
  RhythmClass cls = RHYTHM_NSR;
  if (rrCount_ < 5) {
    cls = RHYTHM_NSR;
  } else if (currentHrBpm_ <= 52.0f) {
    cls = RHYTHM_SLOW;
  } else if (currentHrBpm_ >= 120.0f) {
    cls = RHYTHM_FAST;
  } else if (rrCv >= 0.13f && irregPairs >= 3) {
    cls = bimodalEctopic ? RHYTHM_EXTRA : RHYTHM_IRREG;
  } else if (rrCv < 0.12f && morphCount_ >= 3 && (med3Qms >= 48.0f || med3Mae > theta * 1.10f)) {
    cls = RHYTHM_WIDE;
  } else if ((isPremature || isCompPause) && (qms >= 46.0f || mae > theta)) {
    cls = RHYTHM_EXTRA;
  } else {
    cls = RHYTHM_NSR;
  }

  uint8_t isAnom = (cls != RHYTHM_NSR) ? 1 : 0;
  if (isAnom) anomStreak_++;
  else anomStreak_ = 0;

  if (anomCount_ < ANOM_HIST_LEN) {
    anomHist_[anomCount_++] = isAnom;
  } else {
    memmove(anomHist_, anomHist_ + 1, ANOM_HIST_LEN - 1);
    anomHist_[ANOM_HIST_LEN - 1] = isAnom;
  }

  int recentAnoms = 0;
  for (int i = 0; i < anomCount_; ++i) recentAnoms += anomHist_[i];

  // Multi-second persistence gate on real sensor; immediate after 4-beat warmup in Test Signal mode
  bool persistentIrregularity = testInjectMode_ || (anomStreak_ >= 3) || (recentAnoms >= 3);

  TriageState triage = TRIAGE_NORMAL;
  RhythmClass reportedCls = RHYTHM_NSR;
  if (cls == RHYTHM_NSR || !persistentIrregularity) {
    triage = TRIAGE_NORMAL;
    reportedCls = RHYTHM_NSR;
  } else if (
    cls == RHYTHM_SLOW ||
    cls == RHYTHM_IRREG ||
    (cls == RHYTHM_FAST && currentHrBpm_ >= 150.0f) ||
    (cls == RHYTHM_EXTRA && recentAnoms >= 4)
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
