#pragma once
#include "ecg_config.h"

struct BiquadFilter {
  float b0, b1, b2, a1, a2;
  float z1 = 0.0f;
  float z2 = 0.0f;

  void initNotch(float fs, float f0, float q);
  void initHighPass(float fs, float fc, float q = 0.70710678f);
  void initLowPass(float fs, float fc, float q = 0.70710678f);
  inline float process(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
  void reset() { z1 = 0.0f; z2 = 0.0f; }
};

class EcgDspPipeline {
public:
  void init();

  /**
   * Process a single 250 Hz ADC sample on Core 0.
   * Returns true if a complete R-to-R segment has been extracted into outMsg.
   */
  bool processSample(uint16_t adc12bit, bool hwLeadOff, float& outFiltMv, RrSegmentMsg& outMsg);

  SqaStatus getSqaStatus() const { return sqaStatus_; }
  uint8_t   getSqaScore()  const { return sqaScore_; }
  uint32_t  getSampleIdx() const { return sampleIdx_; }
  void      getSqaDebug(float& humRatio, float& lfRatio, float& hfRatio, float& qrsRms) const {
    humRatio = lastHumRatio_;
    lfRatio  = lastLfRatio_;
    hfRatio  = lastHfRatio_;
    qrsRms   = lastQrsRms_;
  }

private:
  void updateSqa(float rawMv, float notchedMv, float filtMv, float qrsBp, uint16_t adc12bit, bool hwLeadOff);
  bool extractSegment(uint32_t startIdx, uint32_t endIdx, float rPeakAmpMv, RrSegmentMsg& outMsg);

  BiquadFilter notch50_;
  BiquadFilter hpf05_;
  BiquadFilter lpf35a_;
  BiquadFilter lpf35b_;
  BiquadFilter hfFilter_;
  BiquadFilter lfFilter_;
  BiquadFilter qrsHpf_;
  BiquadFilter qrsLpf_;

  uint32_t sampleIdx_ = 0;
  uint32_t beatId_    = 0;
  float    filtRing_[ECG_RING_SIZE] = {0};

  // Pan-Tompkins adaptive state
  static constexpr int MWI_LEN = 30;
  float    prevQrs_ = 0.0f;
  float    mwiBuf_[MWI_LEN] = {0};
  int      mwiIdx_ = 0;
  float    mwiSum_ = 0.0f;
  float    spki_   = 0.08f;
  float    npki_   = 0.005f;
  bool     inPeak_ = false;
  float    peakVal_ = 0.0f;
  uint32_t peakIdx_ = 0;
  float    lastRPeakSlope_ = 0.0f;
  int64_t  lastRPeakIdx_ = -1000;
  static constexpr int REFRACTORY_SAMPLES = 60; // 240 ms @ 250 Hz
  static constexpr int TWAVE_WINDOW_SAMPLES = 75; // 300 ms T-wave slope check window

  // SQA & scale-invariant motion gate state
  float     sqaFiltEnergy_ = 0.0f;
  float     sqaQrsEnergy_  = 0.0f;
  float     sqaBaseQrs_    = 0.25f;
  float     sqaQrsPeak_    = 0.50f;
  float     sqaHumEnergy_  = 0.0f;
  float     sqaHfEnergy_   = 0.0f;
  float     sqaLfEnergy_   = 0.0f;
  float     sqaDcMean_     = 0.0f;
  float     sqaSatCount_   = 0.0f;
  float     lastHumRatio_  = 0.0f;
  float     lastLfRatio_   = 0.0f;
  float     lastHfRatio_   = 0.0f;
  float     lastQrsRms_    = 0.0f;
  int       leadOffSamples_    = 0;
  int       railClipStreak_    = 0;
  int       motionHoldSamples_ = 0;
  SqaStatus sqaStatus_ = SQA_CLEAN;
  uint8_t   sqaScore_  = 98;
};
