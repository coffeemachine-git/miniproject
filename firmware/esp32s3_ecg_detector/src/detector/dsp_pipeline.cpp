#include "dsp_pipeline.h"
#include <math.h>
#include <string.h>

static constexpr float TWO_PI_F = 6.28318530718f;

void BiquadFilter::initNotch(float fs, float f0, float q) {
  float w0 = TWO_PI_F * f0 / fs;
  float alpha = sinf(w0) / (2.0f * q);
  float cosw = cosf(w0);
  float a0 = 1.0f + alpha;
  b0 = 1.0f / a0;
  b1 = (-2.0f * cosw) / a0;
  b2 = 1.0f / a0;
  a1 = (-2.0f * cosw) / a0;
  a2 = (1.0f - alpha) / a0;
  reset();
}

void BiquadFilter::initHighPass(float fs, float fc, float q) {
  float w0 = TWO_PI_F * fc / fs;
  float alpha = sinf(w0) / (2.0f * q);
  float cosw = cosf(w0);
  float a0 = 1.0f + alpha;
  b0 = (1.0f + cosw) / (2.0f * a0);
  b1 = -(1.0f + cosw) / a0;
  b2 = (1.0f + cosw) / (2.0f * a0);
  a1 = (-2.0f * cosw) / a0;
  a2 = (1.0f - alpha) / a0;
  reset();
}

void BiquadFilter::initLowPass(float fs, float fc, float q) {
  float w0 = TWO_PI_F * fc / fs;
  float alpha = sinf(w0) / (2.0f * q);
  float cosw = cosf(w0);
  float a0 = 1.0f + alpha;
  b0 = (1.0f - cosw) / (2.0f * a0);
  b1 = (1.0f - cosw) / a0;
  b2 = (1.0f - cosw) / (2.0f * a0);
  a1 = (-2.0f * cosw) / a0;
  a2 = (1.0f - alpha) / a0;
  reset();
}

void EcgDspPipeline::init() {
  notch50_.initNotch(ECG_SAMPLE_RATE_HZ, 50.0f, 12.0f);
  hpf05_.initHighPass(ECG_SAMPLE_RATE_HZ, 0.5f);
  // 4th-order cascaded 35 Hz Butterworth LPF (2x 2nd-order sections) for smooth, low-EMG ECG
  lpf35a_.initLowPass(ECG_SAMPLE_RATE_HZ, 35.0f, 0.5411961f);
  lpf35b_.initLowPass(ECG_SAMPLE_RATE_HZ, 35.0f, 1.3065630f);
  hfFilter_.initHighPass(ECG_SAMPLE_RATE_HZ, 38.0f);
  lfFilter_.initLowPass(ECG_SAMPLE_RATE_HZ, 0.6f);
  qrsHpf_.initHighPass(ECG_SAMPLE_RATE_HZ, 5.0f);
  qrsLpf_.initLowPass(ECG_SAMPLE_RATE_HZ, 18.0f);

  memset(filtRing_, 0, sizeof(filtRing_));
  memset(mwiBuf_, 0, sizeof(mwiBuf_));
  sampleIdx_ = 0;
  beatId_ = 0;
  mwiIdx_ = 0;
  mwiSum_ = 0.0f;
  prevQrs_ = 0.0f;
  spki_ = 0.08f;
  npki_ = 0.005f;
  inPeak_ = false;
  peakVal_ = 0.0f;
  peakIdx_ = 0;
  lastRPeakSlope_ = 0.0f;
  lastRPeakIdx_ = -1000;
  sqaFiltEnergy_ = 0.05f;
  sqaHfEnergy_ = 0.0f;
  sqaLfEnergy_ = 0.0f;
  sqaSatCount_ = 0.0f;
  prevFiltMv_ = 0.0f;
  leadOffSamples_ = 0;
  motionHoldSamples_ = 0;
  sqaStatus_ = SQA_CLEAN;
  sqaScore_ = 98;
}

void EcgDspPipeline::updateSqa(float notchedMv, float filtMv, uint16_t adc12bit, bool hwLeadOff) {
  float hf = hfFilter_.process(notchedMv);
  float lf = lfFilter_.process(notchedMv);

  float filtE = filtMv * filtMv;
  float hfE = hf * hf;
  float lfE = lf * lf;

  float aFilt = (filtE > sqaFiltEnergy_) ? (1.0f / 40.0f) : (1.0f / 220.0f);
  float aHf   = (hfE   > sqaHfEnergy_)   ? (1.0f / 25.0f) : (1.0f / 220.0f);
  float aLf   = (lfE   > sqaLfEnergy_)   ? (1.0f / 80.0f) : (1.0f / 220.0f);

  sqaFiltEnergy_ = (1.0f - aFilt) * sqaFiltEnergy_ + aFilt * filtE;
  sqaHfEnergy_   = (1.0f - aHf)   * sqaHfEnergy_   + aHf   * hfE;
  sqaLfEnergy_   = (1.0f - aLf)   * sqaLfEnergy_   + aLf   * lfE;

  float slewMv = fabsf(filtMv - prevFiltMv_);
  prevFiltMv_ = filtMv;

  bool suddenSpike = (adc12bit <= 40 || adc12bit >= 4055 ||
                      fabsf(notchedMv) > 2.0f ||
                      fabsf(filtMv) > 1.95f ||
                      slewMv > 0.70f);
  float aSat = suddenSpike ? (1.0f / 15.0f) : (1.0f / 180.0f);
  sqaSatCount_ = (1.0f - aSat) * sqaSatCount_ + aSat * (suddenSpike ? 1.0f : 0.0f);

  if (hwLeadOff) {
    leadOffSamples_ = (leadOffSamples_ < 250) ? leadOffSamples_ + 2 : 250;
  } else {
    leadOffSamples_ = (leadOffSamples_ > 3) ? leadOffSamples_ - 3 : 0;
  }

  if (leadOffSamples_ > 40 || (hwLeadOff && sqaSatCount_ > 0.25f)) {
    motionHoldSamples_ = 250;
    sqaStatus_ = SQA_LEAD_OFF;
    sqaScore_ = 0;
    return;
  }

  float sigRms = sqrtf(sqaFiltEnergy_ > 1e-6f ? sqaFiltEnergy_ : 1e-6f);
  float hfRms  = sqrtf(sqaHfEnergy_ > 0.0f ? sqaHfEnergy_ : 0.0f);
  float lfRms  = sqrtf(sqaLfEnergy_ > 0.0f ? sqaLfEnergy_ : 0.0f);

  float denom = sigRms > 0.08f ? sigRms : 0.08f;
  float hfRatio = hfRms / denom;
  float lfRatio = lfRms / denom;

  // Raw signal quality responds to low-level EMG fuzz (hfRatio) and baseline wander (lfRatio)
  float rawScore = 100.0f;
  if (hfRatio > 0.35f) rawScore -= fminf(70.0f, (hfRatio - 0.35f) * 120.0f);
  if (lfRatio > 0.95f) rawScore -= fminf(45.0f, (lfRatio - 0.95f) * 40.0f);
  if (sqaSatCount_ > 0.05f) rawScore -= fminf(75.0f, sqaSatCount_ * 240.0f);
  if (sigRms < 0.04f) rawScore -= 75.0f;
  if (sigRms > 0.85f) rawScore -= fminf(72.0f, (sigRms - 0.85f) * 100.0f);
  if (rawScore < 0.0f) rawScore = 0.0f;
  if (rawScore > 100.0f) rawScore = 100.0f;

  // Only extend hold from RAW noise (never from capped score) so recovery is guaranteed
  if (suddenSpike) {
    motionHoldSamples_ = 375; // 1.5s settle after sudden bump
  } else if (rawScore < 58.0f) {
    if (motionHoldSamples_ < 200) motionHoldSamples_ = 200; // 0.8s settle after low-level motion
  } else if (motionHoldSamples_ > 0) {
    motionHoldSamples_--;
  }

  float displayScore = (motionHoldSamples_ > 0 && rawScore > 50.0f) ? 50.0f : rawScore;
  sqaScore_ = static_cast<uint8_t>(lroundf(displayScore));
  sqaStatus_ = (rawScore < 58.0f || motionHoldSamples_ > 0) ? SQA_NOISY : SQA_CLEAN;
}

bool EcgDspPipeline::extractSegment(uint32_t startIdx, uint32_t endIdx, float rPeakAmpMv, RrSegmentMsg& outMsg) {
  uint32_t rrSamples = endIdx - startIdx;
  if (rrSamples < 50 || rrSamples > 625) return false;

  beatId_++;
  outMsg.beatId = beatId_;
  outMsg.endSampleIdx = endIdx;
  outMsg.rrMs = static_cast<uint16_t>((rrSamples * 1000UL) / ECG_SAMPLE_RATE_HZ);
  outMsg.rPeakAmpMv = rPeakAmpMv;
  outMsg.sqaStatus = static_cast<uint8_t>(sqaStatus_);
  outMsg.sqaScore = sqaScore_;

  // Linear resample R-to-R segment to fixed 300 samples and normalize [0, 1]
  float minV = 1e9f;
  float maxV = -1e9f;
  for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
    float pos = static_cast<float>(startIdx) + (static_cast<float>(i) * static_cast<float>(rrSamples - 1)) / 299.0f;
    uint32_t i0 = static_cast<uint32_t>(pos);
    float frac = pos - static_cast<float>(i0);
    float v0 = filtRing_[i0 & ECG_RING_MASK];
    float v1 = filtRing_[(i0 + 1) & ECG_RING_MASK];
    float v = v0 + frac * (v1 - v0);
    outMsg.seg300[i] = v;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }

  float span = maxV - minV;
  if (span < 1e-5f) span = 1e-5f;
  float invSpan = 1.0f / span;
  for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
    outMsg.seg300[i] = (outMsg.seg300[i] - minV) * invSpan;
  }

  // Per-segment spike/artifact check
  float segMaxAbs = 0.0f;
  float segDiffSum = 0.0f;
  float prevV = filtRing_[startIdx & ECG_RING_MASK];
  for (uint32_t k = startIdx; k <= endIdx; ++k) {
    float fv = filtRing_[k & ECG_RING_MASK];
    float av = fabsf(fv);
    if (av > segMaxAbs) segMaxAbs = av;
    segDiffSum += fabsf(fv - prevV);
    prevV = fv;
  }
  float segMeanDiff = segDiffSum / static_cast<float>(rrSamples);
  float instHr = 60000.0f / static_cast<float>(outMsg.rrMs > 1 ? outMsg.rrMs : 1);
  outMsg.segmentCorrupted = (motionHoldSamples_ > 0) ||
                            (segMaxAbs > 1.95f) ||
                            (span > 2.60f) ||
                            (segMeanDiff > 0.24f && instHr < 145.0f);
  return true;
}

bool EcgDspPipeline::processSample(uint16_t adc12bit, bool hwLeadOff, float& outFiltMv, RrSegmentMsg& outMsg) {
  sampleIdx_++;
  float rawMv = (static_cast<float>(adc12bit) - ADC_MID_RAIL) / ADC_LSB_PER_MV;

  // 50 Hz Notch -> 0.5 Hz HPF -> 4th-order 35 Hz Butterworth LPF
  float notched = notch50_.process(rawMv);
  float filtMv = lpf35b_.process(lpf35a_.process(hpf05_.process(notched)));
  outFiltMv = filtMv;
  filtRing_[sampleIdx_ & ECG_RING_MASK] = filtMv;

  updateSqa(notched, filtMv, adc12bit, hwLeadOff);

  // Pan-Tompkins adaptive R-Peak detector with T-wave slope rejection
  float qrsBp = qrsLpf_.process(qrsHpf_.process(filtMv));
  float deriv = qrsBp - prevQrs_;
  prevQrs_ = qrsBp;
  float sq = deriv * deriv;

  mwiSum_ -= mwiBuf_[mwiIdx_];
  mwiBuf_[mwiIdx_] = sq;
  mwiSum_ += sq;
  mwiIdx_ = (mwiIdx_ + 1) % MWI_LEN;
  float mwi = mwiSum_ / static_cast<float>(MWI_LEN);

  float threshold = npki_ + 0.30f * (spki_ - npki_);
  bool segReady = false;
  bool peakPassed = inPeak_ && (mwi < peakVal_ * 0.65f || (sampleIdx_ - peakIdx_) >= 14);

  if (mwi > threshold && !peakPassed && (static_cast<int64_t>(sampleIdx_) - lastRPeakIdx_) > REFRACTORY_SAMPLES) {
    if (!inPeak_) {
      inPeak_ = true;
      peakVal_ = mwi;
      peakIdx_ = sampleIdx_;
    } else if (mwi > peakVal_) {
      peakVal_ = mwi;
      peakIdx_ = sampleIdx_;
    }
  } else if (inPeak_) {
    inPeak_ = false;
    int64_t sinceLast = static_cast<int64_t>(peakIdx_) - lastRPeakIdx_;
    bool isTWave = (lastRPeakIdx_ > 0) &&
                   (sinceLast < TWAVE_WINDOW_SAMPLES) &&
                   (peakVal_ < 0.45f * lastRPeakSlope_);
    if (isTWave) {
      // Reject tall T-wave so it never creates fake short RR intervals
      npki_ = 0.125f * peakVal_ + 0.875f * npki_;
    } else {
      spki_ = 0.125f * peakVal_ + 0.875f * spki_;
      lastRPeakSlope_ = (lastRPeakSlope_ > 0.0f) ? (0.7f * lastRPeakSlope_ + 0.3f * peakVal_) : peakVal_;

      uint32_t bestIdx = peakIdx_;
      float bestAmp = -1e9f;
      for (uint32_t d = 0; d <= 34; ++d) {
        if (peakIdx_ < d) break;
        uint32_t idx = peakIdx_ - d;
        if (static_cast<int64_t>(idx) <= lastRPeakIdx_) break;
        float val = filtRing_[idx & ECG_RING_MASK];
        if (val > bestAmp) {
          bestAmp = val;
          bestIdx = idx;
        }
      }

      if ((static_cast<int64_t>(bestIdx) - lastRPeakIdx_) >= REFRACTORY_SAMPLES) {
        if (lastRPeakIdx_ > 0) {
          segReady = extractSegment(static_cast<uint32_t>(lastRPeakIdx_), bestIdx, bestAmp, outMsg);
        }
        lastRPeakIdx_ = static_cast<int64_t>(bestIdx);
      }
    }
  } else {
    npki_ = 0.125f * mwi + 0.875f * npki_;
    float floorSpki = npki_ * 2.2f;
    spki_ *= 0.9992f;
    if (spki_ < floorSpki) spki_ = floorSpki;
  }

  return segReady;
}
