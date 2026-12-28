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
  hfFilter_.initHighPass(ECG_SAMPLE_RATE_HZ, 28.0f);
  lfFilter_.initLowPass(ECG_SAMPLE_RATE_HZ, 2.2f);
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
  sqaQrsEnergy_  = 0.02f;
  sqaBaseQrs_    = 0.25f;
  sqaQrsPeak_    = 0.80f;
  sqaHumEnergy_  = 0.0f;
  sqaHfEnergy_   = 0.0f;
  sqaLfEnergy_   = 0.0f;
  sqaDcMean_     = 0.0f;
  sqaSatCount_   = 0.0f;
  lastHumRatio_  = 0.0f;
  lastLfRatio_   = 0.0f;
  lastHfRatio_   = 0.0f;
  lastQrsRms_    = 0.0f;
  leadOffSamples_ = 0;
  railClipStreak_ = 0;
  motionHoldSamples_ = 0;
  sqaStatus_ = SQA_CLEAN;
  sqaScore_ = 98;
}

void EcgDspPipeline::updateSqa(float rawMv, float notchedMv, float filtMv, float qrsBp, uint16_t adc12bit, bool hwLeadOff) {
  // 50 Hz mains hum removed by notch (surges when ground/RLD moves)
  float hum = rawMv - notchedMv;
  // Remove static DC offset before low-frequency (0.2-2.2 Hz) motion sway filter
  sqaDcMean_ += 0.002f * (notchedMv - sqaDcMean_);
  float acNotched = notchedMv - sqaDcMean_;

  float hf = hfFilter_.process(notchedMv);
  float lf = lfFilter_.process(acNotched);

  float filtE = filtMv * filtMv;
  float qrsE  = qrsBp * qrsBp;
  float humE  = hum * hum;
  float hfE   = hf * hf;
  float lfE   = lf * lf;

  float aFilt = (filtE > sqaFiltEnergy_) ? (1.0f / 40.0f) : (1.0f / 220.0f);
  float aQrs  = (qrsE  > sqaQrsEnergy_)  ? (1.0f / 45.0f) : (1.0f / 240.0f);
  float aHum  = (humE  > sqaHumEnergy_)  ? (1.0f / 25.0f) : (1.0f / 180.0f);
  float aHf   = (hfE   > sqaHfEnergy_)   ? (1.0f / 25.0f) : (1.0f / 200.0f);
  float aLf   = (lfE   > sqaLfEnergy_)   ? (1.0f / 50.0f) : (1.0f / 200.0f);

  sqaFiltEnergy_ = (1.0f - aFilt) * sqaFiltEnergy_ + aFilt * filtE;
  sqaQrsEnergy_  = (1.0f - aQrs)  * sqaQrsEnergy_  + aQrs  * qrsE;
  sqaHumEnergy_  = (1.0f - aHum)  * sqaHumEnergy_  + aHum  * humE;
  sqaHfEnergy_   = (1.0f - aHf)   * sqaHfEnergy_   + aHf   * hfE;
  sqaLfEnergy_   = (1.0f - aLf)   * sqaLfEnergy_   + aLf   * lfE;

  // Peak envelope of 5-18 Hz QRS band (half-life ~1.1s) for scale-invariant crest factor
  float absQrs = fabsf(qrsBp);
  if (absQrs > sqaQrsPeak_) {
    sqaQrsPeak_ = absQrs;
  } else {
    sqaQrsPeak_ *= 0.9975f;
  }

  // Only treat SUSTAINED ADC rail pinning (>=12 samples / 48 ms) as clipping,
  // never a 1-5 sample tall precordial R-peak tip touching 3.3V!
  bool atRail = (adc12bit <= 10 || adc12bit >= 4085);
  if (atRail) {
    if (railClipStreak_ < 100) railClipStreak_++;
  } else {
    railClipStreak_ = 0;
  }
  bool railClip = (railClipStreak_ >= 12);
  float aSat = railClip ? (1.0f / 12.0f) : (1.0f / 180.0f);
  sqaSatCount_ = (1.0f - aSat) * sqaSatCount_ + aSat * (railClip ? 1.0f : 0.0f);

  if (hwLeadOff) {
    leadOffSamples_ = (leadOffSamples_ < 250) ? leadOffSamples_ + 2 : 250;
  } else {
    leadOffSamples_ = (leadOffSamples_ > 3) ? leadOffSamples_ - 3 : 0;
  }

  if (leadOffSamples_ > 40 || (hwLeadOff && sqaSatCount_ > 0.25f)) {
    motionHoldSamples_ = 250;
    sqaBaseQrs_ = 0.0f; // Re-lock amplitude baseline when electrodes re-attach
    sqaStatus_ = SQA_LEAD_OFF;
    sqaScore_ = 0;
    return;
  }

  float qrsRms = sqrtf(sqaQrsEnergy_  > 1e-6f ? sqaQrsEnergy_  : 1e-6f);
  float humRms = sqrtf(sqaHumEnergy_  > 0.0f  ? sqaHumEnergy_  : 0.0f);
  float hfRms  = sqrtf(sqaHfEnergy_   > 0.0f  ? sqaHfEnergy_   : 0.0f);
  float lfRms  = sqrtf(sqaLfEnergy_   > 0.0f  ? sqaLfEnergy_   : 0.0f);

  // Scale-invariant noise ratios referenced to 5-18 Hz QRS RMS
  float qrsDenom = qrsRms > 0.05f ? qrsRms : 0.05f;
  float humRatio = humRms / qrsDenom;
  float hfRatio  = hfRms  / qrsDenom;
  float lfRatio  = lfRms  / qrsDenom;
  float crest    = sqaQrsPeak_ / qrsDenom;

  // Self-adapting personal QRS amplitude baseline (never gated on sqaStatus_ so it cannot latch)
  bool spectrallyClean = (humRatio < 0.35f && lfRatio < 1.15f && hfRatio < 0.85f && !railClip);
  if (sqaBaseQrs_ <= 0.01f) {
    sqaBaseQrs_ = qrsRms;
  } else if (spectrallyClean) {
    sqaBaseQrs_ += 0.004f * (qrsRms - sqaBaseQrs_);
  } else if (qrsRms < sqaBaseQrs_) {
    sqaBaseQrs_ += 0.002f * (qrsRms - sqaBaseQrs_);
  }
  float burstRatio = qrsRms / (sqaBaseQrs_ > 0.08f ? sqaBaseQrs_ : 0.08f);

  lastHumRatio_ = humRatio;
  lastLfRatio_  = lfRatio;
  lastHfRatio_  = hfRatio;
  lastQrsRms_   = qrsRms;

  // Scale-invariant SQA: works identically for low-amplitude limb leads AND high-amplitude precordial leads
  // Only apply crest/burst penalties when spectral noise is also present, so clean VTACH is never called Noise
  bool hasNoiseFloor = (humRatio > 0.18f || lfRatio > 0.85f || hfRatio > 0.30f);
  float rawScore = 100.0f;
  if (humRatio > 0.35f)     rawScore -= fminf(65.0f, (humRatio - 0.35f) * 70.0f);
  if (lfRatio  > 1.15f)     rawScore -= fminf(60.0f, (lfRatio  - 1.15f) * 40.0f);
  if (hfRatio  > 0.85f)     rawScore -= fminf(65.0f, (hfRatio  - 0.85f) * 90.0f);
  if (hasNoiseFloor && crest < 1.85f)    rawScore -= fminf(65.0f, (1.85f - crest) * 75.0f);
  if (hasNoiseFloor && burstRatio > 2.40f) rawScore -= fminf(65.0f, (burstRatio - 2.40f) * 45.0f);
  if (sqaSatCount_ > 0.12f) rawScore -= fminf(75.0f, (sqaSatCount_ - 0.12f) * 260.0f);
  if (qrsRms < 0.020f)      rawScore -= 70.0f;
  if (rawScore < 0.0f) rawScore = 0.0f;
  if (rawScore > 100.0f) rawScore = 100.0f;

  // Only extend hold from RAW noise (never from capped score) so recovery is guaranteed
  if (railClip || (hasNoiseFloor && burstRatio > 3.0f)) {
    motionHoldSamples_ = 300; // 1.2s settle after rail clip or sudden motion burst
  } else if (rawScore < 65.0f) {
    if (motionHoldSamples_ < 175) motionHoldSamples_ = 175; // 0.7s settle after motion/hum noise
  } else if (motionHoldSamples_ > 0) {
    motionHoldSamples_--;
  }

  float displayScore = (motionHoldSamples_ > 0 && rawScore > 55.0f) ? 55.0f : rawScore;
  sqaScore_ = static_cast<uint8_t>(lroundf(displayScore));
  sqaStatus_ = (rawScore < 65.0f || motionHoldSamples_ > 0) ? SQA_NOISY : SQA_CLEAN;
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

  // Scale-invariant per-segment roughness check (normalized by beat span, never raw amplitude)
  float segDiffSum = 0.0f;
  float prevV = filtRing_[startIdx & ECG_RING_MASK];
  for (uint32_t k = startIdx; k <= endIdx; ++k) {
    float fv = filtRing_[k & ECG_RING_MASK];
    segDiffSum += fabsf(fv - prevV);
    prevV = fv;
  }
  float segMeanDiff = segDiffSum / static_cast<float>(rrSamples);
  float normRoughness = segMeanDiff / span;
  float instHr = 60000.0f / static_cast<float>(outMsg.rrMs > 1 ? outMsg.rrMs : 1);
  outMsg.segmentCorrupted = (motionHoldSamples_ > 0) ||
                            (sqaStatus_ != SQA_CLEAN) ||
                            (normRoughness > 0.14f && instHr < 145.0f);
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

  // Pan-Tompkins adaptive R-Peak detector with T-wave slope rejection
  float qrsBp = qrsLpf_.process(qrsHpf_.process(filtMv));
  updateSqa(rawMv, notched, filtMv, qrsBp, adc12bit, hwLeadOff);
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
                   (peakVal_ < 0.35f * lastRPeakSlope_);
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
