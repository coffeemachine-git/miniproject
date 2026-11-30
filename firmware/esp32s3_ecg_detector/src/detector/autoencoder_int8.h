#pragma once
#include "ecg_config.h"
#include "model_weights.h"

/**
 * On-Device INT8 Quantized DNN Autoencoder (Core 1)
 * Architecture: 300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300
 * Footprint: ~175.5 KB Flash (static PROGMEM INT8 weights), ~2.4 KB static SRAM scratch arena
 * Target Latency: ~9 ms on ESP32-S3 Xtensa LX7 @ 240 MHz
 */
class Int8Autoencoder {
public:
  void init();

  /**
   * Run forward pass on normalized 300-sample R-to-R segment.
   * Writes reconstructed waveform to outRecon300 and returns MAE(x, x_hat).
   */
  float infer(const float* inSeg300, float* outRecon300);

  float getMu()    const { return AE_NORM_MAE_MU; }
  float getSigma() const { return AE_NORM_MAE_SIGMA; }
  float getTheta() const { return activeTheta_; }
  void  setTheta(float t);

private:
  void denseInt8(
    const float* x,
    float* y,
    int inDim,
    int outDim,
    const int8_t* wFlash,
    const float* bFlash,
    float scale,
    bool sigmoidAct
  );

  float bufA_[ECG_SEGMENT_LEN] = {0};
  float bufB_[ECG_SEGMENT_LEN] = {0};
  float activeTheta_ = 0.0517f; // Calibrated INT8 threshold (Table 10.2)
};
