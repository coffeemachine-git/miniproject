#pragma once
#include "ecg_config.h"

namespace dl {
class Model;
}

/**
 * ESP-DL v3 Hardware-Accelerated 1D-CNN Autoencoder Backend (Core 1, ESP32-S3 PIE SIMD)
 * Enabled when compiled with -DUSE_ESPDL_MODEL=1 (PlatformIO env: esp32s3_espdl).
 */
class EspdlAutoencoder {
public:
  void init();

  /**
   * Run quantized 1D-CNN forward pass on normalized 300-sample R-to-R segment.
   * Writes reconstructed waveform to outRecon300 and returns MAE(x, x_hat).
   */
  float infer(const float* inSeg300, float* outRecon300);

  float getMu()    const { return mu_; }
  float getSigma() const { return sigma_; }
  float getTheta() const { return activeTheta_; }
  void  setTheta(float t);
  void  calibrateBaseline(float mae, float hrBpm);
  void  resetCalibration(bool testInjectMode = false);

private:
  dl::Model* model_          = nullptr;
  float      mu_             = 0.022f;
  float      sigma_          = 0.005f;
  float      activeTheta_    = 0.042f;
  bool       userOverride_   = false;
  bool       testInjectMode_ = false;
  int        calCount_       = 0;
  float      calSum_         = 0.0f;
  float      calSumSq_       = 0.0f;
};
