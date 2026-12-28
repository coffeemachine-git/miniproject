#include "autoencoder_espdl.h"

#ifdef USE_ESPDL_MODEL

#include <math.h>
#include "dl_model_base.hpp"

#if __has_include("espdl_model_config.h")
#include "espdl_model_config.h"
#else
#error "Missing src/detector/espdl_model_config.h! Run training/CardioPatch_PTBXL_ESPDL_Colab.ipynb and copy espdl_model_config.h into src/detector/."
#endif

void EspdlAutoencoder::init() {
  mu_           = 0.022f;
  sigma_        = 0.005f;
  activeTheta_  = 0.042f; // AD8232 hardware baseline (auto-calibrates on first 8 resting beats)
  userOverride_ = false;
  resetCalibration();

  if (!model_) {
    model_ = new dl::Model(
      reinterpret_cast<const char*>(cardiopatch_ecg_cnn_s3_espdl),
      fbs::MODEL_LOCATION_IN_FLASH_RODATA
    );
  }
}

void EspdlAutoencoder::resetCalibration(bool testInjectMode) {
  testInjectMode_ = testInjectMode;
  userOverride_   = false;
  calCount_       = 0;
  calSum_         = 0.0f;
  calSumSq_       = 0.0f;
  if (testInjectMode_) {
    mu_          = ESPDL_NORM_MAE_MU;
    sigma_       = ESPDL_NORM_MAE_SIGMA;
    activeTheta_ = 0.0165f; // mu + 2.5*sigma: prevents normal INT8 beats from triggering false alerts
  } else {
    mu_          = 0.022f;
    sigma_       = 0.005f;
    activeTheta_ = 0.042f;
  }
}

void EspdlAutoencoder::calibrateBaseline(float mae, float hrBpm) {
  if (testInjectMode_ || userOverride_ || calCount_ >= 8) return;
  if (hrBpm < 50.0f || hrBpm > 110.0f || mae <= 0.002f || mae > 0.075f) return;

  calCount_++;
  calSum_   += mae;
  calSumSq_ += mae * mae;
  if (calCount_ >= 6) {
    float mean = calSum_ / static_cast<float>(calCount_);
    float var  = (calSumSq_ / static_cast<float>(calCount_)) - (mean * mean);
    float sd   = sqrtf(var > 0.0f ? var : 0.0f);
    if (sd < 0.0045f) sd = 0.0045f;
    float th = mean + 3.5f * sd;
    if (th < 0.038f) th = 0.038f;
    if (th > 0.085f) th = 0.085f;
    mu_          = mean;
    sigma_       = sd;
    activeTheta_ = th;
  }
}

void EspdlAutoencoder::setTheta(float t) {
  if (t < 0.005f) t = 0.005f;
  if (t > 0.250f) t = 0.250f;
  activeTheta_  = t;
  userOverride_ = true;
}

float EspdlAutoencoder::infer(const float* inSeg300, float* outRecon300) {
  if (!model_) {
    for (int i = 0; i < ECG_SEGMENT_LEN; ++i) outRecon300[i] = inSeg300[i];
    return 0.0f;
  }

  auto inputs = model_->get_inputs();
  auto outputs = model_->get_outputs();
  if (inputs.empty() || outputs.empty()) {
    return 0.0f;
  }

  dl::TensorBase* inTensor  = inputs.begin()->second;
  dl::TensorBase* outTensor = outputs.begin()->second;
  if (!inTensor || !outTensor ||
      inTensor->get_size() < ECG_SEGMENT_LEN ||
      outTensor->get_size() < ECG_SEGMENT_LEN) {
    return 0.0f;
  }

  // Quantize [0, 1] normalized ECG beat into ESP-DL input tensor using its power-of-2 exponent
  if (inTensor->dtype == dl::DATA_TYPE_INT16) {
    int16_t* inPtr = inTensor->get_element_ptr<int16_t>();
    const float rescale = DL_RESCALE(inTensor->exponent);
    for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
      inPtr[i] = dl::quantize<int16_t>(inSeg300[i], rescale);
    }
  } else {
    int8_t* inPtr = inTensor->get_element_ptr<int8_t>();
    const float rescale = DL_RESCALE(inTensor->exponent);
    for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
      inPtr[i] = dl::quantize<int8_t>(inSeg300[i], rescale);
    }
  }

  model_->run();

  // Dequantize reconstruction back to float and compute MAE
  float mae = 0.0f;
  const float scale = DL_SCALE(outTensor->exponent);
  if (outTensor->dtype == dl::DATA_TYPE_INT16) {
    const int16_t* outPtr = outTensor->get_element_ptr<int16_t>();
    for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
      float rec = dl::dequantize(outPtr[i], scale);
      outRecon300[i] = rec;
      mae += fabsf(inSeg300[i] - rec);
    }
  } else {
    const int8_t* outPtr = outTensor->get_element_ptr<int8_t>();
    for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
      float rec = dl::dequantize(outPtr[i], scale);
      outRecon300[i] = rec;
      mae += fabsf(inSeg300[i] - rec);
    }
  }

  return mae / static_cast<float>(ECG_SEGMENT_LEN);
}

#endif // USE_ESPDL_MODEL
