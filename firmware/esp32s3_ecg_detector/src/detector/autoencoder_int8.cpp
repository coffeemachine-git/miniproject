#include "autoencoder_int8.h"
#include <math.h>

void Int8Autoencoder::init() {
  activeTheta_ = (AE_DEFAULT_THETA > 0.048f) ? AE_DEFAULT_THETA : 0.0517f;
}

void Int8Autoencoder::setTheta(float t) {
  if (t < 0.005f) t = 0.005f;
  if (t > 0.250f) t = 0.250f;
  activeTheta_ = t;
}

void Int8Autoencoder::denseInt8(
  const float* x,
  float* y,
  int inDim,
  int outDim,
  const int8_t* wFlash,
  const float* bFlash,
  float scale,
  bool sigmoidAct
) {
  for (int o = 0; o < outDim; ++o) {
    const int8_t* row = wFlash + (o * inDim);
    float acc = 0.0f;
    // Unroll by 4 for Xtensa LX7 FPU / SIMD pipelining
    int i = 0;
    for (; i <= inDim - 4; i += 4) {
      acc += static_cast<float>(row[i])     * x[i]
           + static_cast<float>(row[i + 1]) * x[i + 1]
           + static_cast<float>(row[i + 2]) * x[i + 2]
           + static_cast<float>(row[i + 3]) * x[i + 3];
    }
    for (; i < inDim; ++i) {
      acc += static_cast<float>(row[i]) * x[i];
    }
    float val = acc * scale + bFlash[o];
    if (!sigmoidAct) {
      y[o] = (val > 0.0f) ? val : 0.0f;
    } else {
      y[o] = (val >= 0.0f) ? (1.0f / (1.0f + expf(-val)))
                           : (expf(val) / (1.0f + expf(val)));
    }
  }
}

float Int8Autoencoder::infer(const float* inSeg300, float* outRecon300) {
  // Encoder: 300 -> 300 -> 128 -> 32
  denseInt8(inSeg300, bufA_, AE_ENC1_IN, AE_ENC1_OUT, AE_ENC1_W, AE_ENC1_B, AE_ENC1_SCALE, false);
  denseInt8(bufA_,    bufB_, AE_ENC2_IN, AE_ENC2_OUT, AE_ENC2_W, AE_ENC2_B, AE_ENC2_SCALE, false);
  denseInt8(bufB_,    bufA_, AE_ENC3_IN, AE_ENC3_OUT, AE_ENC3_W, AE_ENC3_B, AE_ENC3_SCALE, false);

  // Decoder: 32 -> 32 -> 128 -> 300 (Sigmoid)
  denseInt8(bufA_,    bufB_, AE_DEC1_IN, AE_DEC1_OUT, AE_DEC1_W, AE_DEC1_B, AE_DEC1_SCALE, false);
  denseInt8(bufB_,    bufA_, AE_DEC2_IN, AE_DEC2_OUT, AE_DEC2_W, AE_DEC2_B, AE_DEC2_SCALE, false);
  denseInt8(bufA_, outRecon300, AE_DEC3_IN, AE_DEC3_OUT, AE_DEC3_W, AE_DEC3_B, AE_DEC3_SCALE, true);

  float mae = 0.0f;
  for (int i = 0; i < ECG_SEGMENT_LEN; ++i) {
    mae += fabsf(inSeg300[i] - outRecon300[i]);
  }
  return mae / static_cast<float>(ECG_SEGMENT_LEN);
}
