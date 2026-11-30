/**
 * INT8 Quantization-Aware DNN Autoencoder Trainer (Zero-Dependency Node.js)
 *
 * Implements the exact architecture from Section 6.2 & 6.4 of the Synopsis Paper:
 *   Input(300) -> Dense(300, ReLU) -> Dense(128, ReLU) -> Dense(32, ReLU)
 *              -> Dense(32, ReLU)  -> Dense(128, ReLU) -> Dense(300, Sigmoid)
 *   Loss: Mean Absolute Error (MAE)
 *   Quantization: QAT fake-quantization -> Symmetric per-layer INT8 export
 *   Threshold: theta = mu + sigma (computed on held-out normal INT8 MAE)
 *
 * Exports:
 *   1. testbench/model_weights.json
 *   2. firmware/esp32s3_ecg_detector/src/detector/model_weights.h
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateTrainingSegment, SeededRNG } from '../testbench/ecg_synthesizer.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

const LAYER_SPECS = [
  { name: 'enc1', inDim: 300, outDim: 300, act: 'relu' },
  { name: 'enc2', inDim: 300, outDim: 128, act: 'relu' },
  { name: 'enc3', inDim: 128, outDim: 32,  act: 'relu' },
  { name: 'dec1', inDim: 32,  outDim: 32,  act: 'relu' },
  { name: 'dec2', inDim: 32,  outDim: 128, act: 'relu' },
  { name: 'dec3', inDim: 128, outDim: 300, act: 'sigmoid' }
];

function createLayer(spec, rng) {
  const { inDim, outDim, act, name } = spec;
  const scale = act === 'relu' ? Math.sqrt(2 / inDim) : Math.sqrt(1 / inDim);
  const W = new Float32Array(outDim * inDim);
  const b = new Float32Array(outDim);
  for (let i = 0; i < W.length; i++) {
    W[i] = rng.gaussian(0, scale);
  }
  return {
    name,
    inDim,
    outDim,
    act,
    W,
    b,
    // Adam buffers
    mW: new Float32Array(W.length),
    vW: new Float32Array(W.length),
    mb: new Float32Array(b.length),
    vb: new Float32Array(b.length),
    // Grad accumulators
    gW: new Float32Array(W.length),
    gb: new Float32Array(b.length),
    // Activations cache for batch=1 micro-steps
    lastIn: new Float32Array(inDim),
    lastOut: new Float32Array(outDim)
  };
}

function fakeQuantizeWeight(W, outArr) {
  let maxAbs = 1e-8;
  for (let i = 0; i < W.length; i++) {
    const a = Math.abs(W[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 127;
  const invScale = 127 / maxAbs;
  for (let i = 0; i < W.length; i++) {
    let q = Math.round(W[i] * invScale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    outArr[i] = q * scale;
  }
  return scale;
}

function forwardSample(layers, x, useQat = false, qBufs = null) {
  let cur = x;
  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    layer.lastIn.set(cur);
    const { inDim, outDim, b, act, lastOut } = layer;
    let W = layer.W;
    if (useQat && qBufs) {
      fakeQuantizeWeight(layer.W, qBufs[l]);
      W = qBufs[l];
    }
    for (let o = 0; o < outDim; o++) {
      const row = o * inDim;
      let sum = b[o];
      for (let i = 0; i < inDim; i++) {
        sum += W[row + i] * cur[i];
      }
      if (act === 'relu') {
        lastOut[o] = sum > 0 ? sum : 0;
      } else {
        // Sigmoid
        lastOut[o] = sum >= 0 ? 1 / (1 + Math.exp(-sum)) : Math.exp(sum) / (1 + Math.exp(sum));
      }
    }
    cur = lastOut;
  }
  return cur;
}

function backwardSample(layers, x) {
  const outLayer = layers[layers.length - 1];
  const y = outLayer.lastOut;
  const N = x.length;
  let mae = 0;

  // dL/dy for smooth L1/MAE loss (Huber near 0 for clean gradients)
  let delta = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const diff = y[i] - x[i];
    mae += Math.abs(diff);
    const eps = 0.005;
    const dLdy = Math.abs(diff) < eps ? (diff / eps) / N : (diff > 0 ? 1 : -1) / N;
    // Sigmoid derivative: y * (1 - y)
    delta[i] = dLdy * y[i] * (1 - y[i]);
  }
  mae /= N;

  for (let l = layers.length - 1; l >= 0; l--) {
    const layer = layers[l];
    const { inDim, outDim, W, gW, gb, lastIn } = layer;
    const prevDelta = l > 0 ? new Float32Array(inDim) : null;

    for (let o = 0; o < outDim; o++) {
      const d = delta[o];
      if (d === 0) continue;
      gb[o] += d;
      const row = o * inDim;
      for (let i = 0; i < inDim; i++) {
        gW[row + i] += d * lastIn[i];
        if (prevDelta) {
          prevDelta[i] += W[row + i] * d;
        }
      }
    }

    if (prevDelta) {
      const prevOut = layers[l - 1].lastOut;
      for (let i = 0; i < inDim; i++) {
        if (prevOut[i] <= 0) prevDelta[i] = 0; // ReLU derivative
      }
      delta = prevDelta;
    }
  }
  return mae;
}

function adamStep(layers, batchSize, lr, step) {
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const corr1 = 1 - Math.pow(b1, step);
  const corr2 = 1 - Math.pow(b2, step);
  const invB = 1 / batchSize;

  for (const layer of layers) {
    const { W, b, mW, vW, mb, vb, gW, gb } = layer;
    for (let i = 0; i < W.length; i++) {
      const g = gW[i] * invB;
      gW[i] = 0;
      mW[i] = b1 * mW[i] + (1 - b1) * g;
      vW[i] = b2 * vW[i] + (1 - b2) * g * g;
      const mHat = mW[i] / corr1;
      const vHat = vW[i] / corr2;
      W[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
    }
    for (let i = 0; i < b.length; i++) {
      const g = gb[i] * invB;
      gb[i] = 0;
      mb[i] = b1 * mb[i] + (1 - b1) * g;
      vb[i] = b2 * vb[i] + (1 - b2) * g * g;
      const mHat = mb[i] / corr1;
      const vHat = vb[i] / corr2;
      b[i] -= lr * mHat / (Math.sqrt(vHat) + eps);
    }
  }
}

function quantizeModelInt8(layers) {
  return layers.map((layer) => {
    let maxAbs = 1e-8;
    for (let i = 0; i < layer.W.length; i++) {
      const a = Math.abs(layer.W[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs / 127;
    const invScale = 127 / maxAbs;
    const qW = new Int8Array(layer.W.length);
    for (let i = 0; i < layer.W.length; i++) {
      let q = Math.round(layer.W[i] * invScale);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      qW[i] = q;
    }
    return {
      name: layer.name,
      inDim: layer.inDim,
      outDim: layer.outDim,
      act: layer.act,
      scale,
      qW,
      b: new Float32Array(layer.b)
    };
  });
}

function inferInt8(qLayers, x) {
  let cur = x;
  for (const layer of qLayers) {
    const { inDim, outDim, scale, qW, b, act } = layer;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      const row = o * inDim;
      let acc = 0;
      for (let i = 0; i < inDim; i++) {
        acc += qW[row + i] * cur[i];
      }
      const val = acc * scale + b[o];
      if (act === 'relu') {
        out[o] = val > 0 ? val : 0;
      } else {
        out[o] = val >= 0 ? 1 / (1 + Math.exp(-val)) : Math.exp(val) / (1 + Math.exp(val));
      }
    }
    cur = out;
  }
  return cur;
}

function calcMae(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

async function main() {
  const t0 = performance.now();
  const rng = new SeededRNG(2026);

  console.log('=== ESP32-S3 CardioPatch INT8 DNN Autoencoder Trainer ===');
  console.log('Architecture: 300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300');

  // Generate Normal Sinus Rhythm training set (Section 5.2: normal segments <= 127 BPM)
  const NUM_TRAIN = 600;
  const NUM_VAL = 150;
  const trainSet = Array.from({ length: NUM_TRAIN }, () => generateTrainingSegment('N', rng));
  const valNormal = Array.from({ length: NUM_VAL }, () => generateTrainingSegment('N', rng));

  const layers = LAYER_SPECS.map((s) => createLayer(s, rng));
  const qBufs = layers.map((l) => new Float32Array(l.W.length));

  const EPOCHS = 18;
  const QAT_START_EPOCH = 13;
  const BATCH_SIZE = 16;
  let step = 0;

  for (let epoch = 1; epoch <= EPOCHS; epoch++) {
    const useQat = epoch >= QAT_START_EPOCH;
    const lr = epoch <= 10 ? 0.0022 : (useQat ? 0.0005 : 0.001);

    // Shuffle indices
    const idx = Array.from({ length: NUM_TRAIN }, (_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      const tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }

    let epochMae = 0;
    for (let start = 0; start < NUM_TRAIN; start += BATCH_SIZE) {
      const end = Math.min(NUM_TRAIN, start + BATCH_SIZE);
      for (let k = start; k < end; k++) {
        const seg = trainSet[idx[k]];
        forwardSample(layers, seg, useQat, qBufs);
        epochMae += backwardSample(layers, seg);
      }
      step++;
      adamStep(layers, end - start, lr, step);
    }
    epochMae /= NUM_TRAIN;
    if (epoch === 1 || epoch % 3 === 0 || epoch === EPOCHS) {
      console.log(`Epoch ${String(epoch).padStart(2, '0')}/${EPOCHS} [${useQat ? 'QAT ' : 'FP32'}] - Train MAE: ${epochMae.toFixed(5)}`);
    }
  }

  // Quantize to INT8
  const qModel = quantizeModelInt8(layers);

  // Calibrate dynamic threshold theta = mu + sigma on held-out Normal segments (Section 6.5)
  const normalMaes = valNormal.map((seg) => calcMae(seg, inferInt8(qModel, seg)));
  const mu = normalMaes.reduce((a, b) => a + b, 0) / normalMaes.length;
  const variance = normalMaes.reduce((a, v) => a + (v - mu) ** 2, 0) / normalMaes.length;
  const sigma = Math.sqrt(variance);
  const theta = mu + sigma; // Section 6.5 formula: theta = mu + sigma

  console.log('\n=== INT8 Quantized Autoencoder Calibration ===');
  console.log(`Normal MAE Mean (mu):      ${mu.toFixed(5)}`);
  console.log(`Normal MAE Std  (sigma):   ${sigma.toFixed(5)}`);
  console.log(`Threshold (theta=mu+sig):  ${theta.toFixed(5)}`);

  // Evaluate against all arrhythmia morphologies
  const evalTypes = [
    ['N', 'Normal Sinus Rhythm (NSR)'],
    ['V', 'Premature Ventricular Contraction (PVC)'],
    ['VT', 'Ventricular Tachycardia (VTach)'],
    ['L', 'Left Bundle Branch Block (LBBB)'],
    ['ST', 'ST-Segment Deviation (Ischemic)'],
    ['AF', 'Atrial Fibrillation (AFib)'],
    ['A', 'Atrial Premature Beat (APB)']
  ];

  console.log('\n=== INT8 Reconstruction Error Benchmark (50 beats/class) ===');
  for (const [code, label] of evalTypes) {
    const maes = [];
    let flagged = 0;
    for (let i = 0; i < 50; i++) {
      const hr = code === 'VT' ? 174 : (code === 'AF' ? 108 : null);
      const seg = generateTrainingSegment(code, rng, hr);
      const err = calcMae(seg, inferInt8(qModel, seg));
      maes.push(err);
      if (err > theta) flagged++;
    }
    const meanErr = maes.reduce((a, b) => a + b, 0) / maes.length;
    console.log(`${label.padEnd(42)} | MAE: ${meanErr.toFixed(5)} | Flagged: ${String(flagged).padStart(2)}/50 (${Math.round(flagged * 2)}%)`);
  }

  const totalWeights = qModel.reduce((s, l) => s + l.qW.length, 0);
  const totalBiases = qModel.reduce((s, l) => s + l.b.length, 0);
  const int8Bytes = totalWeights + totalBiases * 4;
  console.log(`\nModel Footprint: ${totalWeights} INT8 weights + ${totalBiases} FP32 biases = ${(int8Bytes / 1024).toFixed(1)} KB`);

  // 1. Export JSON for Hardware-Free Test Bench (base64 encoded int8 weights for fast compact load)
  const jsonOutPath = path.join(ROOT, 'testbench', 'model_weights.json');
  const jsonPayload = {
    architecture: '300-300-128-32-32-128-300',
    quantization: 'INT8_SYMMETRIC_PER_LAYER',
    inputLength: 300,
    mu,
    sigma,
    theta,
    totalWeights,
    totalBiases,
    int8Bytes,
    layers: qModel.map((l) => ({
      name: l.name,
      inDim: l.inDim,
      outDim: l.outDim,
      act: l.act,
      scale: l.scale,
      weightsBase64: Buffer.from(l.qW.buffer, l.qW.byteOffset, l.qW.byteLength).toString('base64'),
      bias: Array.from(l.b, (v) => Number(v.toFixed(6)))
    }))
  };
  fs.writeFileSync(jsonOutPath, JSON.stringify(jsonPayload, null, 2));
  console.log(`Exported Test Bench weights -> ${jsonOutPath}`);

  // 2. Export C++ Header for ESP32-S3 Flash Memory
  const headerPath = path.join(ROOT, 'firmware', 'esp32s3_ecg_detector', 'src', 'detector', 'model_weights.h');
  fs.mkdirSync(path.dirname(headerPath), { recursive: true });

  const lines = [];
  lines.push('#pragma once');
  lines.push('// Auto-generated by training/train_int8_autoencoder.mjs');
  lines.push('// ESP32-S3 INT8 Quantized DNN Autoencoder (300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300)');
  lines.push(`// Total INT8 weights: ${totalWeights} bytes (~${(int8Bytes / 1024).toFixed(1)} KB Flash)`);
  lines.push('#include <stdint.h>');
  lines.push('');
  lines.push('#ifdef ARDUINO');
  lines.push('#include <pgmspace.h>');
  lines.push('#else');
  lines.push('#ifndef PROGMEM');
  lines.push('#define PROGMEM');
  lines.push('#endif');
  lines.push('#endif');
  lines.push('');
  lines.push(`static constexpr int AE_INPUT_LEN = 300;`);
  lines.push(`static constexpr float AE_NORM_MAE_MU = ${mu.toFixed(7)}f;`);
  lines.push(`static constexpr float AE_NORM_MAE_SIGMA = ${sigma.toFixed(7)}f;`);
  lines.push(`static constexpr float AE_DEFAULT_THETA = ${theta.toFixed(7)}f;`);
  lines.push('');

  for (const l of qModel) {
    const up = l.name.toUpperCase();
    lines.push(`// Layer ${l.name}: ${l.inDim} -> ${l.outDim} (${l.act})`);
    lines.push(`static constexpr int AE_${up}_IN = ${l.inDim};`);
    lines.push(`static constexpr int AE_${up}_OUT = ${l.outDim};`);
    lines.push(`static constexpr float AE_${up}_SCALE = ${l.scale.toExponential(7)}f;`);
    lines.push(`static const int8_t AE_${up}_W[${l.qW.length}] PROGMEM = {`);
    for (let i = 0; i < l.qW.length; i += 24) {
      const slice = Array.from(l.qW.subarray(i, Math.min(i + 24, l.qW.length)));
      lines.push('  ' + slice.join(',') + (i + 24 < l.qW.length ? ',' : ''));
    }
    lines.push('};');
    lines.push(`static const float AE_${up}_B[${l.b.length}] PROGMEM = {`);
    for (let i = 0; i < l.b.length; i += 10) {
      const slice = Array.from(l.b.subarray(i, Math.min(i + 10, l.b.length)), (v) => v.toFixed(6) + 'f');
      lines.push('  ' + slice.join(', ') + (i + 10 < l.b.length ? ',' : ''));
    }
    lines.push('};');
    lines.push('');
  }

  fs.writeFileSync(headerPath, lines.join('\n'));
  console.log(`Exported ESP32-S3 Flash header -> ${headerPath}`);
  console.log(`Completed in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
