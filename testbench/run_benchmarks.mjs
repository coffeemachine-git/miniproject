/**
 * Automated Headless Hardware-Free Validation & Benchmark Suite
 *
 * Tests the complete Virtual ESP32-S3 Detector Pipeline across:
 *   1. All 10 cardiac rhythm scenarios (NSR, PVC, BIGEMINY, AFIB, VTACH, BRADY, TACHY, APB, LBBB, ST_DEV)
 *   2. 50 Hz power-line interference notch rejection
 *   3. Ambulatory motion artifact burst SQA rejection & 3-Way Alarm Triage suppression
 *   4. Electrode lead-off detection
 *   5. Parity check between testbench/model_weights.json and firmware model_weights.h
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { EcgSynthesizer, RHYTHM_PRESETS, SAMPLE_RATE } from './ecg_synthesizer.mjs';
import {
  Esp32DetectorEngine,
  SQA_STATUS,
  TRIAGE_STATE,
  RHYTHM_CLASS,
  RHYTHM_SHORT
} from './esp32_detector_sim.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

function runScenario(rhythmId, durationSec = 18, overrides = {}) {
  const synth = new EcgSynthesizer(4242);
  const det = new Esp32DetectorEngine();
  synth.setRhythm(rhythmId, true);
  Object.assign(synth, overrides);

  const beats = [];
  const warmupSamples = 3 * SAMPLE_RATE; // 3s filter settling
  const totalSamples = (durationSec + 3) * SAMPLE_RATE;

  for (let i = 0; i < totalSamples; i++) {
    if (overrides.triggerBurstAtSec && i === Math.round((overrides.triggerBurstAtSec + 3) * SAMPLE_RATE)) {
      synth.triggerMotionBurst(3.5);
    }
    const s = synth.nextSample();
    const res = det.processSample(s.rawMv, s.adc12bit, s.leadOff);
    if (i >= warmupSamples && res.beatEvent) {
      beats.push(res.beatEvent);
    }
  }

  const avgMae = beats.length ? beats.reduce((a, b) => a + b.mae, 0) / beats.length : 0;
  const retained = beats.filter((b) => b.triageState === TRIAGE_STATE.RETAIN).length;
  const deferred = beats.filter((b) => b.triageState === TRIAGE_STATE.DEFER).length;
  const suppressed = beats.filter((b) => b.triageState === TRIAGE_STATE.SUPPRESS).length;
  const normal = beats.filter((b) => b.triageState === TRIAGE_STATE.NORMAL).length;
  const classCounts = {};
  for (const b of beats) {
    const k = RHYTHM_SHORT[b.rhythmClass];
    classCounts[k] = (classCounts[k] || 0) + 1;
  }

  return {
    rhythmId,
    beats: beats.length,
    hrDetected: det.currentHrBpm,
    hrTarget: synth.targetHr,
    avgMae,
    sqaScore: det.sqaScore,
    sqaStatus: det.sqaStatus,
    normal,
    retained,
    deferred,
    suppressed,
    classCounts
  };
}

let passed = 0;
let failed = 0;
function check(name, cond, detail) {
  if (cond) {
    passed++;
    console.log(`  [PASS] ${name} (${detail})`);
  } else {
    failed++;
    console.log(`  [FAIL] ${name} (${detail})`);
  }
}

console.log('====================================================================');
console.log('  ESP32-S3 CardioPatch — Automated Hardware-Free Validation Suite');
console.log('====================================================================\n');

console.log('1) Cardiac Rhythm Classification & INT8 Autoencoder Benchmarks:');
for (const id of Object.keys(RHYTHM_PRESETS)) {
  const r = runScenario(id, 18);
  const flagged = r.retained + r.deferred;
  const summary = `HR=${r.hrDetected.toFixed(1)}/${r.hrTarget} | MAE=${r.avgMae.toFixed(4)} | N=${r.normal} RET=${r.retained} DEF=${r.deferred} SUP=${r.suppressed} | ${JSON.stringify(r.classCounts)}`;
  if (id === 'NSR') {
    check(`NSR low false alarm`, r.retained === 0 && r.normal >= r.beats * 0.85, summary);
  } else if (['VTACH', 'AFIB', 'BIGEMINY', 'BRADY'].includes(id)) {
    check(`${id} critical detection (RETAIN)`, r.retained >= 1, summary);
  } else {
    check(`${id} anomaly detection (RETAIN/DEFER)`, flagged >= 1, summary);
  }
}

console.log('\n2) 50 Hz Power-Line Notch Filter Immunity:');
const notchRes = runScenario('NSR', 15, { powerline50Hz: 0.9, emgNoise: 0.02, baselineWander: 0.15 });
check(
  'Heavy 50 Hz mains hum filtered cleanly without false RETAIN alarms',
  notchRes.retained === 0 && notchRes.sqaStatus === SQA_STATUS.CLEAN,
  `SQA=${notchRes.sqaScore}, MAE=${notchRes.avgMae.toFixed(4)}, RET=${notchRes.retained}`
);

console.log('\n3) Ambulatory Motion Burst -> SQA Gate & 3-Way Suppression:');
const motionRes = runScenario('NSR', 16, { triggerBurstAtSec: 6.0 });
check(
  'Motion artifact burst suppressed (zero RETAIN false alarms)',
  motionRes.retained === 0 && motionRes.suppressed >= 1,
  `RET=${motionRes.retained}, SUP=${motionRes.suppressed}, DEF=${motionRes.deferred}`
);

console.log('\n4) Electrode Lead-Off Fault Detection:');
const leadOffRes = runScenario('NSR', 8, { leadOff: true });
check(
  'Electrode detachment triggers SQA LEAD_OFF state',
  leadOffRes.sqaStatus === SQA_STATUS.LEAD_OFF && leadOffRes.sqaScore === 0,
  `sqaStatus=${leadOffRes.sqaStatus}, sqaScore=${leadOffRes.sqaScore}`
);

console.log('\n5) Firmware <-> Test Bench Weight Parity Check:');
const jsonW = JSON.parse(fs.readFileSync(path.join(__dirname, 'model_weights.json'), 'utf-8'));
const hdrPath = path.join(ROOT, 'firmware', 'esp32s3_ecg_detector', 'src', 'detector', 'model_weights.h');
const hdrTxt = fs.readFileSync(hdrPath, 'utf-8');
check(
  'C++ model_weights.h matches model_weights.json architecture & size',
  hdrTxt.includes(`Total INT8 weights: ${jsonW.totalWeights} bytes`) && hdrTxt.includes('AE_ENC1_W') && hdrTxt.includes('AE_DEC3_W'),
  `${jsonW.totalWeights} INT8 weights (~${(jsonW.int8Bytes / 1024).toFixed(1)} KB)`
);

console.log('\n====================================================================');
console.log(`  RESULT: ${passed} passed, ${failed} failed`);
console.log('====================================================================');
process.exit(failed > 0 ? 1 : 0);
