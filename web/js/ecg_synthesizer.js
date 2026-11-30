/**
 * 2-Lead Precordial Chest Patch ECG Synthesizer (250 Hz)
 *
 * Models a bipolar sternal patch vector (V_ECG = V_Inferior - V_Superior)
 * with realistic Gaussian PQRST morphology, 10 cardiac rhythm pathologies,
 * and ambulatory artifact / hardware fault injectors.
 */

export const SAMPLE_RATE = 250; // Hz (ESP32-S3 12-bit SAR ADC DMA stream)

export const RHYTHM_PRESETS = {
  NSR: {
    id: 'NSR',
    name: 'Normal Sinus',
    code: 'N',
    defaultHr: 72,
    severity: 'normal',
    description: 'Regular sinus rhythm'
  },
  PVC: {
    id: 'PVC',
    name: 'PVC',
    code: 'V',
    defaultHr: 76,
    severity: 'warning',
    description: 'Ventricular ectopy'
  },
  BIGEMINY: {
    id: 'BIGEMINY',
    name: 'Bigeminy',
    code: 'V',
    defaultHr: 82,
    severity: 'critical',
    description: 'Alternating N-V beats'
  },
  AFIB: {
    id: 'AFIB',
    name: 'AFib',
    code: 'AF',
    defaultHr: 108,
    severity: 'critical',
    description: 'Irregular R-R, no P-wave'
  },
  VTACH: {
    id: 'VTACH',
    name: 'VTach',
    code: 'VT',
    defaultHr: 174,
    severity: 'critical',
    description: 'Rapid wide-complex rhythm'
  },
  BRADY: {
    id: 'BRADY',
    name: 'Bradycardia',
    code: 'BR',
    defaultHr: 42,
    severity: 'critical',
    description: 'Slow sinus rate (<50 BPM)'
  },
  TACHY: {
    id: 'TACHY',
    name: 'Tachycardia',
    code: 'TA',
    defaultHr: 138,
    severity: 'warning',
    description: 'Elevated sinus rate'
  },
  APB: {
    id: 'APB',
    name: 'APB',
    code: 'A',
    defaultHr: 78,
    severity: 'warning',
    description: 'Premature atrial beat'
  },
  LBBB: {
    id: 'LBBB',
    name: 'LBBB',
    code: 'L',
    defaultHr: 74,
    severity: 'warning',
    description: 'Broad notched QRS'
  },
  ST_DEV: {
    id: 'ST_DEV',
    name: 'ST Deviation',
    code: 'ST',
    defaultHr: 84,
    severity: 'warning',
    description: 'Elevated ST segment'
  }
};

function gaussian(x, mu, sigma, amp) {
  const z = (x - mu) / sigma;
  return amp * Math.exp(-0.5 * z * z);
}

// Deterministic-friendly Box-Muller Gaussian PRNG
export class SeededRNG {
  constructor(seed = 42) {
    this.state = seed >>> 0;
  }
  next() {
    // Mulberry32
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gaussian(mean = 0, std = 1) {
    const u1 = Math.max(1e-7, this.next());
    const u2 = this.next();
    return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

/**
 * Evaluate a single beat waveform at normalized phase u in [0, 1)
 * where R-peak is located at u = 0.0 (wrapping cleanly at u = 1.0 -> next R-peak).
 * This aligns naturally with R-to-R segmentation!
 */
export function evaluateBeatMorphology(u, beatType, params = {}) {
  // Wrap u into [0, 1)
  const p = ((u % 1) + 1) % 1;
  // Circular distance to R-peak at 0/1
  const dR = p > 0.5 ? p - 1.0 : p;

  const rAmp = params.rAmp ?? 1.0;
  const pAmp = params.pAmp ?? 0.13;
  const tAmp = params.tAmp ?? 0.28;
  const qrsScale = params.qrsScale ?? 1.0;
  const tCenter = params.tCenter ?? 0.33;
  const pCenter = params.pCenter ?? 0.83;

  if (beatType === 'V' || beatType === 'PVC') {
    // Wide, bizarre ectopic ventricular beat: deep notched S / broad R, discordant inverted T, no P-wave
    let v = 0;
    v += gaussian(dR, 0.0, 0.036 * qrsScale, 1.05 * rAmp);
    v += gaussian(dR, 0.055 * qrsScale, 0.042 * qrsScale, -0.78 * rAmp);
    v += gaussian(p, 0.28, 0.085, -0.42 * rAmp); // Discordant inverted broad T
    v += gaussian(p, 0.14, 0.04, -0.18 * rAmp);
    return v;
  }

  if (beatType === 'VT') {
    // Ventricular tachycardia: rapid wide monomorphic sine-like ventricular wave
    let v = 0;
    v += gaussian(dR, 0.0, 0.075, 1.05 * rAmp);
    v += gaussian(p, 0.28, 0.11, -0.68 * rAmp);
    v += gaussian(p, 0.65, 0.14, -0.15 * rAmp);
    return v;
  }

  if (beatType === 'L' || beatType === 'LBBB') {
    // Broad notched M-shaped QRS + discordant T-wave
    let v = 0;
    v += gaussian(p, pCenter, 0.032, pAmp);
    v += gaussian(dR, -0.022, 0.022, 0.72 * rAmp);
    v += gaussian(dR, 0.004, 0.015, 0.32 * rAmp); // notch dip relative to twin peaks
    v += gaussian(dR, 0.028, 0.024, 0.86 * rAmp);
    v += gaussian(dR, 0.075, 0.028, -0.22 * rAmp);
    v += gaussian(p, tCenter + 0.04, 0.068, -0.32 * rAmp); // discordant T
    return v;
  }

  if (beatType === 'ST') {
    // Sinus beat with marked ST-segment elevation ("tombstone" / ischemic shift)
    let v = 0;
    v += gaussian(p, pCenter, 0.032, pAmp);
    v += gaussian(dR, -0.028 * qrsScale, 0.009 * qrsScale, -0.11 * rAmp);
    v += gaussian(dR, 0.0, 0.013 * qrsScale, 1.0 * rAmp);
    v += gaussian(dR, 0.026 * qrsScale, 0.011 * qrsScale, -0.08 * rAmp);
    // Elevated ST dome merging into T
    v += gaussian(p, 0.14, 0.065, 0.34 * rAmp);
    v += gaussian(p, tCenter, 0.065, 0.36 * rAmp);
    return v;
  }

  if (beatType === 'AF') {
    // Absent P-wave, narrow QRS, normal-ish T-wave (fibrillatory f-waves added externally)
    let v = 0;
    v += gaussian(dR, -0.026 * qrsScale, 0.009 * qrsScale, -0.10 * rAmp);
    v += gaussian(dR, 0.0, 0.013 * qrsScale, 1.0 * rAmp);
    v += gaussian(dR, 0.028 * qrsScale, 0.011 * qrsScale, -0.22 * rAmp);
    v += gaussian(p, tCenter, 0.056, tAmp * rAmp);
    return v;
  }

  if (beatType === 'A' || beatType === 'APB') {
    // Premature beat with inverted/biphasic ectopic P-wave
    let v = 0;
    v += gaussian(p, pCenter + 0.03, 0.026, -0.10);
    v += gaussian(dR, -0.026 * qrsScale, 0.009 * qrsScale, -0.10 * rAmp);
    v += gaussian(dR, 0.0, 0.013 * qrsScale, 0.96 * rAmp);
    v += gaussian(dR, 0.028 * qrsScale, 0.011 * qrsScale, -0.21 * rAmp);
    v += gaussian(p, tCenter, 0.055, tAmp * 0.95 * rAmp);
    return v;
  }

  // Normal Sinus Beat ('N') - clean 2-lead precordial sternal patch morphology
  let v = 0;
  v += gaussian(p, pCenter, 0.031, pAmp * rAmp);                           // P-wave (atrial depol)
  v += gaussian(dR, -0.027 * qrsScale, 0.0085 * qrsScale, -0.10 * rAmp);   // Q-wave
  v += gaussian(dR, 0.0, 0.0125 * qrsScale, 1.0 * rAmp);                   // R-peak
  v += gaussian(dR, 0.027 * qrsScale, 0.0105 * qrsScale, -0.22 * rAmp);    // S-wave
  v += gaussian(p, tCenter, 0.058, tAmp * rAmp);                           // T-wave (ventr repol)
  return v;
}

/**
 * Generate a clean resampled 300-sample R-to-R normalized segment for training/evaluation.
 */
export function generateTrainingSegment(beatType = 'N', rng = new SeededRNG(1), hrBpm = null) {
  const hr = hrBpm ?? (58 + rng.next() * 54); // 58..112 BPM plausible normal range
  const rrSec = 60 / hr;
  // Bazett-like QT scaling: at faster HR, T-wave occupies slightly larger fraction of R-R
  const tCenter = Math.min(0.44, Math.max(0.24, 0.30 / Math.sqrt(rrSec)));
  const pCenter = Math.min(0.87, Math.max(0.76, 1.0 - 0.15 / rrSec));
  const qrsScale = Math.min(1.25, Math.max(0.75, 0.82 / rrSec));
  const params = {
    rAmp: 0.92 + rng.next() * 0.16,
    pAmp: 0.11 + rng.next() * 0.05,
    tAmp: 0.24 + rng.next() * 0.09,
    qrsScale,
    tCenter,
    pCenter
  };

  const seg = new Float32Array(300);
  let minV = Infinity;
  let maxV = -Infinity;

  for (let i = 0; i < 300; i++) {
    const u = i / 299;
    let val = evaluateBeatMorphology(u, beatType, params);
    if (beatType === 'AF') {
      val += 0.045 * Math.sin(2 * Math.PI * 6.5 * u + rng.next() * 0.5)
           + 0.025 * Math.sin(2 * Math.PI * 11.2 * u);
    }
    // Tiny realistic physiological micro-noise
    val += rng.gaussian(0, 0.008);
    seg[i] = val;
    if (val < minV) minV = val;
    if (val > maxV) maxV = val;
  }

  const span = Math.max(1e-5, maxV - minV);
  for (let i = 0; i < 300; i++) {
    seg[i] = (seg[i] - minV) / span;
  }
  return seg;
}

/**
 * Stateful Real-Time 250 Hz 2-Lead ECG Stream Synthesizer
 */
export class EcgSynthesizer {
  constructor(seed = 1337) {
    this.rng = new SeededRNG(seed);
    this.sampleRate = SAMPLE_RATE;
    this.sampleIndex = 0;
    this.timeSec = 0;

    // Configurable parameters
    this.rhythm = 'NSR';
    this.targetHr = 72;          // BPM

    // Artifacts & Faults
    this.baselineWander = 0.06;  // 0..1
    this.emgNoise = 0.03;        // 0..1
    this.powerline50Hz = 0.02;   // 0..1
    this.leadOff = false;
    this.motionBurstSamplesLeft = 0;

    // Internal beat oscillator state
    this.beatIndex = 0;
    this.phaseInBeat = 0.0;      // [0, 1)
    this.currentBeatType = 'N';
    this.currentRrSec = 60 / 72;
    this.currentBeatParams = { rAmp: 1.0, pAmp: 0.13, tAmp: 0.28, qrsScale: 1.0, tCenter: 0.33, pCenter: 0.83 };
    this.pendingCompensatory = false;

    this.wanderPhase = 0;
    this.afibPhase1 = 0;
    this.afibPhase2 = 1.7;
  }

  setRhythm(rhythmId, applyDefaults = true) {
    if (!RHYTHM_PRESETS[rhythmId]) return;
    this.rhythm = rhythmId;
    if (applyDefaults) {
      this.targetHr = RHYTHM_PRESETS[rhythmId].defaultHr;
    }
  }

  triggerMotionBurst(durationSec = 3.5) {
    this.motionBurstSamplesLeft = Math.round(durationSec * this.sampleRate);
  }

  _startNextBeat() {
    this.beatIndex++;
    const baseRr = 60 / Math.max(30, Math.min(220, this.targetHr));

    let rr = baseRr * (1 + this.rng.gaussian(0, 0.015));
    let beatType = 'N';

    switch (this.rhythm) {
      case 'NSR':
      case 'BRADY':
      case 'TACHY':
        beatType = 'N';
        break;
      case 'PVC':
        if (this.pendingCompensatory) {
          beatType = 'N';
          rr = baseRr * 1.32; // Full compensatory pause after PVC
          this.pendingCompensatory = false;
        } else if (this.beatIndex % 5 === 0) {
          beatType = 'V';
          rr = baseRr * 0.68; // Premature ectopic beat
          this.pendingCompensatory = true;
        } else {
          beatType = 'N';
        }
        break;
      case 'BIGEMINY':
        if (this.beatIndex % 2 === 0) {
          beatType = 'V';
          rr = baseRr * 0.72;
        } else {
          beatType = 'N';
          rr = baseRr * 1.28;
        }
        break;
      case 'AFIB':
        beatType = 'AF';
        // Irregularly irregular R-R intervals (high variance)
        rr = baseRr * (0.62 + this.rng.next() * 0.78);
        break;
      case 'VTACH':
        beatType = 'VT';
        rr = baseRr * (0.96 + this.rng.next() * 0.08);
        break;
      case 'APB':
        if (this.beatIndex % 4 === 0) {
          beatType = 'A';
          rr = baseRr * 0.66; // Premature atrial depolarization
        } else {
          beatType = 'N';
          rr = baseRr * 1.08;
        }
        break;
      case 'LBBB':
        beatType = 'L';
        break;
      case 'ST_DEV':
        beatType = 'ST';
        break;
      default:
        beatType = 'N';
    }

    this.currentBeatType = beatType;
    this.currentRrSec = Math.max(0.24, Math.min(2.0, rr));

    const rAmp = 1.0 + this.rng.gaussian(0, 0.02);
    const tCenter = Math.min(0.44, Math.max(0.24, 0.30 / Math.sqrt(this.currentRrSec)));
    const pCenter = Math.min(0.87, Math.max(0.76, 1.0 - 0.15 / this.currentRrSec));
    const qrsScale = Math.min(1.25, Math.max(0.75, 0.82 / this.currentRrSec));

    this.currentBeatParams = {
      rAmp,
      pAmp: 0.13 + this.rng.gaussian(0, 0.008),
      tAmp: 0.28 + this.rng.gaussian(0, 0.015),
      qrsScale,
      tCenter,
      pCenter
    };
  }

  /**
   * Generate one 250 Hz sample.
   * Returns { rawMv, cleanMv, adc12bit, isRPeak, beatType, leadOff }
   */
  nextSample() {
    const dt = 1 / this.sampleRate;
    this.sampleIndex++;
    this.timeSec += dt;

    // Advance cardiac phase
    const prevPhase = this.phaseInBeat;
    this.phaseInBeat += dt / this.currentRrSec;
    let isRPeak = false;
    if (this.phaseInBeat >= 1.0) {
      this.phaseInBeat -= 1.0;
      this._startNextBeat();
      isRPeak = true;
    } else if (prevPhase === 0 && this.sampleIndex === 1) {
      isRPeak = true;
    }

    // Clean biopotential (in mV, nominal R-peak ~ 1.2 mV)
    let cleanMv = 1.2 * evaluateBeatMorphology(this.phaseInBeat, this.currentBeatType, this.currentBeatParams);

    if (this.rhythm === 'AFIB') {
      this.afibPhase1 += 2 * Math.PI * 6.2 * dt;
      this.afibPhase2 += 2 * Math.PI * 8.7 * dt;
      cleanMv += 0.055 * Math.sin(this.afibPhase1) + 0.035 * Math.sin(this.afibPhase2);
    }

    // Add realistic ambulatory artifacts
    let rawMv = cleanMv;
    this.wanderPhase += 2 * Math.PI * 0.28 * dt;
    if (this.baselineWander > 0) {
      rawMv += this.baselineWander * 0.65 * Math.sin(this.wanderPhase);
    }
    if (this.powerline50Hz > 0) {
      rawMv += this.powerline50Hz * 0.55 * Math.sin(2 * Math.PI * 50 * this.timeSec);
    }
    if (this.emgNoise > 0) {
      rawMv += this.rng.gaussian(0, this.emgNoise * 0.32);
    }
    if (this.motionBurstSamplesLeft > 0) {
      this.motionBurstSamplesLeft--;
      const burstEnv = Math.sin((this.motionBurstSamplesLeft / 12) * 0.7);
      rawMv += 1.65 * burstEnv + this.rng.gaussian(0, 0.55);
    }

    if (this.leadOff) {
      // Disconnected patch floats toward rail with strong 50 Hz mains pickup & noise
      rawMv = 1.85 + 0.65 * Math.sin(2 * Math.PI * 50 * this.timeSec) + this.rng.gaussian(0, 0.18);
    }

    // Map to 12-bit unipolar SAR ADC (0..4095 representing 0..3.3V, mid-rail 2048 = 0 mV, gain ~ 600 LSB/mV)
    const adc12bit = Math.max(0, Math.min(4095, Math.round(2048 + rawMv * 600)));

    return {
      sampleIndex: this.sampleIndex,
      timeSec: this.timeSec,
      rawMv,
      cleanMv,
      adc12bit,
      isRPeak,
      beatType: this.currentBeatType,
      leadOff: this.leadOff
    };
  }
}
