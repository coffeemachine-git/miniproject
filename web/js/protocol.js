/**
 * Shared BLE 5.0 GATT Protocol Codec for CardioPatch-S3
 * Matches firmware/esp32s3_ecg_detector/src/ble_telemetry.cpp and testbench/server.mjs
 */

export const BLE_UUIDS = {
  service:  '6e400001-b5a3-f393-e0a9-e50e24dcca9e',
  charEcg:  '6e400002-b5a3-f393-e0a9-e50e24dcca9e',
  charTel:  '6e400003-b5a3-f393-e0a9-e50e24dcca9e',
  charDiag: '6e400004-b5a3-f393-e0a9-e50e24dcca9e',
  charCmd:  '6e400005-b5a3-f393-e0a9-e50e24dcca9e'
};

export const SQA_LABELS = ['Clean', 'Noisy', 'Lead Off'];
export const TRIAGE_LABELS = ['Normal', 'Suppress', 'Defer', 'Retain'];
export const RHYTHM_NAMES = [
  'Normal Sinus',
  'PVC',
  'Bigeminy',
  'AFib',
  'VTach',
  'Bradycardia',
  'Tachycardia',
  'APB',
  'Bundle Block',
  'ST Deviation',
  'Artifact'
];
export const RHYTHM_SHORT = ['NSR', 'PVC', 'BIG', 'AFib', 'VTach', 'Brady', 'Tachy', 'APB', 'LBBB', 'ST', 'Noise'];

/**
 * Decode any binary BLE GATT notification DataView into a structured JS object.
 */
export function decodeBlePacket(dataView) {
  if (!dataView || dataView.byteLength < 2) return null;
  const pktType = dataView.getUint8(0);

  if (pktType === 0x01 && dataView.byteLength >= 6) {
    // Live ECG 250 Hz burst
    const count = dataView.getUint8(1);
    const startSampleIdx = dataView.getUint32(2, true);
    const samplesMv = new Float32Array(count);
    for (let i = 0; i < count && 6 + i * 2 + 1 < dataView.byteLength; i++) {
      samplesMv[i] = dataView.getInt16(6 + i * 2, true) / 1000.0;
    }
    return { type: 'ecg', startSampleIdx, samplesMv };
  }

  if (pktType === 0x02 && dataView.byteLength >= 32) {
    // 32-byte Vital Telemetry summary
    const sqaStatus = dataView.getUint8(1);
    const sqaScore = dataView.getUint8(2);
    const batteryPct = dataView.getUint8(3);
    const hrBpm = dataView.getUint16(4, true) / 10.0;
    const lastRrMs = dataView.getUint16(8, true);
    const hrvRmssdMs = dataView.getUint16(10, true);
    const powerMode = dataView.getUint8(15);
    const inferLatencyUs = dataView.getUint16(16, true);
    const mae = dataView.getUint16(18, true) / 10000.0;
    const theta = dataView.getUint16(20, true) / 10000.0;
    const triageState = dataView.getUint8(22);
    const rhythmClass = dataView.getUint8(23);
    const rPeakAmpMv = dataView.getUint16(24, true) / 1000.0;
    const retainedCount = dataView.getUint16(26, true);
    const deferredCount = dataView.getUint16(28, true);
    const suppressedCount = dataView.getUint16(30, true);

    return {
      type: 'telemetry',
      sqaStatus,
      sqaLabel: SQA_LABELS[sqaStatus] || 'Unknown',
      sqaScore,
      batteryPct,
      hrBpm,
      lastRrMs,
      hrvRmssdMs,
      powerMode,
      inferLatencyMs: inferLatencyUs / 1000.0,
      mae,
      theta,
      triageState,
      triageLabel: TRIAGE_LABELS[triageState] || 'Normal',
      rhythmClass,
      rhythmName: RHYTHM_NAMES[rhythmClass] || 'Unknown',
      rhythmShort: RHYTHM_SHORT[rhythmClass] || '?',
      rPeakAmpMv,
      retainedCount,
      deferredCount,
      suppressedCount
    };
  }

  if (pktType === 0x03 && dataView.byteLength >= 316) {
    // 316-byte Autoencoder Beat Diagnostic + 150-point Input/Reconstruction Overlay
    const triageState = dataView.getUint8(1);
    const rhythmClass = dataView.getUint8(2);
    const sqaScore = dataView.getUint8(3);
    const beatId = dataView.getUint16(4, true);
    const rrMs = dataView.getUint16(6, true);
    const mae = dataView.getUint16(8, true) / 10000.0;
    const theta = dataView.getUint16(10, true) / 10000.0;
    const inferLatencyUs = dataView.getUint16(12, true);
    const hrBpm = dataView.getUint16(14, true) / 10.0;

    const input150 = new Float32Array(150);
    const recon150 = new Float32Array(150);
    for (let i = 0; i < 150; i++) {
      input150[i] = dataView.getUint8(16 + i) / 255.0;
      recon150[i] = dataView.getUint8(166 + i) / 255.0;
    }

    return {
      type: 'diag',
      beatId,
      triageState,
      triageLabel: TRIAGE_LABELS[triageState] || 'NORMAL',
      rhythmClass,
      rhythmName: RHYTHM_NAMES[rhythmClass] || 'Unknown',
      rhythmShort: RHYTHM_SHORT[rhythmClass] || '?',
      sqaScore,
      rrMs,
      hrBpm,
      mae,
      theta,
      inferLatencyMs: inferLatencyUs / 1000.0,
      input150,
      recon150,
      timestamp: Date.now()
    };
  }

  return null;
}

export function encodePowerModeCmd(liveStream) {
  return new Uint8Array([0x01, liveStream ? 1 : 0]);
}

export function encodeThetaCmd(theta) {
  const v = Math.max(50, Math.min(2500, Math.round(theta * 10000)));
  return new Uint8Array([0x02, v & 0xff, (v >> 8) & 0xff]);
}

export function encodeResetCountersCmd() {
  return new Uint8Array([0x04]);
}

export function encodeInputSourceCmd(bleInject) {
  return new Uint8Array([0x05, bleInject ? 1 : 0]);
}

export function encodeEcgInjectBurst(adcSamples, leadOff = false) {
  const rawLen = adcSamples ? adcSamples.length : 0;
  if (rawLen <= 0) return new Uint8Array(0);
  const count = Math.max(1, Math.min(25, rawLen));
  const buf = new Uint8Array(3 + count * 2);
  buf[0] = 0x06;
  buf[1] = leadOff ? 1 : 0;
  buf[2] = count;
  for (let i = 0; i < count; i++) {
    const v = Math.max(0, Math.min(4095, Math.round(adcSamples[i])));
    buf[3 + i * 2] = v & 0xff;
    buf[4 + i * 2] = (v >> 8) & 0xff;
  }
  return buf;
}
