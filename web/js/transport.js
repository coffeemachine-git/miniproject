/**
 * Dual Hardware Transport Layer for CardioPatch-S3 Mobile Website
 *
 * Mode 1: 'sim'  -> Connects to Hardware-Free Test Bench WebSocket (/ws/ble)
 * Mode 2: 'ble'  -> Connects directly via Web Bluetooth (BLE 5.0) to a physical ESP32-S3 patch
 * Mode 3: 'wifi' -> Connects directly over Wi-Fi WebSocket (ws://<ip>/ws/ble) to ESP32-S3
 */

import {
  BLE_UUIDS,
  decodeBlePacket,
  encodeEcgInjectBurst,
  SQA_LABELS,
  TRIAGE_LABELS,
  RHYTHM_NAMES,
  RHYTHM_SHORT
} from './protocol.js?v=9';
import { EcgSynthesizer, evaluateBeatMorphology } from './ecg_synthesizer.js?v=9';

export class CardioTransport {
  constructor({ onPacket, onStatus }) {
    this.onPacket = onPacket;
    this.onStatus = onStatus;
    this.mode = 'disconnected';
    this.wifiHost = '192.168.4.1';
    this.ws = null;
    this.wsReconnectTimer = null;
    this.bleDevice = null;
    this.bleCmdChar = null;
    this._bleWriteChain = Promise.resolve();
    this._pendingBurstWrites = 0;
    this.bleInjectChunkSize = 25;
    this._demoTimer = null;
    this._demoSynth = null;
    this._demoState = null;
  }

  _emitStatus(state, label, mode = this.mode) {
    if (this.onStatus) this.onStatus({ state, label, mode });
  }

  _normalizeHost(host) {
    let clean = String(host || '').trim();
    clean = clean.replace(/^(https?|wss?):\/\//i, '');
    clean = clean.replace(/\/.*$/, '').trim();
    return clean || location.host || '192.168.4.1';
  }

  connectWifi(host = location.host) {
    const cleanHost = this._normalizeHost(host);
    this.disconnect();
    this.mode = 'wifi';
    this.wifiHost = cleanHost;
    this._emitStatus('connecting', 'Wi-Fi…', 'wifi');

    const useWss = location.protocol === 'https:' && cleanHost === location.host;
    const proto = useWss ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${cleanHost}/ws/ble`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    ws.onopen = () => {
      this._emitStatus('connected', 'Wi-Fi', 'wifi');
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const pkt = decodeBlePacket(new DataView(ev.data));
        if (pkt && this.onPacket) this.onPacket(pkt);
      }
    };

    ws.onclose = () => {
      if (this.mode === 'wifi') {
        this._emitStatus('disconnected', 'Wi-Fi Offline', 'wifi');
        clearTimeout(this.wsReconnectTimer);
        this.wsReconnectTimer = setTimeout(() => {
          if (this.mode === 'wifi') this.connectWifi(this.wifiHost);
        }, 2000);
      }
    };

    ws.onerror = () => {
      try { ws.close(); } catch {}
    };
  }

  connectDemo(synth = null) {
    this.disconnect();
    this.mode = 'demo';
    this._demoSynth = synth || new EcgSynthesizer(2026);
    const st = {
      theta: 0.015,
      powerMode: 1,
      beatId: 0,
      retainedCount: 0,
      deferredCount: 0,
      lastRrMs: 833,
      hrBpm: 72,
      hrvRmssdMs: 32,
      mae: 0.0095,
      triageState: 0,
      rhythmClass: 0,
      sqaStatus: 0,
      sqaScore: 98,
      tickCount: 0
    };
    this._demoState = st;
    this._emitStatus('connected', 'Demo', 'demo');

    const buildOverlay = (beatType, params) => {
      const arr = new Float32Array(150);
      let minV = Infinity;
      let maxV = -Infinity;
      for (let i = 0; i < 150; i++) {
        const v = evaluateBeatMorphology(i / 149, beatType, params);
        arr[i] = v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const span = Math.max(1e-5, maxV - minV);
      for (let i = 0; i < 150; i++) arr[i] = (arr[i] - minV) / span;
      return arr;
    };

    const emitTelemetry = () => {
      if (this.mode !== 'demo' || !this.onPacket) return;
      this.onPacket({
        type: 'telemetry',
        sqaStatus: st.sqaStatus,
        sqaLabel: SQA_LABELS[st.sqaStatus] || 'Good',
        sqaScore: st.sqaScore,
        batteryPct: 96,
        hrBpm: st.hrBpm,
        lastRrMs: st.lastRrMs,
        hrvRmssdMs: st.hrvRmssdMs,
        powerMode: st.powerMode,
        inferLatencyMs: 4.3,
        mae: st.mae,
        theta: st.theta,
        triageState: st.triageState,
        triageLabel: TRIAGE_LABELS[st.triageState] || 'Normal',
        rhythmClass: st.rhythmClass,
        rhythmName: RHYTHM_NAMES[st.rhythmClass] || 'Normal',
        rhythmShort: RHYTHM_SHORT[st.rhythmClass] || 'Normal',
        rPeakAmpMv: 1.18,
        retainedCount: st.retainedCount,
        deferredCount: st.deferredCount
      });
    };

    emitTelemetry();

    this._demoTimer = setInterval(() => {
      if (this.mode !== 'demo' || !this._demoSynth) return;
      const syn = this._demoSynth;
      const samplesMv = new Float32Array(10);
      let startIdx = syn.sampleIndex;
      let beatTriggered = false;

      for (let i = 0; i < 10; i++) {
        const s = syn.nextSample();
        samplesMv[i] = s.rawMv;
        if (s.isRPeak) beatTriggered = true;
      }

      st.sqaStatus = syn.leadOff ? 2 : (syn.motionBurstSamplesLeft > 0 ? 1 : 0);
      st.sqaScore = st.sqaStatus === 2 ? 0 : (st.sqaStatus === 1 ? 35 : (syn.powerline50Hz > 0.3 ? 84 : 98));

      if (this.onPacket && (st.powerMode === 1 || st.triageState === 3)) {
        this.onPacket({ type: 'ecg', startSampleIdx: startIdx, samplesMv });
      }

      if (beatTriggered) {
        st.beatId++;
        st.lastRrMs = Math.max(240, Math.min(2000, Math.round(syn.currentRrSec * 1000)));
        st.hrBpm = 60000 / st.lastRrMs;
        st.hrvRmssdMs = syn.rhythm === 'AFIB' ? 112 : (syn.rhythm === 'BIGEMINY' ? 88 : 28);

        let cls = 0;
        let mae = 0.009 + Math.random() * 0.002;
        if (st.sqaStatus !== 0) {
          cls = 10;
          mae = 0.008;
        } else {
          switch (syn.rhythm) {
            case 'PVC':      cls = syn.currentBeatType === 'V' ? 1 : 0; mae = cls ? 0.044 : 0.0095; break;
            case 'BIGEMINY': cls = syn.currentBeatType === 'V' ? 2 : 0; mae = cls ? 0.048 : 0.010;  break;
            case 'AFIB':     cls = 3; mae = 0.025 + Math.random() * 0.006; break;
            case 'VTACH':    cls = 4; mae = 0.068 + Math.random() * 0.008; break;
            case 'BRADY':    cls = 5; mae = 0.011; break;
            case 'TACHY':    cls = 6; mae = 0.013; break;
            case 'APB':      cls = syn.currentBeatType === 'A' ? 7 : 0; mae = cls ? 0.024 : 0.0095; break;
            case 'LBBB':     cls = 8; mae = 0.042 + Math.random() * 0.005; break;
            case 'ST_DEV':   cls = 9; mae = 0.036 + Math.random() * 0.004; break;
            default:         cls = 0; mae = 0.009 + Math.random() * 0.002; break;
          }
        }

        let tri = 0;
        if (st.sqaStatus !== 0 || cls === 0) {
          tri = 0;
        } else if (cls === 2 || cls === 3 || cls === 4 || cls === 5) {
          tri = 3;
          st.retainedCount++;
        } else if (mae > st.theta || cls === 6 || cls === 7) {
          tri = 2;
          st.deferredCount++;
        }

        st.rhythmClass = cls;
        st.mae = mae;
        st.triageState = tri;

        if (this.onPacket) {
          const input150 = buildOverlay(syn.currentBeatType, syn.currentBeatParams);
          const recon150 = buildOverlay('N', syn.currentBeatParams);
          this.onPacket({
            type: 'diag',
            beatId: st.beatId,
            triageState: tri,
            triageLabel: TRIAGE_LABELS[tri] || 'Normal',
            rhythmClass: cls,
            rhythmName: RHYTHM_NAMES[cls] || 'Normal',
            rhythmShort: RHYTHM_SHORT[cls] || 'Normal',
            sqaScore: st.sqaScore,
            rrMs: st.lastRrMs,
            hrBpm: st.hrBpm,
            mae: st.mae,
            theta: st.theta,
            inferLatencyMs: 4.3,
            input150,
            recon150,
            timestamp: Date.now()
          });
        }
      }

      if (++st.tickCount >= 12) {
        st.tickCount = 0;
        emitTelemetry();
      }
    }, 40);
  }

  connectSimulator() {
    this.connectDemo(this._demoSynth);
  }

  async connectWebBluetooth() {
    if (!navigator.bluetooth) {
      throw new Error('Web Bluetooth is not supported in this browser. Use Chrome or Edge.');
    }
    this.disconnect();
    this.mode = 'ble';
    this._emitStatus('connecting', 'Scanning…', 'ble');

    try {
      const device = await navigator.bluetooth.requestDevice({
        filters: [{ namePrefix: 'CardioPatch' }, { services: [BLE_UUIDS.service] }],
        optionalServices: [BLE_UUIDS.service]
      });
      this.bleDevice = device;
      device.addEventListener('gattserverdisconnected', () => {
        if (this.mode === 'ble') {
          this.mode = 'disconnected';
          this.bleCmdChar = null;
          this._pendingBurstWrites = 0;
          this.bleInjectChunkSize = 25;
          this._emitStatus('disconnected', 'Disconnected', 'ble');
        }
      });

      const server = await device.gatt.connect();
      const service = await server.getPrimaryService(BLE_UUIDS.service);

      const subscribe = async (uuid) => {
        const ch = await service.getCharacteristic(uuid);
        ch.addEventListener('characteristicvaluechanged', (e) => {
          const pkt = decodeBlePacket(e.target.value);
          if (pkt && this.onPacket) this.onPacket(pkt);
        });
        await ch.startNotifications();
        return ch;
      };

      await subscribe(BLE_UUIDS.charEcg);
      await subscribe(BLE_UUIDS.charTel);
      await subscribe(BLE_UUIDS.charDiag);
      this.bleCmdChar = await service.getCharacteristic(BLE_UUIDS.charCmd);
      this._bleWriteChain = Promise.resolve();
      this._pendingBurstWrites = 0;
      this.bleInjectChunkSize = 25;

      this._emitStatus('connected', 'BLE', 'ble');
    } catch (err) {
      this.mode = 'disconnected';
      this._emitStatus('disconnected', 'Disconnected', 'disconnected');
      throw err;
    }
  }

  _enqueueBleWrite(fn) {
    const next = this._bleWriteChain.then(fn, fn);
    this._bleWriteChain = next.catch(() => {});
    return next;
  }

  async _writeBleBytes(bytes) {
    if (this.mode !== 'ble' || !this.bleCmdChar) return;
    if (typeof this.bleCmdChar.writeValueWithoutResponse === 'function') {
      await this.bleCmdChar.writeValueWithoutResponse(bytes);
    } else {
      await this.bleCmdChar.writeValue(bytes);
    }
  }

  async sendCommand(bytes) {
    if (this.mode === 'demo' && this._demoState && bytes && bytes.length > 0) {
      const cmd = bytes[0];
      if (cmd === 0x01 && bytes.length >= 2) {
        this._demoState.powerMode = bytes[1] ? 1 : 0;
      } else if (cmd === 0x02 && bytes.length >= 3) {
        const v = bytes[1] | (bytes[2] << 8);
        this._demoState.theta = v / 10000.0;
      } else if (cmd === 0x04) {
        this._demoState.retainedCount = 0;
        this._demoState.deferredCount = 0;
      }
      return;
    }
    if ((this.mode === 'sim' || this.mode === 'wifi') && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(bytes);
    } else if (this.mode === 'ble' && this.bleCmdChar) {
      await this._enqueueBleWrite(() => this._writeBleBytes(bytes));
    }
  }

  sendEcgInjectBurst(adcSamples, leadOff = false) {
    if (!adcSamples || adcSamples.length === 0) return false;

    if (this.mode === 'wifi') {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN || this.ws.bufferedAmount > 4096) {
        return false;
      }
      const pkt = encodeEcgInjectBurst(adcSamples, leadOff);
      this.ws.send(pkt);
      return true;
    }

    if (this.mode !== 'ble' || !this.bleCmdChar) return false;
    if (this._pendingBurstWrites >= 3) return false;

    const samples = Array.from(adcSamples);
    this._pendingBurstWrites++;
    this._enqueueBleWrite(async () => {
      try {
        if (this.mode !== 'ble' || !this.bleCmdChar) return;
        let offset = 0;
        while (offset < samples.length) {
          const step = this.bleInjectChunkSize;
          const slice = samples.slice(offset, offset + step);
          const pkt = encodeEcgInjectBurst(slice, leadOff);
          try {
            await this._writeBleBytes(pkt);
            offset += slice.length;
          } catch (err) {
            if (this.bleInjectChunkSize > 8 && slice.length > 8) {
              this.bleInjectChunkSize = 8;
              // Retry current slice in 8-sample (19-byte) chunks
            } else {
              throw err;
            }
          }
        }
      } finally {
        this._pendingBurstWrites = Math.max(0, this._pendingBurstWrites - 1);
      }
    }).catch(() => {});
    return true;
  }

  disconnect() {
    clearTimeout(this.wsReconnectTimer);
    clearInterval(this._demoTimer);
    this._demoTimer = null;
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      this.mode = 'disconnected';
      try { old.close(); } catch {}
    }
    if (this.bleDevice && this.bleDevice.gatt.connected) {
      try { this.bleDevice.gatt.disconnect(); } catch {}
    }
    this.bleDevice = null;
    this.bleCmdChar = null;
    this._pendingBurstWrites = 0;
    this.bleInjectChunkSize = 25;
    this._bleWriteChain = Promise.resolve();
    this.mode = 'disconnected';
  }
}
