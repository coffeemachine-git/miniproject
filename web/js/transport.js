/**
 * Dual Hardware Transport Layer for CardioPatch-S3 Mobile Website
 *
 * Mode 1: 'sim'  -> Connects to Hardware-Free Test Bench WebSocket (/ws/ble)
 * Mode 2: 'ble'  -> Connects directly via Web Bluetooth (BLE 5.0) to a physical ESP32-S3 patch
 * Mode 3: 'wifi' -> Connects directly over Wi-Fi WebSocket (ws://<ip>/ws/ble) to ESP32-S3
 */

import { BLE_UUIDS, decodeBlePacket, encodeEcgInjectBurst } from './protocol.js?v=3';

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

  connectSimulator() {
    this.disconnect();
    this.mode = 'sim';
    this._emitStatus('connecting', 'Connecting…', 'sim');

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${location.host}/ws/ble`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    ws.onopen = () => {
      this._emitStatus('connected', 'Simulator', 'sim');
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const pkt = decodeBlePacket(new DataView(ev.data));
        if (pkt && this.onPacket) this.onPacket(pkt);
      }
    };

    ws.onclose = () => {
      if (this.mode === 'sim') {
        this._emitStatus('disconnected', 'Offline', 'sim');
        clearTimeout(this.wsReconnectTimer);
        this.wsReconnectTimer = setTimeout(() => {
          if (this.mode === 'sim') this.connectSimulator();
        }, 2000);
      }
    };

    ws.onerror = () => {
      try { ws.close(); } catch {}
    };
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
