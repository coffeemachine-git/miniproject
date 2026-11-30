/**
 * Dual Hardware Transport Layer for CardioPatch-S3 Mobile Website
 *
 * Mode 1: 'sim' -> Connects to Hardware-Free Test Bench WebSocket (/ws/ble)
 * Mode 2: 'ble' -> Connects directly via Web Bluetooth (BLE 5.0) to a physical ESP32-S3 patch
 */

import { BLE_UUIDS, decodeBlePacket } from './protocol.js';

export class CardioTransport {
  constructor({ onPacket, onStatus }) {
    this.onPacket = onPacket;
    this.onStatus = onStatus;
    this.mode = 'disconnected';
    this.ws = null;
    this.wsReconnectTimer = null;
    this.bleDevice = null;
    this.bleCmdChar = null;
  }

  _emitStatus(state, label, mode = this.mode) {
    if (this.onStatus) this.onStatus({ state, label, mode });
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

      this._emitStatus('connected', 'BLE', 'ble');
    } catch (err) {
      this.mode = 'disconnected';
      this._emitStatus('disconnected', 'Disconnected', 'disconnected');
      throw err;
    }
  }

  async sendCommand(bytes) {
    if (this.mode === 'sim' && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(bytes);
    } else if (this.mode === 'ble' && this.bleCmdChar) {
      await this.bleCmdChar.writeValueWithoutResponse(bytes);
    }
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
    this.mode = 'disconnected';
  }
}
