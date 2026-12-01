/**
 * CardioPatch-S3 Hardware-Free Test Bench & Mobile Web Server
 * Zero external dependencies — pure Node.js HTTP + RFC 6455 WebSocket server.
 *
 * Endpoints:
 *   GET  /            -> Mobile Companion Website (PWA)
 *   GET  /workbench   -> Split-Screen Hardware-Free Test Bench + Mobile Preview
 *   GET  /api/status  -> JSON simulator & detector status
 *   WS   /ws/ble      -> Virtual BLE 5.0 GATT stream (exact ESP32-S3 binary packets)
 *   WS   /ws/bench    -> Test Bench control & ground-truth hardware profiler stream
 */

import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';

import { EcgSynthesizer, RHYTHM_PRESETS, SAMPLE_RATE } from './ecg_synthesizer.mjs';
import {
  Esp32DetectorEngine,
  SQA_STATUS,
  TRIAGE_STATE,
  RHYTHM_NAMES,
  RHYTHM_SHORT
} from './esp32_detector_sim.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const WEB_DIR = path.join(ROOT, 'web');
const PORT = Number(process.env.PORT || 8080);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.csv': 'text/csv; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.webmanifest': 'application/manifest+json; charset=utf-8'
};

// ============================================================================
// Lightweight RFC 6455 WebSocket Connection Wrapper
// ============================================================================
class WsClient {
  constructor(socket, channel) {
    this.socket = socket;
    this.channel = channel;
    this.alive = true;
    this._buf = Buffer.alloc(0);
    this.onMessage = null;
    this.onClose = null;

    socket.on('data', (chunk) => this._onData(chunk));
    socket.on('close', () => this._cleanup());
    socket.on('error', () => this._cleanup());
  }

  _cleanup() {
    if (!this.alive) return;
    this.alive = false;
    try { this.socket.destroy(); } catch {}
    if (this.onClose) this.onClose(this);
  }

  _onData(chunk) {
    this._buf = Buffer.concat([this._buf, chunk]);
    while (this._buf.length >= 2) {
      const b0 = this._buf[0];
      const b1 = this._buf[1];
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let payloadLen = b1 & 0x7f;
      let offset = 2;

      if (payloadLen === 126) {
        if (this._buf.length < 4) return;
        payloadLen = this._buf.readUInt16BE(2);
        offset = 4;
      } else if (payloadLen === 127) {
        if (this._buf.length < 10) return;
        payloadLen = Number(this._buf.readBigUInt64BE(2));
        offset = 10;
      }

      const maskBytes = masked ? 4 : 0;
      if (this._buf.length < offset + maskBytes + payloadLen) return;

      let maskKey = null;
      if (masked) {
        maskKey = this._buf.subarray(offset, offset + 4);
        offset += 4;
      }
      const payload = Buffer.from(this._buf.subarray(offset, offset + payloadLen));
      this._buf = this._buf.subarray(offset + payloadLen);

      if (masked && maskKey) {
        for (let i = 0; i < payload.length; i++) {
          payload[i] ^= maskKey[i & 3];
        }
      }

      if (opcode === 0x08) {
        this._cleanup();
        return;
      } else if (opcode === 0x09) {
        // Ping -> Pong
        this._sendFrame(0x0a, payload);
      } else if (opcode === 0x01 || opcode === 0x02) {
        if (this.onMessage) {
          this.onMessage(opcode === 0x01 ? payload.toString('utf-8') : payload, opcode === 0x02);
        }
      }
    }
  }

  _sendFrame(opcode, payloadBuf) {
    if (!this.alive || this.socket.destroyed) return;
    const len = payloadBuf.length;
    let header;
    if (len < 126) {
      header = Buffer.alloc(2);
      header[0] = 0x80 | opcode;
      header[1] = len;
    } else if (len < 65536) {
      header = Buffer.alloc(4);
      header[0] = 0x80 | opcode;
      header[1] = 126;
      header.writeUInt16BE(len, 2);
    } else {
      header = Buffer.alloc(10);
      header[0] = 0x80 | opcode;
      header[1] = 127;
      header.writeBigUInt64BE(BigInt(len), 2);
    }
    try {
      this.socket.write(Buffer.concat([header, payloadBuf]));
    } catch {
      this._cleanup();
    }
  }

  sendText(str) {
    this._sendFrame(0x01, Buffer.from(str, 'utf-8'));
  }

  sendBinary(buf) {
    this._sendFrame(0x02, buf);
  }
}

// ============================================================================
// Virtual ESP32-S3 Hardware & ECG Signal Generator Instance
// ============================================================================
const synth = new EcgSynthesizer(2026);
const detector = new Esp32DetectorEngine();

const bleClients = new Set();
const benchClients = new Set();

let paused = false;
let demoScenarioActive = false;
let demoStepIdx = 0;
let demoNextSwitchMs = 0;
let blePacketsThisSec = 0;
let blePacketsPerSec = 0;
let lastPktRateReset = Date.now();
let lastBeatEvent = null;

// Demo Timeline (Cycles automatically through clinical scenarios for live demonstrations)
const DEMO_SCRIPT = [
  { label: 'Normal Sinus', durationMs: 11000, action: () => { synth.leadOff = false; synth.setRhythm('NSR', true); synth.emgNoise = 0.03; synth.powerline50Hz = 0.02; } },
  { label: 'Motion Artifact', durationMs: 7000, action: () => { synth.setRhythm('NSR', true); synth.triggerMotionBurst(3.5); } },
  { label: 'Bigeminy', durationMs: 12000, action: () => { synth.setRhythm('BIGEMINY', true); } },
  { label: 'Atrial Fibrillation', durationMs: 12000, action: () => { synth.setRhythm('AFIB', true); } },
  { label: 'Ventricular Tachycardia', durationMs: 10000, action: () => { synth.setRhythm('VTACH', true); } },
  { label: 'Recovery', durationMs: 10000, action: () => { synth.setRhythm('NSR', true); } }
];

function broadcastBleBinary(buf) {
  blePacketsThisSec++;
  for (const c of bleClients) c.sendBinary(buf);
}

function broadcastBenchJson(obj) {
  const txt = JSON.stringify(obj);
  for (const c of benchClients) c.sendText(txt);
}

function encodeEcgBurstPacket(startSampleIdx, samplesUv) {
  const count = samplesUv.length;
  const buf = Buffer.alloc(6 + count * 2);
  buf.writeUInt8(0x01, 0);
  buf.writeUInt8(count, 1);
  buf.writeUInt32LE(startSampleIdx >>> 0, 2);
  for (let i = 0; i < count; i++) {
    buf.writeInt16LE(samplesUv[i], 6 + i * 2);
  }
  return buf;
}

function getBenchStateSnapshot() {
  const isLive = detector.powerMode === 1;
  // Realistic ESP32-S3 + AD8232 + BLE 5.0 current draw estimates (mA)
  const estCurrentMa = isLive ? 22.4 : 13.8; // 500 mAh / 13.8 mA ~= 36.2 hours (>30h spec!)
  const estHoursLeft = ((detector.batteryPct / 100) * 500) / estCurrentMa;

  return {
    type: 'state',
    paused,
    demoScenarioActive,
    demoLabel: demoScenarioActive ? DEMO_SCRIPT[demoStepIdx % DEMO_SCRIPT.length].label : null,
    presets: RHYTHM_PRESETS,
    synth: {
      rhythm: synth.rhythm,
      targetHr: synth.targetHr,
      baselineWander: synth.baselineWander,
      emgNoise: synth.emgNoise,
      powerline50Hz: synth.powerline50Hz,
      leadOff: synth.leadOff,
      motionBurstActive: synth.motionBurstSamplesLeft > 0
    },
    mcu: {
      chip: 'ESP32-S3 (Xtensa LX7 Dual-Core @ 240 MHz)',
      core0LoadPct: isLive ? 18.4 : 11.2,
      core1LoadPct: Number((detector.lastInferLatencyUs / 1000 / (60000 / Math.max(40, detector.currentHrBpm)) * 100).toFixed(1)),
      flashModelKb: Number((detector.model.int8Bytes / 1024).toFixed(1)),
      sramUsedKb: 218,
      sramTotalKb: 512,
      inferLatencyMs: Number((detector.lastInferLatencyUs / 1000).toFixed(2)),
      blePacketsPerSec,
      powerMode: detector.powerMode,
      batteryPct: Number(detector.batteryPct.toFixed(1)),
      estCurrentMa,
      estHoursLeft: Number(estHoursLeft.toFixed(1)),
      bleClients: bleClients.size
    },
    detector: {
      hrBpm: Number(detector.currentHrBpm.toFixed(1)),
      lastRrMs: detector.lastRrMs,
      hrvRmssdMs: detector.hrvRmssdMs,
      sqaStatus: detector.sqaStatus,
      sqaScore: detector.sqaScore,
      mae: Number(detector.lastMae.toFixed(4)),
      theta: Number(Math.max(detector.getActiveTheta(), 0.048).toFixed(4)),
      triageState: detector.triageState,
      rhythmClass: detector.rhythmClass,
      rhythmName: RHYTHM_NAMES[detector.rhythmClass],
      rhythmShort: RHYTHM_SHORT[detector.rhythmClass],
      retainedCount: detector.retainedCount,
      deferredCount: detector.deferredCount,
      suppressedCount: detector.suppressedCount,
      totalBeats: detector.totalBeats
    }
  };
}

function handleBleCommand(buf) {
  if (!buf || buf.length === 0) return;
  const cmd = buf[0];
  if (cmd === 0x01 && buf.length >= 2) {
    detector.powerMode = buf[1] === 0 ? 0 : 1;
    broadcastBenchJson(getBenchStateSnapshot());
  } else if (cmd === 0x02 && buf.length >= 3) {
    const thetaX10000 = buf.readUInt16LE(1);
    detector.setThreshold(thetaX10000 / 10000);
    broadcastBenchJson(getBenchStateSnapshot());
  } else if (cmd === 0x04) {
    detector.resetCounters();
    broadcastBenchJson(getBenchStateSnapshot());
  }
}

function handleBenchCommand(msgStr) {
  let msg;
  try { msg = JSON.parse(msgStr); } catch { return; }

  switch (msg.cmd) {
    case 'setRhythm':
      demoScenarioActive = false;
      synth.setRhythm(msg.rhythm, msg.applyDefaults !== false);
      break;
    case 'setParams':
      if (typeof msg.targetHr === 'number') synth.targetHr = Math.max(35, Math.min(210, msg.targetHr));
      if (typeof msg.baselineWander === 'number') synth.baselineWander = Math.max(0, Math.min(1, msg.baselineWander));
      if (typeof msg.emgNoise === 'number') synth.emgNoise = Math.max(0, Math.min(1, msg.emgNoise));
      if (typeof msg.powerline50Hz === 'number') synth.powerline50Hz = Math.max(0, Math.min(1, msg.powerline50Hz));
      if (typeof msg.leadOff === 'boolean') synth.leadOff = msg.leadOff;
      if (typeof msg.batteryPct === 'number') detector.batteryPct = Math.max(1, Math.min(100, msg.batteryPct));
      if (typeof msg.powerMode === 'number') detector.powerMode = msg.powerMode ? 1 : 0;
      if (typeof msg.theta === 'number') detector.setThreshold(msg.theta);
      break;
    case 'motionBurst':
      synth.triggerMotionBurst(msg.durationSec || 3.5);
      break;
    case 'togglePause':
      paused = !paused;
      break;
    case 'toggleDemo':
      demoScenarioActive = !demoScenarioActive;
      if (demoScenarioActive) {
        demoStepIdx = 0;
        DEMO_SCRIPT[0].action();
        demoNextSwitchMs = Date.now() + DEMO_SCRIPT[0].durationMs;
      }
      break;
    case 'resetCounters':
      detector.resetCounters();
      break;
    default:
      break;
  }
  broadcastBenchJson(getBenchStateSnapshot());
}

// ============================================================================
// Real-Time 250 Hz Hardware Simulation Tick (10 samples every 40 ms)
// ============================================================================
const BURST_SIZE = 25; // 100 ms BLE burst @ 250 Hz
let burstSamplesUv = [];
let burstStartIdx = 0;
let telemetryTick = 0;
let benchTick = 0;

setInterval(() => {
  const now = Date.now();
  if (now - lastPktRateReset >= 1000) {
    blePacketsPerSec = blePacketsThisSec;
    blePacketsThisSec = 0;
    lastPktRateReset = now;
  }

  if (paused) return;

  if (demoScenarioActive && now >= demoNextSwitchMs) {
    demoStepIdx = (demoStepIdx + 1) % DEMO_SCRIPT.length;
    DEMO_SCRIPT[demoStepIdx].action();
    demoNextSwitchMs = now + DEMO_SCRIPT[demoStepIdx].durationMs;
    broadcastBenchJson(getBenchStateSnapshot());
  }

  // Generate 10 samples (40 ms @ 250 Hz)
  for (let k = 0; k < 10; k++) {
    const s = synth.nextSample();
    const res = detector.processSample(s.rawMv, s.adc12bit, s.leadOff);

    if (burstSamplesUv.length === 0) burstStartIdx = detector.sampleIdx;
    const uv = Math.max(-32767, Math.min(32767, Math.round(res.filtMv * 1000)));
    burstSamplesUv.push(uv);

    if (burstSamplesUv.length >= BURST_SIZE) {
      if (detector.powerMode === 1 || detector.triageState === TRIAGE_STATE.RETAIN) {
        broadcastBleBinary(encodeEcgBurstPacket(burstStartIdx, burstSamplesUv));
      }
      burstSamplesUv = [];
    }

    if (res.beatEvent) {
      lastBeatEvent = res.beatEvent;
      if (
        detector.powerMode === 1 ||
        res.beatEvent.triageState === TRIAGE_STATE.RETAIN ||
        res.beatEvent.triageState === TRIAGE_STATE.DEFER ||
        res.beatEvent.beatId % 5 === 0
      ) {
        broadcastBleBinary(detector.encodeBeatDiagPacket(res.beatEvent));
      }
      broadcastBenchJson({
        type: 'beat',
        beat: {
          beatId: res.beatEvent.beatId,
          rrMs: res.beatEvent.rrMs,
          hrBpm: Number(res.beatEvent.hrBpm.toFixed(1)),
          mae: Number(res.beatEvent.mae.toFixed(4)),
          theta: Number(res.beatEvent.theta.toFixed(4)),
          triageState: res.beatEvent.triageState,
          rhythmClass: res.beatEvent.rhythmClass,
          rhythmName: res.beatEvent.rhythmName,
          rhythmShort: res.beatEvent.rhythmShort,
          sqaScore: res.beatEvent.sqaScore,
          inferLatencyUs: res.beatEvent.inferLatencyUs,
          reason: res.beatEvent.reason
        }
      });
    }
  }

  // Slow realistic battery drain
  detector.batteryPct = Math.max(5, detector.batteryPct - (detector.powerMode === 1 ? 0.00018 : 0.00010));

  // Send 2 Hz BLE Telemetry packet (every 500 ms -> ~12 ticks of 40 ms)
  if (++telemetryTick >= 12) {
    telemetryTick = 0;
    broadcastBleBinary(detector.encodeTelemetryPacket());
  }

  // Send 4 Hz Test Bench live profiler snapshot (every 240 ms)
  if (++benchTick >= 6) {
    benchTick = 0;
    broadcastBenchJson(getBenchStateSnapshot());
  }
}, 40);

// ============================================================================
// HTTP + WebSocket Upgrade Server
// ============================================================================
const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  let pathname = urlObj.pathname;

  if (pathname === '/api/status') {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    res.end(JSON.stringify(getBenchStateSnapshot()));
    return;
  }

  if (pathname === '/') pathname = '/index.html';
  else if (pathname === '/workbench' || pathname === '/testbench') pathname = '/workbench.html';

  const safePath = path.normalize(pathname).replace(/^(\.\.[/\\])+/, '');
  const filePath = path.join(WEB_DIR, safePath);

  if (!filePath.startsWith(WEB_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('404 Not Found');
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, {
    'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
    'Cache-Control': 'no-cache'
  });
  fs.createReadStream(filePath).pipe(res);
});

server.on('upgrade', (req, socket) => {
  const key = req.headers['sec-websocket-key'];
  if (!key) {
    socket.destroy();
    return;
  }
  const accept = crypto
    .createHash('sha1')
    .update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11')
    .digest('base64');

  const urlObj = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const channel = urlObj.pathname === '/ws/bench' ? 'bench' : 'ble';

  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n' +
    'Upgrade: websocket\r\n' +
    'Connection: Upgrade\r\n' +
    `Sec-WebSocket-Accept: ${accept}\r\n\r\n`
  );

  const client = new WsClient(socket, channel);
  if (channel === 'bench') {
    benchClients.add(client);
    client.onMessage = (data) => handleBenchCommand(typeof data === 'string' ? data : data.toString('utf-8'));
    client.onClose = () => benchClients.delete(client);
    client.sendText(JSON.stringify(getBenchStateSnapshot()));
  } else {
    bleClients.add(client);
    client.onMessage = (data, isBin) => {
      if (isBin) handleBleCommand(data);
      else handleBleCommand(Buffer.from(data, 'base64'));
    };
    client.onClose = () => bleClients.delete(client);
    client.sendBinary(detector.encodeTelemetryPacket());
    if (lastBeatEvent) client.sendBinary(detector.encodeBeatDiagPacket(lastBeatEvent));
  }
});

function getLocalLanIp() {
  const nets = os.networkInterfaces();
  for (const list of Object.values(nets)) {
    for (const net of list || []) {
      if (net.family === 'IPv4' && !net.internal) return net.address;
    }
  }
  return '127.0.0.1';
}

server.listen(PORT, '0.0.0.0', () => {
  const lanIp = getLocalLanIp();
  console.log('====================================================================');
  console.log('  CardioPatch-S3 — Hardware-Free Test Bench & Mobile Web Server');
  console.log('====================================================================');
  console.log(`  Test Bench (Workbench):  http://localhost:${PORT}/workbench`);
  console.log(`  Mobile Website (Local):  http://localhost:${PORT}/`);
  console.log(`  Mobile Website (Phone):  http://${lanIp}:${PORT}/`);
  console.log('====================================================================');
});
