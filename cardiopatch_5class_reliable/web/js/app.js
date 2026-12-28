/**
 * CardioPatch Mobile Companion Controller
 */

import { CardioTransport } from './transport.js?v=7';
import { EcgScopeChart, AutoencoderChart } from './charts.js?v=7';
import {
  encodePowerModeCmd,
  encodeThetaCmd,
  encodeResetCountersCmd,
  encodeInputSourceCmd
} from './protocol.js?v=7';
import { EcgSynthesizer, RHYTHM_PRESETS } from './ecg_synthesizer.js?v=7';
import { exportClinicalPdfReport } from './pdf_report.js?v=7';

const $ = (id) => document.getElementById(id);

// Tactile button press feedback (works reliably on both touch and mouse)
document.addEventListener('pointerdown', (e) => {
  const btn = e.target && e.target.closest ? e.target.closest('button') : null;
  if (!btn || btn.disabled) return;
  btn.classList.add('is-pressed');
  btn.dataset.pressAt = String(Date.now());
  if (navigator.vibrate) {
    try { navigator.vibrate(10); } catch {}
  }
});

function releasePressedButtons() {
  const now = Date.now();
  document.querySelectorAll('button.is-pressed').forEach((btn) => {
    const elapsed = now - Number(btn.dataset.pressAt || 0);
    const delay = Math.max(0, 130 - elapsed);
    setTimeout(() => btn.classList.remove('is-pressed'), delay);
  });
}
document.addEventListener('pointerup', releasePressedButtons);
document.addEventListener('pointercancel', releasePressedButtons);

function flashButtonLabel(btn, tempText, ms = 1000) {
  if (!btn) return;
  if (!btn.dataset.origText) btn.dataset.origText = btn.textContent;
  btn.textContent = tempText;
  clearTimeout(btn._flashTimer);
  btn._flashTimer = setTimeout(() => {
    btn.textContent = btn.dataset.origText;
  }, ms);
}

const ecgChart = new EcgScopeChart($('ecgCanvas'), 1000);
const aeChart = new AutoencoderChart($('aeCanvas'));

const session = {
  patientId: 'PATCH-01',
  startedAt: Date.now(),
  hrSamples: [],
  sqaCleanTicks: 0,
  sqaTotalTicks: 0,
  events: [],
  unseenAlerts: 0,
  lastTelemetry: {
    sqaStatus: 0,
    sqaScore: 98,
    batteryPct: 94,
    hrBpm: 72,
    lastRrMs: 833,
    hrvRmssdMs: 32,
    powerMode: 1,
    inferLatencyMs: 9.0,
    mae: 0.018,
    theta: 0.0517,
    triageState: 0,
    rhythmClass: 0,
    rhythmName: 'Normal Sinus',
    rhythmShort: 'NSR',
    rPeakAmpMv: 1.15,
    retainedCount: 0,
    deferredCount: 0
  }
};

// Tab Navigation
const navItems = document.querySelectorAll('.nav-item');
const tabPanels = document.querySelectorAll('.tab-panel');
let activeTab = 'monitor';

navItems.forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    activeTab = target;
    navItems.forEach((b) => b.classList.toggle('active', b.dataset.tab === target));
    tabPanels.forEach((p) => p.classList.toggle('active', p.id === `tab-${target}`));
    if (target === 'triage') {
      session.unseenAlerts = 0;
      updateTriageBadge();
    }
    if (target === 'monitor') aeChart.render();
  });
});

function updateTriageBadge() {
  const badge = $('triageBadge');
  if (session.unseenAlerts > 0 && activeTab !== 'triage') {
    badge.textContent = session.unseenAlerts > 99 ? '99+' : String(session.unseenAlerts);
    badge.classList.add('show');
  } else {
    badge.classList.remove('show');
  }
}

function statsOf(arr, fallback) {
  if (!arr.length) return { min: fallback, max: fallback, avg: fallback };
  let min = Infinity, max = -Infinity, sum = 0;
  for (const v of arr) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, max, avg: sum / arr.length };
}

function handleTelemetry(tel) {
  session.lastTelemetry = tel;

  session.sqaTotalTicks++;
  if (tel.sqaStatus === 0) session.sqaCleanTicks++;
  if (tel.sqaStatus === 0 && tel.hrBpm > 25 && tel.hrBpm < 240) {
    session.hrSamples.push(tel.hrBpm);
    if (session.hrSamples.length > 600) session.hrSamples.shift();
  }

  ecgChart.sqaStatus = tel.sqaStatus;
  ecgChart.alertLevel = tel.triageState;

  const sqaPill = $('sqaPill');
  sqaPill.textContent = tel.sqaStatus === 2 ? 'No Contact' : `${tel.sqaScore}%`;
  sqaPill.className = 'pill ' + (tel.sqaStatus === 0 ? 'green' : (tel.sqaStatus === 1 ? 'amber' : 'red'));
  $('batVal').textContent = `${tel.batteryPct}%`;

  const adhesion = $('adhesionBanner');
  if (tel.sqaStatus !== 0) {
    adhesion.classList.add('visible');
    $('adhesionSub').textContent = tel.sqaStatus === 2
      ? 'Sensor loose'
      : 'Too much movement';
  } else {
    adhesion.classList.remove('visible');
  }

  const rPill = $('rhythmPill');
  rPill.textContent = tel.rhythmShort;
  rPill.className = 'pill ' + (
    tel.triageState === 3 ? 'red' :
    tel.triageState === 2 ? 'amber' :
    tel.sqaStatus !== 0 ? 'amber' : 'green'
  );

  // Vitals
  $('hrVal').textContent = tel.sqaStatus === 2 ? '--' : Math.round(tel.hrBpm);
  $('hrVal').style.color = tel.triageState === 3 ? 'var(--red)' : (tel.triageState === 2 ? 'var(--orange)' : 'var(--text)');
  const hrSt = statsOf(session.hrSamples, tel.hrBpm);
  $('hrRangeSub').textContent = `${Math.round(hrSt.min)}–${Math.round(hrSt.max)}`;

  $('hrvVal').textContent = tel.hrvRmssdMs;
  $('rrMsVal').textContent = tel.lastRrMs;
  $('sqaVal').textContent = tel.sqaScore;
  $('sqaVal').style.color = tel.sqaStatus === 0 ? 'var(--text)' : (tel.sqaStatus === 1 ? 'var(--orange-text)' : 'var(--red)');
  $('sqaSub').textContent = tel.sqaStatus === 0 ? 'Good' : (tel.sqaStatus === 2 ? 'No Contact' : 'Noisy');

  // Stream mode sync
  $('modeLiveBtn').classList.toggle('active', tel.powerMode === 1);
  $('modeEventBtn').classList.toggle('active', tel.powerMode === 0);
  $('modeHint').textContent = tel.powerMode === 1 ? 'Live' : 'Save Power';

  // Autoencoder MAE gauge
  $('maeVal').textContent = tel.mae.toFixed(4);
  $('thetaVal').textContent = tel.theta.toFixed(4);
  if (document.activeElement !== $('thetaSlider')) {
    $('thetaSlider').value = tel.theta.toFixed(4);
    $('thetaSliderVal').textContent = tel.theta.toFixed(4);
  }
  const maxBar = Math.max(tel.theta * 2.8, 0.035);
  const fillPct = Math.min(100, (tel.mae / maxBar) * 100);
  const threshPct = Math.min(96, (tel.theta / maxBar) * 100);
  const bar = $('maeBarFill');
  bar.style.width = `${fillPct}%`;
  bar.style.background = tel.mae > tel.theta ? 'var(--red)' : (tel.mae > tel.theta * 0.78 ? 'var(--orange)' : 'var(--green)');
  $('maeThreshMark').style.left = `${threshPct}%`;

  const aePill = $('aeStatePill');
  aePill.textContent = tel.triageLabel;
  aePill.className = 'pill ' + (
    tel.triageState === 3 ? 'red' :
    tel.triageState === 2 ? 'amber' : 'green'
  );

  // Detection counts
  $('cntRetain').textContent = tel.retainedCount;
  $('cntDefer').textContent = tel.deferredCount;
}

function handleBeatDiag(diag) {
  const hIcon = $('heartIcon');
  hIcon.classList.add('beat');
  setTimeout(() => hIcon.classList.remove('beat'), 140);

  const isAnom = diag.triageState === 3 || diag.triageState === 2 || diag.mae > diag.theta;
  aeChart.update(diag.input150, diag.recon150, diag.mae, diag.theta, isAnom);

  if (diag.triageState === 2 || diag.triageState === 3) {
    const entry = {
      ...diag,
      id: `${diag.beatId}-${diag.timestamp}`
    };
    session.events.unshift(entry);
    if (session.events.length > 60) session.events.pop();

    if (diag.triageState === 3) {
      const banner = $('criticalBanner');
      $('criticalTitle').textContent = diag.rhythmName;
      $('criticalSub').textContent = `${Math.round(diag.hrBpm)} BPM · MAE ${diag.mae.toFixed(3)}`;
      banner.classList.add('visible');
      session.unseenAlerts++;
      updateTriageBadge();
    } else if (diag.triageState === 2) {
      session.unseenAlerts++;
      updateTriageBadge();
    }
    renderEventFeed();
  }
}

function renderEventFeed() {
  const list = $('eventList');
  if (!session.events.length) {
    list.innerHTML = `<div class="empty-state">No alerts</div>`;
    return;
  }

  list.innerHTML = session.events.slice(0, 30).map((ev) => {
    const cls = ev.triageLabel.toLowerCase();
    const pillCls = ev.triageState === 3 ? 'red' : (ev.triageState === 2 ? 'amber' : 'green');
    const timeStr = new Date(ev.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

    return `
      <div class="event-item ${cls}">
        <div class="event-top">
          <span class="event-name">${ev.rhythmName}</span>
          <span class="pill ${pillCls}">${ev.triageLabel}</span>
        </div>
        <div class="event-meta">
          ${timeStr} · ${Math.round(ev.hrBpm)} BPM · MAE ${ev.mae.toFixed(3)}
        </div>
      </div>`;
  }).join('');
}

// Phone -> ESP32 BLE Test Data Injector
const phoneSynth = new EcgSynthesizer(2026);
const injState = {
  active: false,
  sourceMode: 'synth', // 'synth' | 'csv'
  humOn: false,
  leadOffOn: false,
  csvSamples: null,
  csvIdx: 0,
  timerId: null,
  lastTickMs: 0,
  sampleAcc: 0,
  packetsSent: 0
};

function initInjectorPresets() {
  const sel = $('injRhythmSelect');
  sel.innerHTML = Object.values(RHYTHM_PRESETS)
    .map((p) => `<option value="${p.id}">${p.name}</option>`)
    .join('');
  sel.value = 'NSR';
}
initInjectorPresets();

function parseEcgCsv(text) {
  const lines = text.split(/\r?\n/);
  const rows = [];
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/[,;\t\s]+/).filter(Boolean);
    const nums = parts.map((p) => Number(p)).filter((n) => Number.isFinite(n));
    if (nums.length > 0 && nums.length === parts.length) {
      rows.push(nums);
    }
  }
  if (rows.length === 0) {
    throw new Error('No numeric ECG samples found in CSV.');
  }
  const useSecondCol = rows.every((r) => r.length >= 2);
  const rawVals = rows.map((r) => (useSecondCol ? r[1] : r[0]));

  let minV = Infinity;
  let maxV = -Infinity;
  for (const v of rawVals) {
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }

  const isAdc = minV >= 0 && maxV <= 4095 && maxV > 20;
  const samples = new Uint16Array(rawVals.length);
  for (let i = 0; i < rawVals.length; i++) {
    const adc = isAdc ? rawVals[i] : 2048 + rawVals[i] * 600;
    samples[i] = Math.max(0, Math.min(4095, Math.round(adc)));
  }

  return {
    samples,
    unitLabel: isAdc ? '12-bit ADC' : 'mV',
    durationSec: (samples.length / 250).toFixed(1)
  };
}

function isHardwareTransport() {
  return transport.mode === 'ble' || transport.mode === 'wifi';
}

function updateInjectorUi() {
  const isHw = isHardwareTransport();
  const pill = $('injStatePill');
  const toggleBtn = $('injToggleBtn');

  $('injModeSynthBtn').classList.toggle('active', injState.sourceMode === 'synth');
  $('injModeCsvBtn').classList.toggle('active', injState.sourceMode === 'csv');
  $('injSynthControls').hidden = injState.sourceMode !== 'synth';
  $('injCsvControls').hidden = injState.sourceMode !== 'csv';

  $('injHumToggle').classList.toggle('active-toggle', injState.humOn);
  $('injLeadOffToggle').classList.toggle('active-toggle', injState.leadOffOn);

  toggleBtn.disabled = !isHw;
  if (transport.mode === 'demo') {
    pill.textContent = 'Demo';
    pill.className = 'pill green';
    toggleBtn.textContent = 'Running in Demo';
    toggleBtn.className = 'btn subtle full';
    $('injStatusNote').textContent = 'Demo active. Pick any rhythm or fault above.';
  } else if (!isHw) {
    pill.textContent = 'Offline';
    pill.className = 'pill neutral';
    toggleBtn.textContent = 'Start';
    toggleBtn.className = 'btn primary full';
  } else if (injState.active) {
    pill.textContent = 'Testing';
    pill.className = 'pill green';
    toggleBtn.textContent = 'Stop';
    toggleBtn.className = 'btn danger full';
  } else {
    pill.textContent = 'Sensor';
    pill.className = 'pill amber';
    toggleBtn.textContent = 'Start';
    toggleBtn.className = 'btn primary full';
  }
}

function nextInjectBatch(count) {
  const batch = new Uint16Array(count);
  let leadOff = false;
  if (injState.sourceMode === 'csv' && injState.csvSamples && injState.csvSamples.length > 0) {
    const arr = injState.csvSamples;
    for (let i = 0; i < count; i++) {
      batch[i] = arr[injState.csvIdx];
      injState.csvIdx = (injState.csvIdx + 1) % arr.length;
    }
  } else {
    for (let i = 0; i < count; i++) {
      const s = phoneSynth.nextSample();
      batch[i] = s.adc12bit;
      if (s.leadOff) leadOff = true;
    }
  }
  return { batch, leadOff };
}

function pushInjectSamples(count) {
  const { batch, leadOff } = nextInjectBatch(count);
  if (transport.sendEcgInjectBurst(batch, leadOff)) {
    injState.packetsSent++;
  }
}

async function loadSelectedBuiltInSample() {
  const fileName = $('injSampleSelect').value;
  const res = await fetch(`./samples/${fileName}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const text = await res.text();
  const parsed = parseEcgCsv(text);
  injState.csvSamples = parsed.samples;
  injState.csvIdx = 0;
  $('injCsvMeta').textContent = `Loaded (${parsed.durationSec}s recording, loops).`;
}

function injTick() {
  if (!injState.active || !isHardwareTransport()) return;
  const now = performance.now();
  const elapsedMs = Math.min(200, Math.max(0, now - injState.lastTickMs));
  injState.lastTickMs = now;
  injState.sampleAcc += (elapsedMs * 250) / 1000;

  const step = transport.mode === 'wifi' ? 10 : 25;
  while (injState.sampleAcc >= step) {
    injState.sampleAcc -= step;
    pushInjectSamples(step);
  }
  $('injStatusNote').textContent = `Sending test heartbeat (${injState.packetsSent} packets).`;
}

async function startInjection() {
  if (!isHardwareTransport()) return;
  if (injState.sourceMode === 'csv' && (!injState.csvSamples || injState.csvSamples.length === 0)) {
    await loadSelectedBuiltInSample();
  }

  phoneSynth.setRhythm($('injRhythmSelect').value, true);
  phoneSynth.powerline50Hz = injState.humOn ? 0.85 : 0.02;
  phoneSynth.leadOff = injState.leadOffOn;
  injState.csvIdx = 0;
  injState.sampleAcc = 0;
  injState.packetsSent = 0;
  injState.lastTickMs = performance.now();
  injState.active = true;

  await transport.sendCommand(encodeInputSourceCmd(true));
  // 300 ms pre-fill cushion (3 x 25 samples) so board ring buffer never underruns
  pushInjectSamples(25);
  pushInjectSamples(25);
  pushInjectSamples(25);

  clearInterval(injState.timerId);
  injState.timerId = setInterval(injTick, 40);
  updateInjectorUi();
}

function stopInjection(sendRevertCmd = true) {
  clearInterval(injState.timerId);
  injState.timerId = null;
  injState.active = false;
  if (sendRevertCmd && isHardwareTransport()) {
    transport.sendCommand(encodeInputSourceCmd(false)).catch(() => {});
  }
  $('injStatusNote').textContent = 'Sends a test heartbeat to the board to verify detection.';
  updateInjectorUi();
}

// Transport
const transport = new CardioTransport({
  onPacket(pkt) {
    if (pkt.type === 'ecg') ecgChart.pushSamples(pkt.samplesMv);
    else if (pkt.type === 'telemetry') handleTelemetry(pkt);
    else if (pkt.type === 'diag') handleBeatDiag(pkt);
  },
  onStatus({ state, label, mode }) {
    $('connLabel').textContent = label;
    const dot = $('connDot');
    dot.className = 'brand-dot ' + (state === 'connected' ? 'connected' : (state === 'connecting' ? 'connecting' : ''));
    if ((state !== 'connected' || (mode !== 'ble' && mode !== 'wifi')) && injState.active) {
      stopInjection(false);
    } else {
      updateInjectorUi();
    }
  }
});

// Controls
$('ackCriticalBtn').addEventListener('click', () => {
  $('criticalBanner').classList.remove('visible');
});

$('clearEventsBtn').addEventListener('click', () => {
  session.events = [];
  renderEventFeed();
  flashButtonLabel($('clearEventsBtn'), 'Cleared', 900);
});

$('btnConnectWifi').addEventListener('click', () => {
  if (injState.active) stopInjection(false);
  const host = $('wifiHostInput').value.trim() || '192.168.4.1';
  transport.connectWifi(host);
});

$('btnConnectSim').addEventListener('click', () => {
  if (injState.active) stopInjection(false);
  phoneSynth.setRhythm($('injRhythmSelect').value || 'NSR', true);
  phoneSynth.powerline50Hz = injState.humOn ? 0.85 : 0.02;
  phoneSynth.leadOff = injState.leadOffOn;
  transport.connectDemo(phoneSynth);
  flashButtonLabel($('btnConnectSim'), 'Demo On', 900);
});

$('btnConnectBle').addEventListener('click', async () => {
  try {
    if (injState.active) stopInjection(false);
    await transport.connectWebBluetooth();
  } catch (err) {
    alert(err.message || 'Bluetooth connection failed.');
  }
});

$('injModeSynthBtn').addEventListener('click', () => {
  injState.sourceMode = 'synth';
  updateInjectorUi();
});

$('injModeCsvBtn').addEventListener('click', () => {
  injState.sourceMode = 'csv';
  updateInjectorUi();
});

$('injRhythmSelect').addEventListener('change', async (e) => {
  phoneSynth.setRhythm(e.target.value, true);
  if (injState.active && isHardwareTransport() && injState.sourceMode === 'synth') {
    await transport.sendCommand(encodeInputSourceCmd(true));
    pushInjectSamples(25);
    pushInjectSamples(25);
    pushInjectSamples(25);
  }
});

let motionHighlightTimer = null;
$('injMotionBtn').addEventListener('click', () => {
  phoneSynth.triggerMotionBurst(3.5);
  const btn = $('injMotionBtn');
  btn.classList.add('active-toggle');
  clearTimeout(motionHighlightTimer);
  motionHighlightTimer = setTimeout(() => btn.classList.remove('active-toggle'), 3500);
});

$('injHumToggle').addEventListener('click', () => {
  injState.humOn = !injState.humOn;
  phoneSynth.powerline50Hz = injState.humOn ? 0.85 : 0.02;
  updateInjectorUi();
});

$('injLeadOffToggle').addEventListener('click', () => {
  injState.leadOffOn = !injState.leadOffOn;
  phoneSynth.leadOff = injState.leadOffOn;
  updateInjectorUi();
});

$('injSampleSelect').addEventListener('change', async () => {
  injState.csvSamples = null;
  if (injState.active && injState.sourceMode === 'csv') {
    try {
      await loadSelectedBuiltInSample();
      if (isHardwareTransport()) {
        await transport.sendCommand(encodeInputSourceCmd(true));
        pushInjectSamples(25);
        pushInjectSamples(25);
        pushInjectSamples(25);
      }
    } catch {}
  }
});

$('injLoadSampleBtn').addEventListener('click', async () => {
  try {
    await loadSelectedBuiltInSample();
    if (injState.active && isHardwareTransport() && injState.sourceMode === 'csv') {
      await transport.sendCommand(encodeInputSourceCmd(true));
      pushInjectSamples(25);
      pushInjectSamples(25);
      pushInjectSamples(25);
    }
    flashButtonLabel($('injLoadSampleBtn'), 'Loaded', 1200);
  } catch (err) {
    injState.csvSamples = null;
    $('injCsvMeta').textContent = `Could not load: ${err.message || err}`;
  }
});

$('injCsvFile').addEventListener('change', async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = parseEcgCsv(text);
    injState.csvSamples = parsed.samples;
    injState.csvIdx = 0;
    $('injCsvMeta').textContent =
      `Loaded ${file.name} (${parsed.durationSec}s @ 250 Hz, ${parsed.unitLabel}).`;
    if (injState.active && isHardwareTransport() && injState.sourceMode === 'csv') {
      await transport.sendCommand(encodeInputSourceCmd(true));
      pushInjectSamples(25);
      pushInjectSamples(25);
      pushInjectSamples(25);
    }
  } catch (err) {
    injState.csvSamples = null;
    $('injCsvMeta').textContent = err.message || 'Failed to parse CSV.';
  }
});

$('injToggleBtn').addEventListener('click', () => {
  if (injState.active) {
    stopInjection(true);
  } else {
    startInjection().catch((err) => {
      stopInjection(false);
      alert(err.message || 'Failed to start BLE ECG injection.');
    });
  }
});

updateInjectorUi();

$('modeLiveBtn').addEventListener('click', () => {
  transport.sendCommand(encodePowerModeCmd(true));
});

$('modeEventBtn').addEventListener('click', () => {
  transport.sendCommand(encodePowerModeCmd(false));
});

$('thetaSlider').addEventListener('input', (e) => {
  const val = parseFloat(e.target.value);
  $('thetaSliderVal').textContent = val.toFixed(4);
  transport.sendCommand(encodeThetaCmd(val));
});

$('resetSessionBtn').addEventListener('click', () => {
  session.events = [];
  session.hrSamples = [];
  session.sqaCleanTicks = 0;
  session.sqaTotalTicks = 0;
  session.startedAt = Date.now();
  session.unseenAlerts = 0;
  $('criticalBanner').classList.remove('visible');
  renderEventFeed();
  updateTriageBadge();
  transport.sendCommand(encodeResetCountersCmd());
  flashButtonLabel($('resetSessionBtn'), 'Done', 900);
});

$('exportPdfBtn').addEventListener('click', () => {
  const sqaCleanPct = session.sqaTotalTicks > 0
    ? ((session.sqaCleanTicks / session.sqaTotalTicks) * 100).toFixed(1)
    : '100.0';
  exportClinicalPdfReport({
    patientId: session.patientId,
    startedAt: session.startedAt,
    hrStats: statsOf(session.hrSamples, session.lastTelemetry.hrBpm),
    hrvRmssdMs: session.lastTelemetry.hrvRmssdMs,
    sqaCleanPct,
    telemetry: session.lastTelemetry,
    events: session.events,
    latestStripMv: ecgChart.getSnapshotArray()
  });
});

function animate() {
  if (activeTab === 'monitor') ecgChart.render();
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);

async function autoConnect() {
  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const tid = ctrl ? setTimeout(() => ctrl.abort(), 1500) : null;
  try {
    const res = await fetch('/api/info', ctrl ? { signal: ctrl.signal } : undefined);
    if (res.ok) {
      const info = await res.json();
      if (info && info.transport === 'wifi') {
        const host = location.host || info.ip || '192.168.4.1';
        $('wifiHostInput').value = host;
        transport.connectWifi(host);
        return;
      }
    }
  } catch {
    // Fall back to built-in Demo mode when not hosted by board
  } finally {
    if (tid) clearTimeout(tid);
  }
  transport.connectDemo(phoneSynth);
}

autoConnect();
