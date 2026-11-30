/**
 * CardioPatch Mobile Companion Controller
 */

import { CardioTransport } from './transport.js';
import { EcgScopeChart, AutoencoderChart } from './charts.js';
import { encodePowerModeCmd, encodeThetaCmd, encodeResetCountersCmd } from './protocol.js';
import { exportClinicalPdfReport } from './pdf_report.js';

const $ = (id) => document.getElementById(id);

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
    deferredCount: 0,
    suppressedCount: 0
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
  sqaPill.textContent = tel.sqaStatus === 2 ? 'Lead Off' : `${tel.sqaScore}%`;
  sqaPill.className = 'pill ' + (tel.sqaStatus === 0 ? 'green' : (tel.sqaStatus === 1 ? 'amber' : 'red'));
  $('batVal').textContent = `${tel.batteryPct}%`;

  const adhesion = $('adhesionBanner');
  if (tel.sqaStatus !== 0) {
    adhesion.classList.add('visible');
    $('adhesionSub').textContent = tel.sqaStatus === 2
      ? 'Electrode disconnected'
      : 'Motion noise · alerts paused';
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
  $('sqaSub').textContent = tel.sqaStatus === 0 ? 'Clean' : (tel.sqaStatus === 2 ? 'Lead off' : 'Noisy');

  // Stream mode sync
  $('modeLiveBtn').classList.toggle('active', tel.powerMode === 1);
  $('modeEventBtn').classList.toggle('active', tel.powerMode === 0);
  $('modeHint').textContent = tel.powerMode === 1 ? 'Live' : 'Low Power';

  // Autoencoder MAE gauge
  $('maeVal').textContent = tel.mae.toFixed(3);
  $('thetaVal').textContent = tel.theta.toFixed(3);
  const maxBar = Math.max(tel.theta * 2.8, 0.16);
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

  // Triage counts
  $('cntRetain').textContent = tel.retainedCount;
  $('cntDefer').textContent = tel.deferredCount;
  $('cntSuppress').textContent = tel.suppressedCount;
  const totTriaged = tel.retainedCount + tel.deferredCount + tel.suppressedCount;
  const supPct = totTriaged > 0 ? Math.round((tel.suppressedCount / totTriaged) * 100) : 0;
  $('suppressPctPill').textContent = `${supPct}% filtered`;
}

function handleBeatDiag(diag) {
  const hIcon = $('heartIcon');
  hIcon.classList.add('beat');
  setTimeout(() => hIcon.classList.remove('beat'), 140);

  const isAnom = diag.triageState === 3 || diag.triageState === 2 || diag.mae > diag.theta;
  aeChart.update(diag.input150, diag.recon150, diag.mae, diag.theta, isAnom);

  if (diag.triageState !== 0) {
    const entry = {
      ...diag,
      id: `${diag.beatId}-${diag.timestamp}`,
      userResolution: null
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

    let actionsHtml = '';
    if (ev.triageState === 2 && !ev.userResolution) {
      actionsHtml = `
        <div class="event-actions">
          <button class="btn sm danger" data-resolve="${ev.id}" data-act="Confirmed">Confirm</button>
          <button class="btn sm success" data-resolve="${ev.id}" data-act="Ignored">Ignore</button>
        </div>`;
    } else if (ev.userResolution) {
      actionsHtml = `<div class="event-meta" style="color:var(--blue);font-weight:600;">${ev.userResolution}</div>`;
    }

    return `
      <div class="event-item ${cls}">
        <div class="event-top">
          <span class="event-name">${ev.rhythmName}</span>
          <span class="pill ${pillCls}">${ev.triageLabel}</span>
        </div>
        <div class="event-meta">
          ${timeStr} · ${Math.round(ev.hrBpm)} BPM · MAE ${ev.mae.toFixed(3)}
        </div>
        ${actionsHtml}
      </div>`;
  }).join('');

  list.querySelectorAll('[data-resolve]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.resolve;
      const act = btn.dataset.act;
      const target = session.events.find((e) => e.id === id);
      if (target) {
        target.userResolution = act;
        renderEventFeed();
      }
    });
  });
}

// Transport
const transport = new CardioTransport({
  onPacket(pkt) {
    if (pkt.type === 'ecg') ecgChart.pushSamples(pkt.samplesMv);
    else if (pkt.type === 'telemetry') handleTelemetry(pkt);
    else if (pkt.type === 'diag') handleBeatDiag(pkt);
  },
  onStatus({ state, label }) {
    $('connLabel').textContent = label;
    const dot = $('connDot');
    dot.className = 'brand-dot ' + (state === 'connected' ? 'connected' : (state === 'connecting' ? 'connecting' : ''));
  }
});

// Controls
$('ackCriticalBtn').addEventListener('click', () => {
  $('criticalBanner').classList.remove('visible');
});

$('clearEventsBtn').addEventListener('click', () => {
  session.events = [];
  renderEventFeed();
});

$('btnConnectSim').addEventListener('click', () => {
  transport.connectSimulator();
});

$('btnConnectBle').addEventListener('click', async () => {
  try {
    await transport.connectWebBluetooth();
  } catch (err) {
    alert(err.message || 'Bluetooth connection failed.');
    transport.connectSimulator();
  }
});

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

transport.connectSimulator();
