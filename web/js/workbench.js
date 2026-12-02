/**
 * Simulator Console Controller (/workbench)
 */

const $ = (id) => document.getElementById(id);

let ws = null;
let presetsRendered = false;
let currentState = null;
const logEntries = [];
const TRIAGE_TAGS = ['NORMAL', 'NORMAL', 'ANOMALY', 'CRITICAL'];

function sendCmd(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function renderRhythmButtons(presets, activeId) {
  const grid = $('rhythmGrid');
  if (!presetsRendered) {
    presetsRendered = true;
    grid.innerHTML = Object.values(presets).map((p) => `
      <button class="rhythm-btn" data-rhythm="${p.id}" title="${p.description}">
        <span>${p.name}</span>
        <span class="sev-dot ${p.severity}"></span>
      </button>
    `).join('');

    grid.querySelectorAll('.rhythm-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        sendCmd({ cmd: 'setRhythm', rhythm: btn.dataset.rhythm, applyDefaults: true });
      });
    });
  }

  grid.querySelectorAll('.rhythm-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.rhythm === activeId);
  });
}

function appendBeatLog(b) {
  const tag = TRIAGE_TAGS[b.triageState] || 'NORMAL';
  const html = `
    <div class="log-line">
      <span class="log-tag t${b.triageState}">[${tag}]</span>
      <span class="log-id">#${b.beatId}</span>
      <span class="log-rhythm">${b.rhythmShort}</span>
      <span class="log-meta">${Math.round(b.hrBpm)} BPM · MAE ${b.mae.toFixed(3)} · ${b.reason}</span>
    </div>`;
  logEntries.unshift(html);
  if (logEntries.length > 45) logEntries.pop();
  $('beatLog').innerHTML = logEntries.join('');
}

function updateState(st) {
  currentState = st;
  renderRhythmButtons(st.presets, st.synth.rhythm);

  $('activeRhythmBadge').textContent = `${st.synth.rhythm} · ${st.synth.targetHr} BPM`;
  $('hrSlider').value = st.synth.targetHr;
  $('hrSliderOut').textContent = `${st.synth.targetHr} BPM`;

  const wPct = Math.round(st.synth.baselineWander * 100);
  const ePct = Math.round(st.synth.emgNoise * 100);
  const hPct = Math.round(st.synth.powerline50Hz * 100);
  $('wanderSlider').value = wPct;
  $('wanderSliderOut').textContent = `${wPct}%`;
  $('emgSlider').value = ePct;
  $('emgSliderOut').textContent = `${ePct}%`;
  $('humSlider').value = hPct;
  $('humSliderOut').textContent = `${hPct}%`;
  $('batSlider').value = Math.round(st.mcu.batteryPct);
  $('batSliderOut').textContent = `${Math.round(st.mcu.batteryPct)}%`;

  $('leadOffBtn').classList.toggle('active-toggle', st.synth.leadOff);
  $('leadOffBtn').textContent = st.synth.leadOff ? 'Re-Attach' : 'Lead-Off';

  $('pauseBtn').textContent = st.paused ? 'Resume' : 'Pause';
  $('demoBtn').textContent = st.demoScenarioActive ? '■ Stop Demo' : '▶ Demo';
  $('demoStrip').style.display = st.demoScenarioActive ? 'flex' : 'none';
  if (st.demoLabel) $('demoLabelText').textContent = st.demoLabel;

  $('mcuLat').textContent = `${st.mcu.inferLatencyMs.toFixed(1)} ms`;
  $('mcuMem').textContent = `${st.mcu.flashModelKb} KB`;
  $('mcuCpu').textContent = `${st.mcu.core0LoadPct}% / ${st.mcu.core1LoadPct}%`;
  $('mcuPwr').textContent = `${st.mcu.estCurrentMa} mA`;
  $('beatTotalBadge').textContent = `${st.detector.totalBeats} beats`;
}

function connectBench() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/bench`);
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'state') updateState(msg);
      else if (msg.type === 'beat') appendBeatLog(msg.beat);
    } catch {}
  };
  ws.onclose = () => setTimeout(connectBench, 1500);
}

$('hrSlider').addEventListener('input', (e) => sendCmd({ cmd: 'setParams', targetHr: Number(e.target.value) }));
$('wanderSlider').addEventListener('input', (e) => sendCmd({ cmd: 'setParams', baselineWander: Number(e.target.value) / 100 }));
$('emgSlider').addEventListener('input', (e) => sendCmd({ cmd: 'setParams', emgNoise: Number(e.target.value) / 100 }));
$('humSlider').addEventListener('input', (e) => sendCmd({ cmd: 'setParams', powerline50Hz: Number(e.target.value) / 100 }));
$('batSlider').addEventListener('input', (e) => sendCmd({ cmd: 'setParams', batteryPct: Number(e.target.value) }));

$('motionBurstBtn').addEventListener('click', () => sendCmd({ cmd: 'motionBurst', durationSec: 3.5 }));
$('leadOffBtn').addEventListener('click', () => sendCmd({ cmd: 'setParams', leadOff: !(currentState && currentState.synth.leadOff) }));
$('cleanResetBtn').addEventListener('click', () => {
  sendCmd({ cmd: 'setRhythm', rhythm: 'NSR', applyDefaults: true });
  sendCmd({ cmd: 'setParams', baselineWander: 0.06, emgNoise: 0.03, powerline50Hz: 0.02, leadOff: false });
});
$('pauseBtn').addEventListener('click', () => sendCmd({ cmd: 'togglePause' }));
$('demoBtn').addEventListener('click', () => sendCmd({ cmd: 'toggleDemo' }));

connectBench();
