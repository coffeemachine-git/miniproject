/**
 * Local ECG Summary Report Generator (Zero Cloud Upload)
 */

import { renderEcgStripDataUrl } from './charts.js';

export function exportClinicalPdfReport(sessionData) {
  const {
    patientId,
    startedAt,
    hrStats,
    hrvRmssdMs,
    sqaCleanPct,
    telemetry,
    events,
    latestStripMv
  } = sessionData;

  const stripImg = renderEcgStripDataUrl(latestStripMv, 'ECG · 25 mm/s · 250 Hz');
  const durationMin = Math.max(0.1, (Date.now() - startedAt) / 60000).toFixed(1);
  const totalTriaged = (telemetry.retainedCount || 0) + (telemetry.deferredCount || 0) + (telemetry.suppressedCount || 0);
  const suppressionRate = totalTriaged > 0
    ? ((telemetry.suppressedCount / totalTriaged) * 100).toFixed(1)
    : '0.0';

  const eventRows = events.slice(0, 25).map((ev) => `
    <tr>
      <td>${new Date(ev.timestamp).toLocaleTimeString()}</td>
      <td><strong>${ev.rhythmName}</strong></td>
      <td><span class="tag tag-${ev.triageLabel.toLowerCase()}">${ev.triageLabel}</span></td>
      <td>${ev.hrBpm.toFixed(0)} BPM</td>
      <td>${ev.mae.toFixed(3)} / ${ev.theta.toFixed(3)}</td>
      <td>${ev.sqaScore}%</td>
      <td>${ev.userResolution || '—'}</td>
    </tr>
  `).join('') || '<tr><td colspan="7" style="text-align:center;color:#8E8E93;">No alerts logged</td></tr>';

  const reportHtml = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CardioPatch Report</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; color: #1D1D1F; background: #FFFFFF; margin: 32px; line-height: 1.45; }
  .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #E5E5EA; padding-bottom: 14px; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  .sub { font-size: 12px; color: #6E6E73; margin-top: 3px; }
  .badge { background: #F5F5F7; color: #1D1D1F; padding: 5px 11px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }
  .card { border: 1px solid #E5E5EA; border-radius: 14px; padding: 12px 14px; background: #FAFAFC; }
  .card .k { font-size: 11px; color: #6E6E73; font-weight: 600; }
  .card .v { font-size: 22px; font-weight: 700; color: #1D1D1F; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .card .s { font-size: 11px; color: #8E8E93; margin-top: 2px; }
  h2 { font-size: 13px; color: #6E6E73; margin: 20px 0 8px; font-weight: 600; }
  .strip { width: 100%; border: 1px solid #E5E5EA; border-radius: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { border-bottom: 1px solid #E5E5EA; padding: 8px 10px; text-align: left; }
  th { color: #6E6E73; font-weight: 600; font-size: 11px; }
  .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10px; font-weight: 600; }
  .tag-retain { background: rgba(255,59,48,0.12); color: #D70015; }
  .tag-defer { background: rgba(255,149,0,0.14); color: #C93400; }
  .tag-suppress { background: #EFEFF4; color: #6E6E73; }
  .footer { margin-top: 24px; font-size: 11px; color: #8E8E93; border-top: 1px solid #E5E5EA; padding-top: 10px; display: flex; justify-content: space-between; }
  .print-btn { background: #007AFF; color: #FFFFFF; border: none; padding: 8px 16px; border-radius: 999px; font-weight: 600; font-size: 13px; cursor: pointer; margin-bottom: 16px; }
  @media print { .print-btn { display: none; } body { margin: 12px; } }
</style>
</head>
<body>
  <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  <div class="header">
    <div>
      <h1>CardioPatch ECG Report</h1>
      <div class="sub">${patientId} · ${durationMin} min · ${new Date().toLocaleString()}</div>
    </div>
    <div class="badge">On-Device</div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="k">Heart Rate</div>
      <div class="v">${hrStats.avg.toFixed(0)} BPM</div>
      <div class="s">${hrStats.min.toFixed(0)}–${hrStats.max.toFixed(0)} BPM</div>
    </div>
    <div class="card">
      <div class="k">HRV &amp; Signal</div>
      <div class="v">${hrvRmssdMs} ms</div>
      <div class="s">Clean ${sqaCleanPct}%</div>
    </div>
    <div class="card">
      <div class="k">Alerts</div>
      <div class="v">${telemetry.retainedCount} Retained</div>
      <div class="s">${telemetry.deferredCount} Deferred · ${telemetry.suppressedCount} Suppressed (${suppressionRate}%)</div>
    </div>
  </div>

  <h2>ECG Strip</h2>
  <img class="strip" src="${stripImg}" alt="ECG Strip" />

  <h2>Event Log</h2>
  <table>
    <thead>
      <tr>
        <th>Time</th>
        <th>Rhythm</th>
        <th>Triage</th>
        <th>HR</th>
        <th>MAE / &theta;</th>
        <th>Signal</th>
        <th>Review</th>
      </tr>
    </thead>
    <tbody>${eventRows}</tbody>
  </table>

  <div class="footer">
    <span>CardioPatch Local Report</span>
    <span>Prototype only — not a medical diagnostic device.</span>
  </div>
</body>
</html>`;

  const w = window.open('', '_blank', 'width=960,height=780');
  if (w) {
    w.document.open();
    w.document.write(reportHtml);
    w.document.close();
  } else {
    const blob = new Blob([reportHtml], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `CardioPatch_Report_${Date.now()}.html`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
}
