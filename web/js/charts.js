/**
 * High-DPI Apple Light-Theme Canvas Renderers
 *   1. EcgScopeChart    - 250 Hz 25 mm/s scrolling ECG grid
 *   2. AutoencoderChart - Input x vs Reconstructed x_hat + MAE residual shading
 */

function resizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.round(rect.width));
  const h = Math.max(10, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export class EcgScopeChart {
  constructor(canvas, bufferLen = 1000) {
    this.canvas = canvas;
    this.bufferLen = bufferLen; // 4s @ 250 Hz
    this.samples = new Float32Array(bufferLen);
    this.writeIdx = 0;
    this.totalReceived = 0;
    this.alertLevel = 0; // 0=normal, 2=defer, 3=retain
    this.sqaStatus = 0;
    this.dispMin = -0.9;
    this.dispMax = 1.3;
  }

  pushSamples(arrMv) {
    for (let i = 0; i < arrMv.length; i++) {
      this.samples[this.writeIdx] = arrMv[i];
      this.writeIdx = (this.writeIdx + 1) % this.bufferLen;
      this.totalReceived++;
    }
  }

  getSnapshotArray() {
    const out = new Float32Array(this.bufferLen);
    for (let i = 0; i < this.bufferLen; i++) {
      out[i] = this.samples[(this.writeIdx + i) % this.bufferLen];
    }
    return out;
  }

  render() {
    const { ctx, w, h } = resizeCanvas(this.canvas);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    // Subtle Apple Watch ECG style rose grid
    const majorCols = 20;
    const minorStepX = w / (majorCols * 5);
    const majorStepX = w / majorCols;
    const majorRows = 6;
    const minorStepY = h / (majorRows * 5);
    const majorStepY = h / majorRows;

    ctx.lineWidth = 0.75;
    ctx.strokeStyle = 'rgba(255, 45, 85, 0.055)';
    ctx.beginPath();
    for (let x = 0; x <= w; x += minorStepX) {
      ctx.moveTo(x, 0); ctx.lineTo(x, h);
    }
    for (let y = 0; y <= h; y += minorStepY) {
      ctx.moveTo(0, y); ctx.lineTo(w, y);
    }
    ctx.stroke();

    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(255, 45, 85, 0.13)';
    ctx.beginPath();
    for (let x = 0; x <= w; x += majorStepX) {
      ctx.moveTo(x, 0); ctx.lineTo(x, h);
    }
    for (let y = 0; y <= h; y += majorStepY) {
      ctx.moveTo(0, y); ctx.lineTo(w, y);
    }
    ctx.stroke();

    // Smooth auto-ranging so tall precordial R-peaks never flat-top on the canvas
    let curMin = -0.7;
    let curMax = 1.1;
    for (let i = 0; i < this.bufferLen; i += 2) {
      const v = this.samples[i];
      if (v < curMin) curMin = v;
      if (v > curMax) curMax = v;
    }
    curMin = Math.max(-3.6, curMin - 0.18);
    curMax = Math.min(3.6, curMax + 0.18);
    this.dispMin += (curMin < this.dispMin ? 0.25 : 0.04) * (curMin - this.dispMin);
    this.dispMax += (curMax > this.dispMax ? 0.25 : 0.04) * (curMax - this.dispMax);
    const span = Math.max(1.6, this.dispMax - this.dispMin);
    const padY = 10;
    const plotH = h - padY * 2;

    let strokeColor = '#FF2D55';
    if (this.sqaStatus === 2 || this.sqaStatus === 1) {
      strokeColor = '#AEAEB2';
    } else if (this.alertLevel === 3) {
      strokeColor = '#FF3B30';
    } else if (this.alertLevel === 2) {
      strokeColor = '#FF9500';
    }

    ctx.save();
    ctx.lineWidth = 2.0;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = strokeColor;

    ctx.beginPath();
    const stepX = w / (this.bufferLen - 1);
    for (let i = 0; i < this.bufferLen; i++) {
      const idx = (this.writeIdx + i) % this.bufferLen;
      const mv = this.samples[idx];
      const x = i * stepX;
      const norm = (mv - this.dispMin) / span;
      const y = Math.max(4, Math.min(h - 4, padY + (1 - norm) * plotH));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = 'rgba(110, 110, 115, 0.72)';
    ctx.font = '600 10px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
    ctx.fillText('25 mm/s · 250 Hz', 10, 15);
  }
}

export class AutoencoderChart {
  constructor(canvas) {
    this.canvas = canvas;
    this.input150 = null;
    this.recon150 = null;
    this.mae = 0;
    this.theta = 0.0517;
    this.isAnomaly = false;
  }

  update(input150, recon150, mae, theta, isAnomaly) {
    this.input150 = input150;
    this.recon150 = recon150;
    this.mae = mae;
    this.theta = theta;
    this.isAnomaly = isAnomaly;
    this.render();
  }

  render() {
    const { ctx, w, h } = resizeCanvas(this.canvas);
    ctx.fillStyle = '#FAFAFC';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(0, 0, 0, 0.05)';
    ctx.lineWidth = 1;
    for (let r = 1; r <= 3; r++) {
      const y = (h * r) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y); ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (!this.input150 || !this.recon150) {
      ctx.fillStyle = '#8E8E93';
      ctx.font = '500 12px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
      ctx.fillText('Waiting for beat…', 12, h / 2 + 4);
      return;
    }

    const padX = 8;
    const padY = 12;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const N = this.input150.length;
    const toX = (i) => padX + (i / (N - 1)) * plotW;
    const toY = (v) => padY + (1 - Math.max(0, Math.min(1, v))) * plotH;

    // Shaded residual
    ctx.fillStyle = this.isAnomaly ? 'rgba(255, 59, 48, 0.14)' : 'rgba(0, 122, 255, 0.10)';
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = toX(i);
      const y = toY(this.input150[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = N - 1; i >= 0; i--) {
      ctx.lineTo(toX(i), toY(this.recon150[i]));
    }
    ctx.closePath();
    ctx.fill();

    // Reconstruction x_hat
    ctx.save();
    ctx.strokeStyle = '#8E8E93';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = toX(i);
      const y = toY(this.recon150[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();

    // Input x
    ctx.strokeStyle = this.isAnomaly ? '#FF3B30' : '#007AFF';
    ctx.lineWidth = 2.0;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = toX(i);
      const y = toY(this.input150[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

/**
 * Render an offscreen ECG strip PNG data URL for PDF Export
 */
export function renderEcgStripDataUrl(samplesMv, title = 'ECG · 25 mm/s · 250 Hz') {
  const c = document.createElement('canvas');
  c.width = 900;
  c.height = 180;
  const ctx = c.getContext('2d');

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, c.width, c.height);

  ctx.strokeStyle = 'rgba(255, 45, 85, 0.08)';
  ctx.lineWidth = 0.7;
  for (let x = 0; x <= c.width; x += 9) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, c.height); ctx.stroke();
  }
  for (let y = 0; y <= c.height; y += 9) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(c.width, y); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(255, 45, 85, 0.18)';
  ctx.lineWidth = 1.0;
  for (let x = 0; x <= c.width; x += 45) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, c.height); ctx.stroke();
  }
  for (let y = 0; y <= c.height; y += 45) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(c.width, y); ctx.stroke();
  }

  ctx.strokeStyle = '#1D1D1F';
  ctx.lineWidth = 1.7;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  const midY = c.height * 0.58;
  const scaleY = 54;
  const stepX = c.width / Math.max(1, samplesMv.length - 1);
  for (let i = 0; i < samplesMv.length; i++) {
    const x = i * stepX;
    const y = Math.max(8, Math.min(c.height - 8, midY - samplesMv[i] * scaleY));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#6E6E73';
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText(title, 10, 16);
  return c.toDataURL('image/png');
}
