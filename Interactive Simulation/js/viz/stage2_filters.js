/**
 * stage2_filters.js
 * Stage 2: Synchronized Pre-Emphasis Filter Response |H(e^{jw})| and
 * Before vs. After STFT Power Spectral Subtraction + Noise Floor Visualizer (60 FPS).
 */

import {
  CanvasHost,
  AnimationLoop,
  getTheme,
  clamp,
  expLerp,
  lerpArray,
  formatNum,
  ltr,
  normalizeLang,
  fillStudioBackground,
  drawGrid,
  drawAxes,
  drawPill,
  drawTooltip,
  drawEmptyState
} from './canvas_utils.js';

function powerToDb(arr, floorDb = -80) {
  if (!arr || !arr.length) return null;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    // Detect if already in dB (negative values present or values typically < 0)
    out[i] = clamp(10 * Math.log10(Math.max(v, 1e-12)), floorDb, 40);
  }
  return out;
}

function normalizeSpectrumDb(arr, isAlreadyDb = false) {
  if (!arr || !arr.length) return null;
  if (isAlreadyDb) {
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      out[i] = Number.isFinite(arr[i]) ? arr[i] : -80;
    }
    return out;
  }
  // Heuristic check: if any value is < 0, assume it is already in dB
  let hasNeg = false;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] < 0) { hasNeg = true; break; }
  }
  if (hasNeg) {
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = Number.isFinite(arr[i]) ? arr[i] : -80;
    return out;
  }
  return powerToDb(arr);
}

export class Stage2FiltersViz {
  constructor(options = {}) {
    const preEl = options.preEmphasisCanvas || options.preEmphCanvas || '#canvas-stage2-preemph';
    const specEl = options.spectralCanvas || '#canvas-stage2-spectral';

    this.theme = getTheme();
    this._lang = normalizeLang(
      options.lang || (typeof document !== 'undefined' ? document.documentElement?.lang : 'fa')
    );
    this._sampleRate = 16000;
    this._nyquist = 8000;

    // Pre-emphasis state
    this._targetAlpha = 0.97;
    this._dispAlpha = 0.97;

    // Spectral subtraction state
    this._oversub = 1.5;
    this._spectralFloor = 0.05;
    this._bandLow = 120;
    this._bandHigh = 7200;

    this._freqs = null;
    this._targetBeforeDb = null;
    this._targetAfterDb = null;
    this._targetNoiseDb = null;
    this._dispBeforeDb = null;
    this._dispAfterDb = null;
    this._dispNoiseDb = null;

    this._dbMin = -75;
    this._dbMax = 5;
    this._dispDbMin = -75;
    this._dispDbMax = 5;

    this._isPlaying = false;
    this._playhead = 0;

    this.preHost = new CanvasHost(preEl);
    this.specHost = new CanvasHost(specEl);

    this.loop = new AnimationLoop((dt, time) => this._render(dt, time));
    this.loop.start();
  }

  update(pipelineData) {
    if (!pipelineData) return;
    const s2 = pipelineData.stage2 || pipelineData.filters || pipelineData;
    const params = pipelineData.params || pipelineData.config || {};

    this._sampleRate = s2.preEmphasisResponse?.sampleRate || s2.sampleRate || pipelineData.sampleRate || 16000;
    this._nyquist = this._sampleRate / 2;

    const alpha = s2.preEmphasisResponse?.alpha ?? params.alpha ?? s2.alpha ?? s2.preEmphasis?.alpha;
    if (Number.isFinite(alpha)) {
      this._targetAlpha = clamp(alpha, 0, 0.995);
    }

    const ss = s2.spectralSubtraction || s2.spectral || s2;
    const info = ss.info || {};
    this._oversub = info.oversub ?? ss.oversub ?? params.oversub ?? this._oversub;
    this._spectralFloor = info.spectralFloor ?? ss.spectralFloor ?? params.spectralFloor ?? this._spectralFloor;
    this._bandLow = info.fminHz ?? ss.bandLowHz ?? 120;
    this._bandHigh = info.fmaxHz ?? ss.bandHighHz ?? 7200;

    // Bind exact PipelineResult.stage2 fields (beforePsdDb, afterPsdDb, noisePsdDb, freqsHz)
    const beforeRaw = ss.beforePsdDb || ss.beforeDb || ss.beforePsd || ss.beforePower || null;
    const afterRaw = ss.afterPsdDb || ss.afterDb || ss.afterPsd || ss.afterPower || null;
    const noiseRaw = ss.noisePsdDb || ss.noiseFloorDb || ss.noisePsd || ss.noisePower || null;

    const beforeIsDb = Boolean(ss.beforePsdDb || ss.beforeDb);
    const afterIsDb = Boolean(ss.afterPsdDb || ss.afterDb);
    const noiseIsDb = Boolean(ss.noisePsdDb || ss.noiseFloorDb);

    if (beforeRaw && afterRaw) {
      const bDb = normalizeSpectrumDb(beforeRaw, beforeIsDb);
      const aDb = normalizeSpectrumDb(afterRaw, afterIsDb);
      const nDb = noiseRaw ? normalizeSpectrumDb(noiseRaw, noiseIsDb) : null;

      // Normalize dB relative to peak of before-spectrum so visual range is always crisp
      let peakDb = -Infinity;
      for (let i = 0; i < bDb.length; i++) {
        if (bDb[i] > peakDb) peakDb = bDb[i];
      }
      if (!Number.isFinite(peakDb)) peakDb = 0;

      // Shift so peak sits cleanly near -4 dB (preserve exact relative dB differences)
      const shift = -4 - peakDb;
      const oversubDbBoost = this._oversub > 0.02 ? 10 * Math.log10(this._oversub) : -30;
      const len = bDb.length;
      const bNorm = new Float32Array(len);
      const aNorm = new Float32Array(len);
      const nNorm = new Float32Array(len);

      let minVal = 0;
      for (let i = 0; i < len; i++) {
        bNorm[i] = clamp(bDb[i] + shift, -85, 5);
        aNorm[i] = clamp(aDb[i] + shift, -85, 5);
        if (nDb) {
          // Display effective oversubtracted noise threshold beta * N_hat(k)
          nNorm[i] = clamp(nDb[i] + shift + oversubDbBoost, -85, 5);
        } else {
          nNorm[i] = clamp(bNorm[i] - 18, -85, 5);
        }
        if (aNorm[i] < minVal) minVal = aNorm[i];
      }

      this._targetBeforeDb = bNorm;
      this._targetAfterDb = aNorm;
      this._targetNoiseDb = nNorm;

      const freqsArr = ss.freqsHz || ss.freqs;
      if (freqsArr && freqsArr.length === len) {
        this._freqs = freqsArr;
      } else {
        const freqs = new Float32Array(len);
        for (let i = 0; i < len; i++) {
          freqs[i] = (i / Math.max(1, len - 1)) * this._nyquist;
        }
        this._freqs = freqs;
      }

      this._dbMax = 4;
      this._dbMin = clamp(Math.floor((minVal - 6) / 10) * 10, -80, -45);
    }
  }

  setLang(lang) {
    this._lang = normalizeLang(lang);
  }

  setPlayhead(progress01, isPlaying = false) {
    this._playhead = clamp(Number(progress01) || 0, 0, 1);
    this._isPlaying = Boolean(isPlaying);
  }

  setActive(visible) {
    this.loop.setActive(visible);
    if (visible) {
      this.preHost.resize();
      this.specHost.resize();
    }
  }

  destroy() {
    this.loop.destroy();
    this.preHost.destroy();
    this.specHost.destroy();
  }

  _evalPreEmphasisDb(freqHz, alpha) {
    const omega = (2 * Math.PI * freqHz) / this._sampleRate;
    const magSq = 1 + alpha * alpha - 2 * alpha * Math.cos(omega);
    const mag = Math.sqrt(Math.max(magSq, 1e-10));
    return { mag, db: 20 * Math.log10(mag) };
  }

  _render(dt, time) {
    this._dispAlpha = expLerp(this._dispAlpha, this._targetAlpha, 18, dt);
    this._dispDbMin = expLerp(this._dispDbMin, this._dbMin, 10, dt);
    this._dispDbMax = expLerp(this._dispDbMax, this._dbMax, 10, dt);

    if (this._targetBeforeDb) {
      this._dispBeforeDb = lerpArray(this._dispBeforeDb, this._targetBeforeDb, 15, dt);
      this._dispAfterDb = lerpArray(this._dispAfterDb, this._targetAfterDb, 15, dt);
      this._dispNoiseDb = lerpArray(this._dispNoiseDb, this._targetNoiseDb, 15, dt);
    }

    this._renderPreEmphasis(time);
    this._renderSpectral(time);
  }

  _renderPreEmphasis(time) {
    if (!this.preHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.preHost;
    const theme = this.theme;
    const alpha = this._dispAlpha;

    fillStudioBackground(ctx, w, h, theme);

    const rect = {
      x: 52,
      y: 30,
      w: Math.max(40, w - 70),
      h: Math.max(40, h - 62)
    };

    const minDb = -36;
    const maxDb = 10;
    const dbToY = (db) => rect.y + (1 - (clamp(db, minDb, maxDb) - minDb) / (maxDb - minDb)) * rect.h;
    const freqToX = (f) => rect.x + clamp(f / this._nyquist, 0, 1) * rect.w;

    drawGrid(ctx, rect, 4, 4, theme);

    // 0 dB reference dashed line
    const zeroY = dbToY(0);
    ctx.save();
    ctx.strokeStyle = theme.gridStrong;
    ctx.setLineDash([5, 5]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(rect.x, zeroY);
    ctx.lineTo(rect.x + rect.w, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // Axes
    const xTicks = [
      { pos: 0, label: '0 Hz' },
      { pos: 0.25, label: '2 kHz' },
      { pos: 0.5, label: '4 kHz' },
      { pos: 0.75, label: '6 kHz' },
      { pos: 1.0, label: '8 kHz' }
    ];
    const yTicks = [
      { pos: (minDb - minDb) / (maxDb - minDb), label: '-36 dB' },
      { pos: (-24 - minDb) / (maxDb - minDb), label: '-24 dB' },
      { pos: (-12 - minDb) / (maxDb - minDb), label: '-12 dB' },
      { pos: (0 - minDb) / (maxDb - minDb), label: '0 dB' },
      { pos: (maxDb - minDb) / (maxDb - minDb), label: '+10 dB' }
    ];
    drawAxes(ctx, rect, xTicks, yTicks, theme);

    // Sample analytic curve
    const N = 220;
    const pts = [];
    for (let i = 0; i <= N; i++) {
      const f = (i / N) * this._nyquist;
      const { db } = this._evalPreEmphasisDb(f, alpha);
      pts.push({ x: freqToX(f), y: dbToY(db), f, db });
    }

    // Subtle shaded area relative to 0 dB (boost vs attenuation)
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x, zeroY);
    for (const p of pts) ctx.lineTo(p.x, p.y);
    ctx.lineTo(pts[pts.length - 1].x, zeroY);
    ctx.closePath();

    const grad = ctx.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
    grad.addColorStop(0, 'rgba(245, 158, 11, 0.34)');
    grad.addColorStop(clamp((zeroY - rect.y) / rect.h, 0.05, 0.95), 'rgba(245, 158, 11, 0.05)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.10)');
    ctx.fillStyle = grad;
    ctx.fill();

    // Glowing main frequency response curve
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      if (i === 0) ctx.moveTo(pts[i].x, pts[i].y);
      else ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.strokeStyle = theme.amber;
    ctx.lineWidth = 2.4;
    ctx.shadowColor = theme.amberGlow;
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Crossover 0 dB marker when alpha > 0.01
    if (alpha > 0.01) {
      const cosW = clamp(alpha / 2, -1, 1);
      const fCross = (Math.acos(cosW) / (2 * Math.PI)) * this._sampleRate;
      const cx = freqToX(fCross);
      ctx.beginPath();
      ctx.arc(cx, zeroY, 4, 0, Math.PI * 2);
      ctx.fillStyle = theme.bg;
      ctx.fill();
      ctx.strokeStyle = theme.amber;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.font = `500 10px ${theme.fontMono}`;
      ctx.fillStyle = theme.textMuted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(`0 dB @ ${(fCross / 1000).toFixed(2)} kHz`, cx, zeroY - 8);
    }
    ctx.restore();

    // Top-right badge showing live alpha and Nyquist boost
    const nyqBoost = this._evalPreEmphasisDb(this._nyquist, alpha).db;
    const pulse = this._isPlaying ? (0.5 + 0.5 * Math.sin(time * 5)) : 0;
    drawPill(
      ctx,
      rect.x + rect.w - 4,
      5,
      `α = ${alpha.toFixed(2)}  ·  8 kHz: ${nyqBoost >= 0 ? '+' : ''}${nyqBoost.toFixed(1)} dB`,
      {
        align: 'right',
        font: `600 10.5px ${theme.fontMono}`,
        color: theme.amber,
        bg: `rgba(245, 158, 11, ${(0.10 + pulse * 0.06).toFixed(2)})`,
        border: 'rgba(245, 158, 11, 0.35)',
        height: 20,
        theme
      }
    );

    // Interactive hover inspection
    const inside = pointer.inside &&
      pointer.x >= rect.x && pointer.x <= rect.x + rect.w &&
      pointer.y >= rect.y && pointer.y <= rect.y + rect.h;

    if (inside) {
      const f = clamp((pointer.x - rect.x) / rect.w, 0, 1) * this._nyquist;
      const { mag, db } = this._evalPreEmphasisDb(f, alpha);
      const py = dbToY(db);

      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.30)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pointer.x, rect.y);
      ctx.lineTo(pointer.x, rect.y + rect.h);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(pointer.x, py, 5, 0, Math.PI * 2);
      ctx.fillStyle = theme.amber;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();

      const isEn = this._lang === 'en';
      drawTooltip(
        ctx, w, h, pointer.x, py,
        isEn ? `Pre-Emphasis (α = ${alpha.toFixed(2)})` : `پاسخ پیش‌تاکید (${ltr('α = ' + alpha.toFixed(2))})`,
        [
          { label: isEn ? 'Frequency' : 'فرکانس', value: `${Math.round(f)} Hz`, color: theme.cyan },
          { label: isEn ? 'Gain |H(f)|' : 'بهره |H(f)|', value: `${db >= 0 ? '+' : ''}${formatNum(db, 2)} dB`, color: theme.amber },
          { label: isEn ? 'Linear Factor' : 'ضریب خطی', value: `×${formatNum(mag, 3)}`, color: theme.emerald }
        ],
        theme
      );
    }
  }

  _renderSpectral(time) {
    if (!this.specHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.specHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (!this._dispBeforeDb || !this._dispAfterDb || !this._freqs) {
      drawEmptyState(
        ctx, w, h,
        isEn ? 'Signal spectrum appears after loading audio' : 'طیف سیگنال پس از بارگذاری صوت نمایش داده می‌شود',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);

    const rect = {
      x: 52,
      y: 30,
      w: Math.max(40, w - 70),
      h: Math.max(40, h - 62)
    };

    const minDb = this._dispDbMin;
    const maxDb = this._dispDbMax;
    const dbToY = (db) => rect.y + (1 - (clamp(db, minDb, maxDb) - minDb) / Math.max(1, maxDb - minDb)) * rect.h;
    const freqToX = (f) => rect.x + clamp(f / this._nyquist, 0, 1) * rect.w;

    // Subtle active speech band shading (120–7200 Hz)
    const xLow = freqToX(this._bandLow);
    const xHigh = freqToX(this._bandHigh);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.035)';
    ctx.fillRect(xLow, rect.y, xHigh - xLow, rect.h);

    drawGrid(ctx, rect, 4, 4, theme);

    const xTicks = [
      { pos: 0, label: '0 Hz' },
      { pos: 0.25, label: '2 kHz' },
      { pos: 0.5, label: '4 kHz' },
      { pos: 0.75, label: '6 kHz' },
      { pos: 1.0, label: '8 kHz' }
    ];
    const yTicks = [];
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const val = minDb + f * (maxDb - minDb);
      yTicks.push({ pos: f, label: `${Math.round(val)} dB` });
    }
    drawAxes(ctx, rect, xTicks, yTicks, theme);

    const len = this._dispBeforeDb.length;
    const shimmer = this._isPlaying ? Math.sin(time * 8) * 0.45 : 0;

    // 1. Removed-noise delta fill between Before and After
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const px = freqToX(this._freqs[i]);
      const py = dbToY(this._dispBeforeDb[i] + shimmer);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    for (let i = len - 1; i >= 0; i--) {
      const px = freqToX(this._freqs[i]);
      const py = dbToY(this._dispAfterDb[i] + shimmer);
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(248, 113, 113, 0.14)';
    ctx.fill();

    // 2. After spectrum glowing fill
    ctx.beginPath();
    ctx.moveTo(freqToX(this._freqs[0]), rect.y + rect.h);
    for (let i = 0; i < len; i++) {
      ctx.lineTo(freqToX(this._freqs[i]), dbToY(this._dispAfterDb[i] + shimmer));
    }
    ctx.lineTo(freqToX(this._freqs[len - 1]), rect.y + rect.h);
    ctx.closePath();
    const afterGrad = ctx.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
    afterGrad.addColorStop(0, 'rgba(56, 189, 248, 0.24)');
    afterGrad.addColorStop(1, 'rgba(56, 189, 248, 0.01)');
    ctx.fillStyle = afterGrad;
    ctx.fill();

    // 3. Before spectrum stroke (rose)
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const px = freqToX(this._freqs[i]);
      const py = dbToY(this._dispBeforeDb[i] + shimmer);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = 'rgba(248, 113, 113, 0.78)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // 4. Noise floor PSD curve (dashed amber)
    if (this._dispNoiseDb) {
      ctx.beginPath();
      for (let i = 0; i < len; i++) {
        const px = freqToX(this._freqs[i]);
        const py = dbToY(this._dispNoiseDb[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 5. After spectrum crisp cyan focal line
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const px = freqToX(this._freqs[i]);
      const py = dbToY(this._dispAfterDb[i] + shimmer);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = theme.cyan;
    ctx.lineWidth = 2.1;
    ctx.shadowColor = theme.cyanGlow;
    ctx.shadowBlur = 8;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.restore();

    // Compact legend pills in top bar
    let lx = rect.x + rect.w - 4;
    const drawLeg = (label, color) => {
      const pill = drawPill(ctx, lx, 5, label, {
        align: 'right',
        font: `500 10.5px ${theme.fontUi}`,
        color,
        bg: 'rgba(18, 26, 43, 0.88)',
        border: 'rgba(148, 163, 184, 0.2)',
        height: 20,
        padX: 8,
        theme
      });
      lx = pill.x - 6;
    };
    drawLeg(isEn ? 'Denoised' : 'پس از فیلتر', theme.cyan);
    drawLeg(isEn ? 'Before' : 'قبل از فیلتر', theme.rose);
    drawLeg(
      isEn ? `Noise Floor (×${formatNum(this._oversub, 1)})` : `کف نویز (${ltr('×' + formatNum(this._oversub, 1))})`,
      theme.amber
    );

    // Interactive hover crosshair
    const inside = pointer.inside &&
      pointer.x >= rect.x && pointer.x <= rect.x + rect.w &&
      pointer.y >= rect.y && pointer.y <= rect.y + rect.h;

    if (inside) {
      const frac = clamp((pointer.x - rect.x) / rect.w, 0, 1);
      const bin = clamp(Math.round(frac * (len - 1)), 0, len - 1);
      const freq = this._freqs[bin];
      const bVal = this._dispBeforeDb[bin];
      const aVal = this._dispAfterDb[bin];
      const nVal = this._dispNoiseDb ? this._dispNoiseDb[bin] : NaN;
      const reduction = Math.max(0, bVal - aVal);

      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.30)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pointer.x, rect.y);
      ctx.lineTo(pointer.x, rect.y + rect.h);
      ctx.stroke();
      ctx.setLineDash([]);

      // Dots on before & after
      const drawDot = (y, color) => {
        ctx.beginPath();
        ctx.arc(pointer.x, y, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      };
      drawDot(dbToY(bVal), theme.rose);
      drawDot(dbToY(aVal), theme.cyan);
      ctx.restore();

      drawTooltip(
        ctx, w, h, pointer.x, dbToY(aVal),
        isEn ? `Spectrum @ ${Math.round(freq)} Hz` : `طیف در ${ltr(Math.round(freq) + ' Hz')}`,
        [
          { label: isEn ? 'Before Denoise' : 'قبل از حذف نویز', value: `${formatNum(bVal, 1)} dB`, color: theme.rose },
          { label: isEn ? 'After Denoise' : 'پس از حذف نویز', value: `${formatNum(aVal, 1)} dB`, color: theme.cyan },
          { label: isEn ? 'Est. Noise Floor' : 'کف نویز تخمینی', value: `${formatNum(nVal, 1)} dB`, color: theme.amber },
          { label: isEn ? 'Noise Cut (Δ)' : 'تضعیف نویز (Δ)', value: `-${formatNum(reduction, 1)} dB`, color: theme.emerald }
        ],
        theme
      );
    }
  }
}
