/**
 * stage1_waveform.js
 * Stage 1: Raw / Standardized Audio Input Waveform Visualizer (60 FPS).
 * Smooth peak+RMS acoustic ribbon, synced playhead glow, click/drag seek,
 * and hover time/amplitude/dB inspection.
 */

import {
  CanvasHost,
  AnimationLoop,
  getTheme,
  clamp,
  expLerp,
  lerpArray,
  downsampleMinMax,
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

export class Stage1WaveformViz {
  constructor(options = {}) {
    const canvasTarget = options instanceof HTMLElement || typeof options === 'string'
      ? options
      : (options.canvas || options.el || '#canvas-stage1-waveform');

    this.onSeek = typeof options === 'object' ? (options.onSeek || null) : null;
    this.theme = getTheme();
    this._lang = normalizeLang(
      (typeof options === 'object' && options.lang) ||
      (typeof document !== 'undefined' ? document.documentElement?.lang : 'fa')
    );

    this._samples = null;
    this._sampleRate = 16000;
    this._duration = 0;
    this._meta = {};

    // Downsampled target & smoothly interpolated display envelopes
    this._numBuckets = 320;
    this._targetMins = null;
    this._targetMaxs = null;
    this._targetRms = null;
    this._dispMins = null;
    this._dispMaxs = null;
    this._dispRms = null;

    // Playhead & energy state
    this._targetPlayhead = 0;
    this._dispPlayhead = 0;
    this._isPlaying = false;
    this._energyGlow = 0;
    this._hoverX = null;

    this.host = new CanvasHost(canvasTarget, {
      onResize: (w) => this._rebuildBuckets(w),
      onPointerDown: (ptr) => this._handleSeekPointer(ptr),
      onPointerMove: (ptr) => {
        if (ptr.down) this._handleSeekPointer(ptr);
      }
    });

    this.loop = new AnimationLoop((dt, time) => this._render(dt, time));
    this.loop.start();
  }

  _getPlotRect(w, h) {
    return {
      x: 52,
      y: 26,
      w: Math.max(40, w - 70),
      h: Math.max(40, h - 56)
    };
  }

  _handleSeekPointer(ptr) {
    if (!this._samples || !this._samples.length || !this.onSeek) return;
    const rect = this._getPlotRect(this.host.width, this.host.height);
    const p = clamp((ptr.x - rect.x) / rect.w, 0, 1);
    this._targetPlayhead = p;
    this.onSeek(p);
  }

  _rebuildBuckets(width) {
    const plotW = Math.max(120, (width || this.host.width || 600) - 70);
    const buckets = clamp(Math.floor(plotW / 2), 180, 520);
    this._numBuckets = buckets;
    if (this._samples && this._samples.length > 0) {
      const ds = downsampleMinMax(this._samples, buckets);
      this._targetMins = ds.mins;
      this._targetMaxs = ds.maxs;
      this._targetRms = ds.rms;
      if (!this._dispMins || this._dispMins.length !== buckets) {
        this._dispMins = new Float32Array(buckets);
        this._dispMaxs = new Float32Array(buckets);
        this._dispRms = new Float32Array(buckets);
      }
    }
  }

  /**
   * Accepts either full pipelineData from pipeline_controller.js or
   * a stage1 sub-object { samples, sampleRate, duration, peak, dcOffset }.
   */
  update(pipelineData) {
    if (!pipelineData) return;
    const s1 = pipelineData.stage1 || pipelineData.audio || pipelineData;
    const samples = s1.normalizedWaveform || s1.standardized || s1.waveform || s1.samples || s1.signal || null;
    if (!samples || samples.length === 0) return;

    this._samples = samples;
    this._sampleRate = s1.sampleRate || s1.fs || pipelineData.sampleRate || 16000;
    this._duration = s1.durationSec || s1.duration || (samples.length / this._sampleRate);
    this._meta = {
      numSamples: s1.numSamples || samples.length,
      peak: s1.info?.peakAbs ?? s1.peakAfter ?? s1.peak ?? 1.0,
      dcRemoved: s1.info?.dcOffset ?? s1.dcOffset ?? 0,
      label: s1.info?.displayTitle || pipelineData.sampleLabel || ''
    };

    this._rebuildBuckets(this.host.width);
  }

  setLang(lang) {
    this._lang = normalizeLang(lang);
  }

  setPlayhead(progress01, isPlaying = false) {
    this._targetPlayhead = clamp(Number(progress01) || 0, 0, 1);
    this._isPlaying = Boolean(isPlaying);
  }

  setActive(visible) {
    this.loop.setActive(visible);
    if (visible) this.host.resize();
  }

  destroy() {
    this.loop.destroy();
    this.host.destroy();
  }

  _render(dt, time) {
    if (!this.host.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.host;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (!this._samples || !this._targetMaxs) {
      drawEmptyState(
        ctx, w, h,
        isEn
          ? 'Select or upload an audio sample to view waveform'
          : 'برای مشاهده شکل‌موج، یک نمونه صوتی انتخاب یا بارگذاری کنید',
        theme
      );
      return;
    }

    // Smooth 60 FPS envelope morphing & playhead glide
    this._dispMins = lerpArray(this._dispMins, this._targetMins, 15, dt);
    this._dispMaxs = lerpArray(this._dispMaxs, this._targetMaxs, 15, dt);
    this._dispRms = lerpArray(this._dispRms, this._targetRms, 15, dt);
    this._dispPlayhead = this._isPlaying
      ? expLerp(this._dispPlayhead, this._targetPlayhead, 28, dt)
      : expLerp(this._dispPlayhead, this._targetPlayhead, 16, dt);

    const rect = this._getPlotRect(w, h);
    const midY = rect.y + rect.h / 2;
    const halfH = (rect.h * 0.45);

    // Compute instantaneous RMS around playhead for reactive studio aura
    const playIdx = clamp(Math.floor(this._dispPlayhead * (this._numBuckets - 1)), 0, this._numBuckets - 1);
    const instRms = this._isPlaying ? (this._dispRms[playIdx] || 0) : 0.08 + 0.04 * Math.sin(time * 2.2);
    this._energyGlow = expLerp(this._energyGlow, instRms, 12, dt);

    fillStudioBackground(ctx, w, h, theme);

    // Subtle ambient studio glow centered behind waveform
    const auraGrad = ctx.createRadialGradient(
      rect.x + rect.w * (this._isPlaying ? this._dispPlayhead : 0.5),
      midY,
      10,
      rect.x + rect.w * (this._isPlaying ? this._dispPlayhead : 0.5),
      midY,
      rect.w * 0.48
    );
    const auraAlpha = 0.05 + this._energyGlow * 0.16;
    auraGrad.addColorStop(0, `rgba(56, 189, 248, ${auraAlpha.toFixed(3)})`);
    auraGrad.addColorStop(0.6, `rgba(52, 211, 153, ${(auraAlpha * 0.35).toFixed(3)})`);
    auraGrad.addColorStop(1, 'rgba(11, 16, 27, 0)');
    ctx.fillStyle = auraGrad;
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);

    // Grid & center zero line
    drawGrid(ctx, rect, 5, 4, theme);
    ctx.save();
    ctx.strokeStyle = theme.gridStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(rect.x, Math.round(midY) + 0.5);
    ctx.lineTo(rect.x + rect.w, Math.round(midY) + 0.5);
    ctx.stroke();
    ctx.restore();

    // Axes labels
    const xTicks = [];
    for (let i = 0; i <= 5; i++) {
      const f = i / 5;
      xTicks.push({ pos: f, label: `${(f * this._duration).toFixed(2)}s` });
    }
    const yTicks = [
      { pos: 0.0, label: '-1.0' },
      { pos: 0.25, label: '-0.5' },
      { pos: 0.5, label: '0.0' },
      { pos: 0.75, label: '+0.5' },
      { pos: 1.0, label: '+1.0' }
    ];
    drawAxes(ctx, rect, xTicks, yTicks, theme);

    // Draw smooth dual-layer peak + RMS waveform ribbon
    const n = this._numBuckets;
    const playX = rect.x + this._dispPlayhead * rect.w;

    const drawRibbon = (isPlayedPass) => {
      ctx.save();
      ctx.beginPath();
      if (isPlayedPass) {
        ctx.rect(rect.x, rect.y, Math.max(0, playX - rect.x), rect.h);
      } else {
        ctx.rect(playX, rect.y, Math.max(0, rect.x + rect.w - playX), rect.h);
      }
      ctx.clip();

      // 1. Peak envelope fill
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = rect.x + (i / (n - 1)) * rect.w;
        const breathe = this._isPlaying ? 1 : (1 + 0.015 * Math.sin(time * 2.5 + i * 0.04));
        const py = midY - clamp(this._dispMaxs[i] * breathe, -1, 1) * halfH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = n - 1; i >= 0; i--) {
        const px = rect.x + (i / (n - 1)) * rect.w;
        const breathe = this._isPlaying ? 1 : (1 + 0.015 * Math.sin(time * 2.5 + i * 0.04));
        const py = midY - clamp(this._dispMins[i] * breathe, -1, 1) * halfH;
        ctx.lineTo(px, py);
      }
      ctx.closePath();

      const fillGrad = ctx.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
      if (isPlayedPass) {
        fillGrad.addColorStop(0, 'rgba(52, 211, 153, 0.34)');
        fillGrad.addColorStop(0.5, 'rgba(56, 189, 248, 0.42)');
        fillGrad.addColorStop(1, 'rgba(52, 211, 153, 0.34)');
      } else {
        fillGrad.addColorStop(0, 'rgba(56, 189, 248, 0.22)');
        fillGrad.addColorStop(0.5, 'rgba(56, 189, 248, 0.14)');
        fillGrad.addColorStop(1, 'rgba(56, 189, 248, 0.22)');
      }
      ctx.fillStyle = fillGrad;
      ctx.fill();

      // Peak outline stroke
      ctx.strokeStyle = isPlayedPass ? theme.emerald : theme.cyan;
      ctx.lineWidth = isPlayedPass ? 1.5 : 1.25;
      ctx.stroke();

      // 2. Inner RMS luminous core
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = rect.x + (i / (n - 1)) * rect.w;
        const py = midY - clamp(this._dispRms[i], 0, 1) * halfH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = n - 1; i >= 0; i--) {
        const px = rect.x + (i / (n - 1)) * rect.w;
        const py = midY + clamp(this._dispRms[i], 0, 1) * halfH;
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fillStyle = isPlayedPass
        ? 'rgba(52, 211, 153, 0.50)'
        : 'rgba(56, 189, 248, 0.36)';
      ctx.fill();

      ctx.restore();
    };

    drawRibbon(false);
    if (this._dispPlayhead > 0.001) {
      drawRibbon(true);
    }

    // Playhead glowing line & active energy dot
    if (this._isPlaying || this._dispPlayhead > 0.001) {
      ctx.save();
      const beamGrad = ctx.createLinearGradient(playX - 18, 0, playX + 4, 0);
      beamGrad.addColorStop(0, 'rgba(52, 211, 153, 0)');
      beamGrad.addColorStop(1, 'rgba(52, 211, 153, 0.16)');
      ctx.fillStyle = beamGrad;
      ctx.fillRect(Math.max(rect.x, playX - 18), rect.y, Math.min(18, playX - rect.x), rect.h);

      ctx.strokeStyle = theme.emerald;
      ctx.lineWidth = 2;
      ctx.shadowColor = theme.emeraldGlow;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(playX, rect.y);
      ctx.lineTo(playX, rect.y + rect.h);
      ctx.stroke();

      // Instantaneous dot on waveform
      const sampleIdx = clamp(Math.floor(this._dispPlayhead * (this._samples.length - 1)), 0, this._samples.length - 1);
      const amp = this._samples[sampleIdx] || 0;
      const dotY = midY - clamp(amp, -1, 1) * halfH;
      ctx.beginPath();
      ctx.arc(playX, dotY, 4.5 + this._energyGlow * 2.5, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.strokeStyle = theme.emerald;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    // Top-right clean metadata pill
    const metaText = `${(this._sampleRate / 1000).toFixed(0)} kHz  ·  Mono  ·  ${formatNum(this._duration, 2)} s  ·  ${this._samples.length.toLocaleString('en-US')} samples`;
    drawPill(ctx, rect.x + rect.w - 6, 4, metaText, {
      align: 'right',
      font: `500 10.5px ${theme.fontMono}`,
      color: theme.textMuted,
      bg: 'rgba(18, 26, 43, 0.85)',
      border: theme.border,
      height: 19,
      theme
    });

    // Hover crosshair & crisp numeric tooltip
    const insidePlot = pointer.inside &&
      pointer.x >= rect.x && pointer.x <= rect.x + rect.w &&
      pointer.y >= rect.y && pointer.y <= rect.y + rect.h;

    if (insidePlot) {
      const frac = clamp((pointer.x - rect.x) / rect.w, 0, 1);
      const sIdx = clamp(Math.floor(frac * (this._samples.length - 1)), 0, this._samples.length - 1);
      const bIdx = clamp(Math.floor(frac * (n - 1)), 0, n - 1);
      const tSec = frac * this._duration;
      const amp = this._samples[sIdx] || 0;
      const rmsVal = this._targetRms[bIdx] || 1e-6;
      const rmsDb = 20 * Math.log10(Math.max(rmsVal, 1e-6));

      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.35)';
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pointer.x, rect.y);
      ctx.lineTo(pointer.x, rect.y + rect.h);
      ctx.stroke();
      ctx.setLineDash([]);

      const dotY = midY - clamp(amp, -1, 1) * halfH;
      ctx.beginPath();
      ctx.arc(pointer.x, dotY, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = theme.cyan;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();

      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn ? `Sample #${sIdx.toLocaleString('en-US')}` : `نمونه ${ltr('#' + sIdx.toLocaleString('en-US'))}`,
        [
          { label: isEn ? 'Time' : 'زمان', value: `${formatNum(tSec, 3)} s`, color: theme.cyan },
          { label: isEn ? 'Amplitude x[n]' : 'دامنه x[n]', value: `${amp >= 0 ? '+' : ''}${formatNum(amp, 4)}`, color: theme.emerald },
          { label: isEn ? 'Local RMS' : 'انرژی محلی', value: `${formatNum(rmsDb, 1)} dB`, color: theme.amber }
        ],
        theme
      );
    }
  }
}
