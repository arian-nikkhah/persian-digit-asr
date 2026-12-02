/**
 * stage3_vad.js
 * Stage 3: Dominant-Island Adaptive Energy + ZCR Voice Activity Detection (VAD) Visualizer (60 FPS).
 * Renders dual-band synchronized waveform + dominant-island speech bracket,
 * short-time energy (dB) curve, dashed adaptive threshold line, and ZCR unvoiced consonant markers.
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
  drawEmptyState,
  drawRoundedRect
} from './canvas_utils.js';

export class Stage3VadViz {
  constructor(options = {}) {
    const canvasTarget = options instanceof HTMLElement || typeof options === 'string'
      ? options
      : (options.canvas || options.el || '#canvas-stage3-vad');

    this.onSeek = typeof options === 'object' ? (options.onSeek || null) : null;
    this.theme = getTheme();
    this._lang = normalizeLang(
      (typeof options === 'object' && options.lang) ||
      (typeof document !== 'undefined' ? document.documentElement?.lang : 'fa')
    );

    this._samples = null;
    this._sampleRate = 16000;
    this._duration = 0;

    // Downsampled waveform
    this._numBuckets = 300;
    this._targetMins = null;
    this._targetMaxs = null;
    this._dispMins = null;
    this._dispMaxs = null;

    // VAD frame data
    this._targetEnergyDb = null;
    this._dispEnergyDb = null;
    this._zcr = null;
    this._activeMask = null;
    this._zcrExtendedMask = null;
    this._zcrThresh = 0.18;

    // Smoothly interpolated VAD parameters
    this._targetThreshDb = -20;
    this._dispThreshDb = -20;
    this._targetStartFrac = 0.15;
    this._targetEndFrac = 0.85;
    this._dispStartFrac = 0.15;
    this._dispEndFrac = 0.85;
    this._trimmedDuration = 0;
    this._hangoverFrames = 6;
    this._activeFramesCount = 0;

    // Playhead
    this._targetPlayhead = 0;
    this._dispPlayhead = 0;
    this._isPlaying = false;

    this.host = new CanvasHost(canvasTarget, {
      onResize: (w) => this._rebuildBuckets(w),
      onPointerDown: (ptr) => this._handleSeek(ptr),
      onPointerMove: (ptr) => {
        if (ptr.down) this._handleSeek(ptr);
      }
    });

    this.loop = new AnimationLoop((dt, time) => this._render(dt, time));
    this.loop.start();
  }

  _getLayout(w, h) {
    const padL = 54;
    const padR = 18;
    const padT = 28;
    const padB = 26;
    const gap = 16;
    const availW = Math.max(60, w - padL - padR);
    const availH = Math.max(80, h - padT - padB - gap);
    const waveH = Math.round(availH * 0.52);
    const energyH = Math.max(40, availH - waveH);
    return {
      waveRect: { x: padL, y: padT, w: availW, h: waveH },
      energyRect: { x: padL, y: padT + waveH + gap, w: availW, h: energyH }
    };
  }

  _handleSeek(ptr) {
    if (!this._samples || !this._samples.length || !this.onSeek) return;
    const { waveRect } = this._getLayout(this.host.width, this.host.height);
    const p = clamp((ptr.x - waveRect.x) / waveRect.w, 0, 1);
    this._targetPlayhead = p;
    this.onSeek(p);
  }

  _rebuildBuckets(width) {
    const plotW = Math.max(120, (width || this.host.width || 600) - 72);
    const buckets = clamp(Math.floor(plotW / 2), 180, 480);
    this._numBuckets = buckets;
    if (this._samples && this._samples.length > 0) {
      const ds = downsampleMinMax(this._samples, buckets);
      this._targetMins = ds.mins;
      this._targetMaxs = ds.maxs;
      if (!this._dispMins || this._dispMins.length !== buckets) {
        this._dispMins = new Float32Array(buckets);
        this._dispMaxs = new Float32Array(buckets);
      }
    }
  }

  update(pipelineData) {
    if (!pipelineData) return;
    const s3 = pipelineData.stage3 || pipelineData.vad || pipelineData;
    const s2 = pipelineData.stage2 || {};
    const s1 = pipelineData.stage1 || {};
    const params = pipelineData.params || {};

    const samples = s3.inputWaveform || s3.inputSignal || s2.preVadWaveform || s2.denoisedWaveform || s1.normalizedWaveform || s1.waveform || null;
    if (!samples || !samples.length) return;

    this._samples = samples;
    this._sampleRate = s3.sampleRate || pipelineData.sampleRate || 16000;
    this._duration = samples.length / this._sampleRate;
    this._rebuildBuckets(this.host.width);

    const energy = s3.frameDb || s3.energyDb || s3.frameEnergyDb || null;
    if (energy && energy.length > 0) {
      const copy = new Float32Array(energy.length);
      for (let i = 0; i < energy.length; i++) {
        copy[i] = Number.isFinite(energy[i]) ? clamp(energy[i], -65, 5) : -60;
      }
      this._targetEnergyDb = copy;
    }

    this._zcr = s3.frameZcr || s3.zcr || null;
    this._activeMask = s3.activeMask || s3.speechMask || null;
    this._zcrExtendedMask = s3.zcrExtendedMask || null;
    this._zcrThresh = params.zcrThresh ?? s3.zcrThresh ?? 0.18;

    const thresh = s3.effThreshDb ?? s3.adaptiveThreshDb ?? s3.thresholdDb ?? s3.threshDb;
    if (Number.isFinite(thresh)) {
      this._targetThreshDb = clamp(thresh, -60, 0);
    }

    const startSample = s3.startSample ?? 0;
    const endSample = s3.endSample ?? samples.length;
    const n = Math.max(1, samples.length);
    this._targetStartFrac = clamp(startSample / n, 0, 1);
    this._targetEndFrac = clamp(endSample / n, this._targetStartFrac, 1);
    this._trimmedDuration = s3.info?.trimmedDurationSec ?? Math.max(0, (endSample - startSample) / this._sampleRate);
    this._hangoverFrames = params.hangoverFrames ?? s3.hangoverFrames ?? 6;

    if (this._activeMask) {
      let c = 0;
      for (let i = 0; i < this._activeMask.length; i++) if (this._activeMask[i]) c++;
      this._activeFramesCount = c;
    } else {
      this._activeFramesCount = Math.round(this._trimmedDuration * 100);
    }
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
          ? 'Select an audio sample to view Voice Activity Detection (VAD)'
          : 'برای مشاهده تشخیص بازه گفتار (VAD)، یک نمونه صوتی انتخاب کنید',
        theme
      );
      return;
    }

    // 60 FPS smooth interpolation
    this._dispMins = lerpArray(this._dispMins, this._targetMins, 15, dt);
    this._dispMaxs = lerpArray(this._dispMaxs, this._targetMaxs, 15, dt);
    if (this._targetEnergyDb) {
      this._dispEnergyDb = lerpArray(this._dispEnergyDb, this._targetEnergyDb, 16, dt);
    }
    this._dispThreshDb = expLerp(this._dispThreshDb, this._targetThreshDb, 16, dt);
    this._dispStartFrac = expLerp(this._dispStartFrac, this._targetStartFrac, 15, dt);
    this._dispEndFrac = expLerp(this._dispEndFrac, this._targetEndFrac, 15, dt);
    this._dispPlayhead = expLerp(this._dispPlayhead, this._targetPlayhead, this._isPlaying ? 26 : 16, dt);

    fillStudioBackground(ctx, w, h, theme);
    const { waveRect, energyRect } = this._getLayout(w, h);

    const startX = waveRect.x + this._dispStartFrac * waveRect.w;
    const endX = waveRect.x + this._dispEndFrac * waveRect.w;
    const islandW = Math.max(2, endX - startX);

    /* ---- 1. TOP BAND: WAVEFORM + DOMINANT SPEECH ISLAND BRACKET ---- */
    drawGrid(ctx, waveRect, 5, 2, theme);

    // Subtle shaded active speech column spanning both bands
    const pulse = 0.5 + 0.5 * Math.sin(time * 2.6);
    const islandGrad = ctx.createLinearGradient(0, waveRect.y, 0, energyRect.y + energyRect.h);
    islandGrad.addColorStop(0, `rgba(52, 211, 153, ${(0.11 + pulse * 0.03).toFixed(3)})`);
    islandGrad.addColorStop(1, 'rgba(52, 211, 153, 0.05)');
    ctx.fillStyle = islandGrad;
    ctx.fillRect(startX, waveRect.y, islandW, (energyRect.y + energyRect.h) - waveRect.y);

    // Center axis in waveform band
    const midY = waveRect.y + waveRect.h / 2;
    const halfH = waveRect.h * 0.44;
    ctx.strokeStyle = theme.gridStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(waveRect.x, Math.round(midY) + 0.5);
    ctx.lineTo(waveRect.x + waveRect.w, Math.round(midY) + 0.5);
    ctx.stroke();

    // Waveform drawing: dimmed outside island, luminous emerald-cyan inside island
    const n = this._numBuckets;
    const drawWaveSlice = (clipX, clipW, fillCol, strokeCol) => {
      if (clipW <= 0.5) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(clipX, waveRect.y, clipW, waveRect.h);
      ctx.clip();

      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = waveRect.x + (i / (n - 1)) * waveRect.w;
        const py = midY - clamp(this._dispMaxs[i], -1, 1) * halfH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = n - 1; i >= 0; i--) {
        const px = waveRect.x + (i / (n - 1)) * waveRect.w;
        const py = midY - clamp(this._dispMins[i], -1, 1) * halfH;
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();
    };

    // Left silence
    drawWaveSlice(waveRect.x, startX - waveRect.x, 'rgba(100, 116, 139, 0.18)', 'rgba(148, 163, 184, 0.35)');
    // Right silence
    drawWaveSlice(endX, (waveRect.x + waveRect.w) - endX, 'rgba(100, 116, 139, 0.18)', 'rgba(148, 163, 184, 0.35)');
    // Active dominant speech island
    drawWaveSlice(startX, islandW, 'rgba(52, 211, 153, 0.28)', theme.emerald);

    // Dominant-island glowing vertical bracket bars
    ctx.save();
    ctx.strokeStyle = theme.emerald;
    ctx.lineWidth = 2;
    ctx.shadowColor = theme.emeraldGlow;
    ctx.shadowBlur = 10;

    // Left bracket [
    const brkW = 7;
    ctx.beginPath();
    ctx.moveTo(startX + brkW, waveRect.y + 1);
    ctx.lineTo(startX, waveRect.y + 1);
    ctx.lineTo(startX, energyRect.y + energyRect.h - 1);
    ctx.lineTo(startX + brkW, energyRect.y + energyRect.h - 1);
    ctx.stroke();

    // Right bracket ]
    ctx.beginPath();
    ctx.moveTo(endX - brkW, waveRect.y + 1);
    ctx.lineTo(endX, waveRect.y + 1);
    ctx.lineTo(endX, energyRect.y + energyRect.h - 1);
    ctx.lineTo(endX - brkW, energyRect.y + energyRect.h - 1);
    ctx.stroke();
    ctx.restore();

    // Top-right ZCR legend pill (placed first so Active Speech pill can never collide with it)
    const zcrPill = drawPill(
      ctx,
      waveRect.x + waveRect.w - 4,
      4,
      isEn ? '◆ Unvoiced Consonant (ZCR)' : `◆ همخوان بی‌واک (${ltr('ZCR')})`,
      {
        align: 'right',
        font: `500 10px ${theme.fontUi}`,
        color: theme.violet,
        bg: 'rgba(18, 26, 43, 0.85)',
        border: 'rgba(167, 139, 250, 0.30)',
        height: 20,
        padX: 8,
        theme
      }
    );

    // Top-of-island clean speech duration pill, strictly clamped clear of zcrPill
    const speechPct = Math.round((this._dispEndFrac - this._dispStartFrac) * 100);
    const speechLabel = isEn
      ? `Active Speech: ${formatNum(this._trimmedDuration, 2)} s (${speechPct}%)`
      : `بازه گفتار فعال: ${ltr(formatNum(this._trimmedDuration, 2) + ' s')} (${ltr(speechPct + '%')})`;
    ctx.save();
    ctx.font = `600 10.5px ${theme.fontUi}`;
    const speechPillW = ctx.measureText(speechLabel).width + 18;
    ctx.restore();
    const minCx = waveRect.x + 4 + speechPillW / 2;
    const maxCx = Math.max(minCx, zcrPill.x - 8 - speechPillW / 2);
    const islandCenterX = clamp((startX + endX) / 2, minCx, maxCx);

    drawPill(
      ctx,
      islandCenterX,
      4,
      speechLabel,
      {
        align: 'center',
        font: `600 10.5px ${theme.fontUi}`,
        color: theme.emerald,
        bg: 'rgba(16, 185, 129, 0.14)',
        border: 'rgba(52, 211, 153, 0.42)',
        height: 20,
        theme
      }
    );

    // Y labels for waveform band
    drawAxes(ctx, waveRect, [], [
      { pos: 0.05, label: '-1' },
      { pos: 0.5, label: '0' },
      { pos: 0.95, label: '+1' }
    ], theme);

    /* ---- 2. BOTTOM BAND: SHORT-TIME ENERGY (dB) + ADAPTIVE THRESHOLD + ZCR ---- */
    drawGrid(ctx, energyRect, 5, 3, theme);

    const dbMin = -60;
    const dbMax = 0;
    const dbToY = (db) => energyRect.y + (1 - (clamp(db, dbMin, dbMax) - dbMin) / (dbMax - dbMin)) * energyRect.h;

    if (this._dispEnergyDb && this._dispEnergyDb.length > 1) {
      const m = this._dispEnergyDb.length;

      // Energy curve fill
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(energyRect.x, energyRect.y + energyRect.h);
      for (let i = 0; i < m; i++) {
        const px = energyRect.x + (i / (m - 1)) * energyRect.w;
        const py = dbToY(this._dispEnergyDb[i]);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(energyRect.x + energyRect.w, energyRect.y + energyRect.h);
      ctx.closePath();
      const eGrad = ctx.createLinearGradient(0, energyRect.y, 0, energyRect.y + energyRect.h);
      eGrad.addColorStop(0, 'rgba(56, 189, 248, 0.28)');
      eGrad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');
      ctx.fillStyle = eGrad;
      ctx.fill();

      // Energy curve line
      ctx.beginPath();
      for (let i = 0; i < m; i++) {
        const px = energyRect.x + (i / (m - 1)) * energyRect.w;
        const py = dbToY(this._dispEnergyDb[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = theme.cyan;
      ctx.lineWidth = 1.9;
      ctx.stroke();

      // Subtle ZCR unvoiced consonant markers (violet diamonds; brighter for ZCR-extended edges)
      if (this._zcr && this._zcr.length === m) {
        const markerY = energyRect.y + 8;
        for (let i = 0; i < m; i++) {
          const isExtended = Boolean(this._zcrExtendedMask && this._zcrExtendedMask[i]);
          if (isExtended || this._zcr[i] >= this._zcrThresh) {
            const px = energyRect.x + (i / (m - 1)) * energyRect.w;
            const intensity = clamp((this._zcr[i] - this._zcrThresh) / 0.25, 0.35, 1);
            if (isExtended) {
              ctx.fillStyle = 'rgba(167, 139, 250, 0.22)';
              ctx.fillRect(px - 1.5, energyRect.y, 3, energyRect.h);
            }
            ctx.fillStyle = isExtended
              ? theme.violet
              : `rgba(167, 139, 250, ${(0.40 + intensity * 0.45).toFixed(2)})`;
            const sz = isExtended ? 4.0 : 3.0;
            ctx.beginPath();
            ctx.moveTo(px, markerY - sz);
            ctx.lineTo(px + sz * 0.85, markerY);
            ctx.lineTo(px, markerY + sz);
            ctx.lineTo(px - sz * 0.85, markerY);
            ctx.closePath();
            ctx.fill();
          }
        }
      }

      // Dashed adaptive energy threshold line
      const thY = dbToY(this._dispThreshDb);
      ctx.strokeStyle = theme.amber;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 4]);
      ctx.shadowColor = theme.amberGlow;
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.moveTo(energyRect.x, thY);
      ctx.lineTo(energyRect.x + energyRect.w, thY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.shadowBlur = 0;

      // Crisp threshold pill on right inside energy band
      drawPill(
        ctx,
        energyRect.x + energyRect.w - 6,
        clamp(thY - 10, energyRect.y + 4, energyRect.y + energyRect.h - 22),
        isEn
          ? `Threshold: ${formatNum(this._dispThreshDb, 1)} dB`
          : `آستانه: ${ltr(formatNum(this._dispThreshDb, 1) + ' dB')}`,
        {
          align: 'right',
          font: `600 10px ${theme.fontMono}`,
          color: theme.amber,
          bg: 'rgba(11, 16, 27, 0.90)',
          border: 'rgba(245, 158, 11, 0.45)',
          height: 19,
          padX: 7,
          theme
        }
      );
      ctx.restore();
    }

    // Bottom time axis & energy dB Y axis
    const xTicks = [];
    for (let i = 0; i <= 5; i++) {
      const f = i / 5;
      xTicks.push({ pos: f, label: `${(f * this._duration).toFixed(2)}s` });
    }
    drawAxes(ctx, energyRect, xTicks, [
      { pos: 0, label: '-60 dB' },
      { pos: 0.5, label: '-30 dB' },
      { pos: 1.0, label: '0 dB' }
    ], theme);

    // Playhead across both bands
    if (this._isPlaying || this._dispPlayhead > 0.001) {
      const playX = waveRect.x + this._dispPlayhead * waveRect.w;
      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.85)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(playX, waveRect.y);
      ctx.lineTo(playX, energyRect.y + energyRect.h);
      ctx.stroke();
      ctx.restore();
    }

    // Interactive hover tooltip across both bands
    const inside = pointer.inside &&
      pointer.x >= waveRect.x && pointer.x <= waveRect.x + waveRect.w &&
      pointer.y >= waveRect.y && pointer.y <= energyRect.y + energyRect.h;

    if (inside && this._dispEnergyDb && this._dispEnergyDb.length > 0) {
      const frac = clamp((pointer.x - waveRect.x) / waveRect.w, 0, 1);
      const tSec = frac * this._duration;
      const fIdx = clamp(Math.round(frac * (this._dispEnergyDb.length - 1)), 0, this._dispEnergyDb.length - 1);
      const eDb = this._dispEnergyDb[fIdx];
      const zcrVal = this._zcr ? this._zcr[fIdx] : 0;
      const isSpeech = frac >= this._dispStartFrac && frac <= this._dispEndFrac;

      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.30)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pointer.x, waveRect.y);
      ctx.lineTo(pointer.x, energyRect.y + energyRect.h);
      ctx.stroke();
      ctx.setLineDash([]);

      const ey = dbToY(eDb);
      ctx.beginPath();
      ctx.arc(pointer.x, ey, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = theme.cyan;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();

      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn ? `Frame #${fIdx + 1} · ${formatNum(tSec, 3)} s` : `فریم ${ltr('#' + (fIdx + 1))} · ${ltr(formatNum(tSec, 3) + ' s')}`,
        [
          {
            label: isEn ? 'Status' : 'وضعیت',
            value: isSpeech ? (isEn ? 'Active Speech' : 'گفتار فعال') : (isEn ? 'Silence / Noise' : 'سکوت / نویز'),
            color: isSpeech ? theme.emerald : theme.textMuted
          },
          { label: isEn ? 'Frame Energy' : 'انرژی فریم', value: `${formatNum(eDb, 1)} dB`, color: theme.cyan },
          { label: isEn ? 'Adaptive Thresh' : 'آستانه تطبیقی', value: `${formatNum(this._dispThreshDb, 1)} dB`, color: theme.amber },
          { label: isEn ? 'Zero-Crossing (ZCR)' : 'عبور از صفر (ZCR)', value: formatNum(zcrVal, 3), color: theme.violet }
        ],
        theme
      );
    }
  }
}
