/**
 * stage4_mfcc.js
 * Stage 4: Interactive Frame Scrubber + 26-Filter Mel Filterbank (120–7200 Hz)
 * + [39, T] CMVN MFCC / Delta / Delta-Delta Heatmap Visualizer (60 FPS).
 */

import {
  CanvasHost,
  AnimationLoop,
  getTheme,
  clamp,
  expLerp,
  lerpArray,
  downsampleMinMax,
  melFilterColor,
  HEATMAP_LUT,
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

function hzToMel(hz) {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel) {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/**
 * Fallback triangular Mel filterbank centers & weights if not explicitly supplied.
 */
function buildDefaultMelMeta(numFilters = 26, lowHz = 120, highHz = 7200, fs = 16000, nfft = 512) {
  const lowMel = hzToMel(lowHz);
  const highMel = hzToMel(highHz);
  const edgesHz = new Float32Array(numFilters + 2);
  for (let i = 0; i < numFilters + 2; i++) {
    const m = lowMel + (i / (numFilters + 1)) * (highMel - lowMel);
    edgesHz[i] = melToHz(m);
  }
  const numBins = Math.floor(nfft / 2) + 1;
  const freqs = new Float32Array(numBins);
  for (let k = 0; k < numBins; k++) {
    freqs[k] = (k * fs) / nfft;
  }
  const filters = [];
  for (let m = 0; m < numFilters; m++) {
    const fLeft = edgesHz[m];
    const fCenter = edgesHz[m + 1];
    const fRight = edgesHz[m + 2];
    const weights = new Float32Array(numBins);
    for (let k = 0; k < numBins; k++) {
      const f = freqs[k];
      if (f >= fLeft && f <= fCenter && fCenter > fLeft) {
        weights[k] = (f - fLeft) / (fCenter - fLeft);
      } else if (f > fCenter && f <= fRight && fRight > fCenter) {
        weights[k] = (fRight - f) / (fRight - fCenter);
      }
    }
    filters.push({ fLeft, fCenter, fRight, weights });
  }
  return { freqs, filters, edgesHz };
}

export class Stage4MfccViz {
  constructor(options = {}) {
    const scrubEl = options.scrubberCanvas || options.windowCanvas || '#canvas-stage4-window';
    const melEl = options.melCanvas || '#canvas-stage4-mel';
    const heatEl = options.heatmapCanvas || options.mfccCanvas || '#canvas-stage4-mfcc';

    this.onFrameSelect = options.onFrameSelect || null;
    this.theme = getTheme();
    this._lang = normalizeLang(
      options.lang || (typeof document !== 'undefined' ? document.documentElement?.lang : 'fa')
    );

    this._sampleRate = 16000;
    this._nyquist = 8000;
    this._nfft = 512;
    this._frameMs = 25;
    this._hopMs = 10;
    this._lowHz = 120;
    this._highHz = 7200;

    // Audio trimmed waveform & VAD offsets for playhead mapping
    this._trimmedSignal = null;
    this._trimmedDuration = 0;
    this._vadStartFrac = 0;
    this._vadEndFrac = 1;
    this._waveBuckets = 280;
    this._targetWaveMins = null;
    this._targetWaveMaxs = null;
    this._dispWaveMins = null;
    this._dispWaveMaxs = null;

    // Frame-level DSP data
    this._numFrames = 0;
    this._framePowerSpecs = null; // Array[T] of Float32Array(numBins) or Float32Array flat
    this._melEnergies = null;     // Array[T] of Float32Array(26) or [26][T]
    this._melMeta = buildDefaultMelMeta(26, 120, 7200, 16000, 512);
    this._features = null;        // [39][T] CMVN features
    this._specGlobalMaxDb = 0;
    this._specGlobalMinDb = -70;
    this._melMinVal = -12;
    this._melMaxVal = 4;

    // Offscreen pre-rendered heatmap bitmap for instant 60 FPS blitting
    this._heatmapOffscreen = null;

    // Smoothly interpolated active frame & curves
    this._targetFrame = 0;
    this._dispFrame = 0;
    this._dispFrameSpecDb = null;
    this._dispMelActivations = new Float32Array(26);
    this._isPlaying = false;
    this._userScrubbing = false;

    this.scrubberHost = new CanvasHost(scrubEl, {
      onResize: (w) => this._rebuildWaveBuckets(w),
      onPointerDown: (ptr) => this._scrubFromScrubber(ptr, true),
      onPointerMove: (ptr) => {
        if (ptr.inside) this._scrubFromScrubber(ptr, ptr.down);
      },
      onPointerUp: () => { this._userScrubbing = false; }
    });

    this.melHost = new CanvasHost(melEl);

    this.heatHost = new CanvasHost(heatEl, {
      onPointerDown: (ptr) => this._scrubFromHeatmap(ptr, true),
      onPointerMove: (ptr) => {
        if (ptr.inside && (ptr.down || !this._isPlaying)) {
          this._scrubFromHeatmap(ptr, ptr.down);
        }
      },
      onPointerUp: () => { this._userScrubbing = false; }
    });

    this.loop = new AnimationLoop((dt, time) => this._render(dt, time));
    this.loop.start();
  }

  _getScrubberRect(w, h) {
    return { x: 52, y: 22, w: Math.max(40, w - 70), h: Math.max(30, h - 42) };
  }

  _getMelRect(w, h) {
    return { x: 52, y: 28, w: Math.max(40, w - 70), h: Math.max(40, h - 58) };
  }

  _getHeatRect(w, h) {
    return { x: 64, y: 26, w: Math.max(40, w - 102), h: Math.max(50, h - 54) };
  }

  _scrubFromScrubber(ptr, dragging) {
    if (this._numFrames <= 0) return;
    const rect = this._getScrubberRect(this.scrubberHost.width, this.scrubberHost.height);
    if (ptr.x < rect.x || ptr.x > rect.x + rect.w) return;
    if (dragging) this._userScrubbing = true;
    const frac = clamp((ptr.x - rect.x) / rect.w, 0, 1);
    const frame = clamp(Math.round(frac * (this._numFrames - 1)), 0, this._numFrames - 1);
    this.setFrame(frame, true);
  }

  _scrubFromHeatmap(ptr, dragging) {
    if (this._numFrames <= 0) return;
    const rect = this._getHeatRect(this.heatHost.width, this.heatHost.height);
    if (ptr.x < rect.x || ptr.x > rect.x + rect.w || ptr.y < rect.y || ptr.y > rect.y + rect.h) return;
    if (dragging) this._userScrubbing = true;
    const frac = clamp((ptr.x - rect.x) / rect.w, 0, 1);
    const frame = clamp(Math.round(frac * (this._numFrames - 1)), 0, this._numFrames - 1);
    this.setFrame(frame, true);
  }

  _rebuildWaveBuckets(width) {
    const plotW = Math.max(120, (width || this.scrubberHost.width || 600) - 70);
    const buckets = clamp(Math.floor(plotW / 2), 160, 440);
    this._waveBuckets = buckets;
    if (this._trimmedSignal && this._trimmedSignal.length > 0) {
      const ds = downsampleMinMax(this._trimmedSignal, buckets);
      this._targetWaveMins = ds.mins;
      this._targetWaveMaxs = ds.maxs;
      if (!this._dispWaveMins || this._dispWaveMins.length !== buckets) {
        this._dispWaveMins = new Float32Array(buckets);
        this._dispWaveMaxs = new Float32Array(buckets);
      }
    }
  }

  _buildHeatmapOffscreen() {
    if (!this._features || this._features.length === 0 || this._numFrames <= 0) {
      this._heatmapOffscreen = null;
      return;
    }
    const rows = this._features.length; // 39
    const cols = this._numFrames;
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    const img = octx.createImageData(cols, rows);
    const data = img.data;

    for (let r = 0; r < rows; r++) {
      const rowArr = this._features[r];
      for (let c = 0; c < cols; c++) {
        const val = rowArr ? rowArr[c] : 0;
        // Map standardized CMVN [-2.6, +2.6] -> [0, 255]
        const norm = clamp((val + 2.6) / 5.2, 0, 1);
        const lutIdx = Math.round(norm * 255) * 4;
        const pIdx = (r * cols + c) * 4;
        data[pIdx + 0] = HEATMAP_LUT[lutIdx + 0];
        data[pIdx + 1] = HEATMAP_LUT[lutIdx + 1];
        data[pIdx + 2] = HEATMAP_LUT[lutIdx + 2];
        data[pIdx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    this._heatmapOffscreen = off;
  }

  /**
   * Normalizes [39][T] or [T][39] feature array into [39][T].
   */
  _normalizeFeatureMatrix(raw) {
    if (!raw || !raw.length) return null;
    // Check if [39][T]
    if (raw.length === 39 && raw[0] && raw[0].length !== undefined) {
      return raw;
    }
    // Check if [T][39]
    if (raw[0] && raw[0].length === 39) {
      const T = raw.length;
      const out = Array.from({ length: 39 }, () => new Float32Array(T));
      for (let t = 0; t < T; t++) {
        for (let d = 0; d < 39; d++) out[d][t] = raw[t][d];
      }
      return out;
    }
    return raw;
  }

  update(pipelineData) {
    if (!pipelineData) return;
    const s4 = pipelineData.stage4 || pipelineData.mfcc || pipelineData;
    const s3 = pipelineData.stage3 || pipelineData.vad || {};
    const s1 = pipelineData.stage1 || {};

    this._sampleRate = s4.info?.sampleRate || s4.sampleRate || pipelineData.sampleRate || 16000;
    this._nyquist = this._sampleRate / 2;
    this._nfft = s4.info?.nfft || s4.nfft || 512;
    this._frameMs = s4.info?.frameMs || s4.frameMs || 25;
    this._hopMs = s4.info?.hopMs || s4.hopMs || 10;
    this._lowHz = s4.info?.fminHz || s4.lowFreqHz || 120;
    this._highHz = s4.info?.fmaxHz || s4.highFreqHz || 7200;

    // Trimmed waveform for scrubber strip
    const trimmed = s4.trimmedWaveform || s3.trimmedWaveform || s4.trimmedSignal || s3.trimmedSignal || s1.normalizedWaveform || null;
    if (trimmed && trimmed.length > 0) {
      this._trimmedSignal = trimmed;
      this._trimmedDuration = trimmed.length / this._sampleRate;
      this._rebuildWaveBuckets(this.scrubberHost.width);
    }

    // Track VAD span so playback playhead aligns with trimmed speech
    const fullLen = (s1.normalizedWaveform || s1.waveform || s3.inputWaveform || []).length || 1;
    if (s3.startSample !== undefined && s3.endSample !== undefined) {
      this._vadStartFrac = clamp(s3.startSample / fullLen, 0, 1);
      this._vadEndFrac = clamp(s3.endSample / fullLen, this._vadStartFrac + 0.01, 1);
    } else {
      this._vadStartFrac = 0;
      this._vadEndFrac = 1;
    }

    // Features matrix [39][T]
    const prevT = this._numFrames;
    const rawFeats = s4.features || s4.cmvnFeatures || s4.mfccMatrix || null;
    this._features = this._normalizeFeatureMatrix(rawFeats);
    this._numFrames = s4.numFrames || (this._features && this._features[0] ? this._features[0].length : 0);

    // Mel filterbank geometry (bind exact melBandEdgesHz + melCenterFreqsHz + freqsHz)
    const numFilters = s4.melFilterbank?.length || s4.info?.numMelFilters || 26;
    const defaultMeta = buildDefaultMelMeta(numFilters, this._lowHz, this._highHz, this._sampleRate, this._nfft);
    const freqs = (s4.freqsHz && s4.freqsHz.length > 0) ? s4.freqsHz : defaultMeta.freqs;

    if (s4.melBandEdgesHz && s4.melBandEdgesHz.length >= numFilters + 2) {
      const edges = s4.melBandEdgesHz;
      const centers = s4.melCenterFreqsHz;
      const filters = Array.from({ length: numFilters }, (_, m) => ({
        fLeft: edges[m],
        fCenter: centers && centers.length > m ? centers[m] : edges[m + 1],
        fRight: edges[m + 2],
        weights: s4.melFilterbank ? s4.melFilterbank[m] : defaultMeta.filters[m].weights
      }));
      this._melMeta = { freqs, filters };
    } else if (s4.melFilterbank && s4.melFilterbank.length === numFilters) {
      const filters = s4.melFilterbank.map((weights, m) => ({
        fLeft: defaultMeta.filters[m].fLeft,
        fCenter: defaultMeta.filters[m].fCenter,
        fRight: defaultMeta.filters[m].fRight,
        weights
      }));
      this._melMeta = { freqs, filters };
    } else {
      this._melMeta = defaultMeta;
    }

    // Per-frame FFT dB spectra [T][257] (direct powSpecDb preferred, fallback powSpec)
    this._frameSpecDb = s4.powSpecDb || null;
    this._framePowerSpecs = s4.powSpec || s4.framePowerSpecs || null;

    if (this._frameSpecDb && this._frameSpecDb.length > 0) {
      let gMax = -Infinity;
      let gMin = Infinity;
      for (let t = 0; t < this._frameSpecDb.length; t++) {
        const spec = this._frameSpecDb[t];
        for (let k = 0; k < spec.length; k++) {
          const db = spec[k];
          if (Number.isFinite(db)) {
            if (db > gMax) gMax = db;
            if (db < gMin) gMin = db;
          }
        }
      }
      this._specGlobalMaxDb = Number.isFinite(gMax) ? gMax : 0;
      this._specGlobalMinDb = Number.isFinite(gMin) ? Math.max(gMax - 65, gMin) : -65;
    } else if (this._framePowerSpecs && this._framePowerSpecs.length > 0) {
      let gMax = -Infinity;
      let gMin = Infinity;
      for (let t = 0; t < this._framePowerSpecs.length; t++) {
        const spec = this._framePowerSpecs[t];
        for (let k = 0; k < spec.length; k++) {
          const db = 10 * Math.log10(Math.max(spec[k], 1e-12));
          if (db > gMax) gMax = db;
          if (db < gMin) gMin = db;
        }
      }
      this._specGlobalMaxDb = Number.isFinite(gMax) ? gMax : 0;
      this._specGlobalMinDb = Number.isFinite(gMin) ? Math.max(gMax - 65, gMin) : -65;
    }

    // Per-frame log-Mel energies [T][26]
    const rawMel = s4.logMel || s4.logMelEnergies || s4.melEnergies || null;
    if (rawMel && rawMel.length > 0) {
      const T = this._numFrames || rawMel.length;
      if (rawMel.length === numFilters && rawMel[0] && rawMel[0].length === T && T !== numFilters) {
        this._melEnergies = Array.from({ length: T }, (_, t) => {
          const row = new Float32Array(numFilters);
          for (let m = 0; m < numFilters; m++) row[m] = rawMel[m][t];
          return row;
        });
      } else {
        this._melEnergies = rawMel;
      }

      let mMin = Infinity;
      let mMax = -Infinity;
      for (let t = 0; t < this._melEnergies.length; t++) {
        const arr = this._melEnergies[t];
        for (let m = 0; m < arr.length; m++) {
          const v = arr[m];
          if (Number.isFinite(v)) {
            if (v < mMin) mMin = v;
            if (v > mMax) mMax = v;
          }
        }
      }
      this._melMinVal = Number.isFinite(mMin) ? mMin : -12;
      this._melMaxVal = Number.isFinite(mMax) && mMax > mMin ? mMax : (this._melMinVal + 1);
    } else {
      this._melEnergies = null;
    }

    this._buildHeatmapOffscreen();

    // Default to a lively mid-utterance frame (~35%) on initial load or when T changes significantly
    if (this._numFrames > 0) {
      if (prevT === 0 || this._targetFrame >= this._numFrames) {
        const defFrame = clamp(Math.floor(this._numFrames * 0.35), 0, this._numFrames - 1);
        this._targetFrame = defFrame;
        this._dispFrame = defFrame;
      }
    }
  }

  setLang(lang) {
    this._lang = normalizeLang(lang);
  }

  setFrame(frameIndex, notify = false) {
    if (this._numFrames <= 0) return;
    const clamped = clamp(Math.round(frameIndex), 0, this._numFrames - 1);
    const changed = clamped !== this._targetFrame;
    this._targetFrame = clamped;
    if (notify && changed && this.onFrameSelect) {
      this.onFrameSelect(clamped, this._numFrames);
    }
  }

  setPlayhead(progress01, isPlaying = false) {
    this._isPlaying = Boolean(isPlaying);
    if (!this._isPlaying || this._userScrubbing || this._numFrames <= 0) return;
    // Map global audio progress into the trimmed VAD speech window
    const span = Math.max(0.01, this._vadEndFrac - this._vadStartFrac);
    const localFrac = clamp((progress01 - this._vadStartFrac) / span, 0, 1);
    this._targetFrame = clamp(localFrac * (this._numFrames - 1), 0, this._numFrames - 1);
  }

  setActive(visible) {
    this.loop.setActive(visible);
    if (visible) {
      this.scrubberHost.resize();
      this.melHost.resize();
      this.heatHost.resize();
    }
  }

  destroy() {
    this.loop.destroy();
    this.scrubberHost.destroy();
    this.melHost.destroy();
    this.heatHost.destroy();
  }

  _getFrameSpecDb(frameIdx) {
    const freqs = this._melMeta.freqs;
    const numBins = freqs.length;
    const out = new Float32Array(numBins);

    if (this._frameSpecDb && this._frameSpecDb[frameIdx]) {
      const specDb = this._frameSpecDb[frameIdx];
      for (let k = 0; k < Math.min(numBins, specDb.length); k++) {
        out[k] = Number.isFinite(specDb[k]) ? specDb[k] : this._specGlobalMinDb;
      }
      return out;
    }

    if (this._framePowerSpecs && this._framePowerSpecs[frameIdx]) {
      const spec = this._framePowerSpecs[frameIdx];
      for (let k = 0; k < Math.min(numBins, spec.length); k++) {
        out[k] = 10 * Math.log10(Math.max(spec[k], 1e-12));
      }
      return out;
    }
    return out;
  }

  _getFrameMelNorm(frameIdx) {
    const numF = this._melMeta.filters.length;
    const out = new Float32Array(numF);
    if (this._melEnergies && this._melEnergies[frameIdx]) {
      const arr = this._melEnergies[frameIdx];
      const span = Math.max(1e-6, this._melMaxVal - this._melMinVal);
      for (let m = 0; m < Math.min(numF, arr.length); m++) {
        out[m] = clamp((arr[m] - this._melMinVal) / span, 0.04, 1);
      }
    }
    return out;
  }

  _render(dt, time) {
    if (this._targetWaveMins) {
      this._dispWaveMins = lerpArray(this._dispWaveMins, this._targetWaveMins, 15, dt);
      this._dispWaveMaxs = lerpArray(this._dispWaveMaxs, this._targetWaveMaxs, 15, dt);
    }

    this._dispFrame = expLerp(this._dispFrame, this._targetFrame, 20, dt);
    const activeIdx = this._numFrames > 0
      ? clamp(Math.round(this._dispFrame), 0, this._numFrames - 1)
      : 0;

    if (this._numFrames > 0) {
      const targetSpecDb = this._getFrameSpecDb(activeIdx);
      this._dispFrameSpecDb = lerpArray(this._dispFrameSpecDb, targetSpecDb, 18, dt);

      const targetMel = this._getFrameMelNorm(activeIdx);
      this._dispMelActivations = lerpArray(this._dispMelActivations, targetMel, 18, dt);
    }

    this._renderScrubber(activeIdx, time);
    this._renderMel(activeIdx, time);
    this._renderHeatmap(activeIdx);
  }

  _renderScrubber(activeIdx, time) {
    if (!this.scrubberHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.scrubberHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (!this._trimmedSignal || !this._dispWaveMaxs || this._numFrames <= 0) {
      drawEmptyState(
        ctx, w, h,
        isEn ? 'Frame Scrubber (25 ms Hamming Window)' : 'نوار انتخاب فریم (پنجره همینگ ۲۵ میلی‌ثانیه)',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);
    const rect = this._getScrubberRect(w, h);
    drawGrid(ctx, rect, 5, 2, theme);

    const midY = rect.y + rect.h / 2;
    const halfH = rect.h * 0.42;
    const n = this._waveBuckets;

    // Trimmed speech waveform
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = rect.x + (i / (n - 1)) * rect.w;
      const py = midY - clamp(this._dispWaveMaxs[i], -1, 1) * halfH;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    for (let i = n - 1; i >= 0; i--) {
      const px = rect.x + (i / (n - 1)) * rect.w;
      const py = midY - clamp(this._dispWaveMins[i], -1, 1) * halfH;
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.70)';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Sliding 25ms Hamming Window bell overlay
    const frameDurSec = this._frameMs / 1000;
    const hopDurSec = this._hopMs / 1000;
    const totalDur = Math.max(frameDurSec, this._trimmedDuration);
    const winStartSec = this._dispFrame * hopDurSec;
    const winStartX = rect.x + clamp(winStartSec / totalDur, 0, 1) * rect.w;
    const winW = Math.max(14, (frameDurSec / totalDur) * rect.w);
    const winEndX = Math.min(rect.x + rect.w, winStartX + winW);
    const actualW = Math.max(10, winEndX - winStartX);

    // Highlight box
    ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
    ctx.fillRect(winStartX, rect.y, actualW, rect.h);

    // Smooth Hamming bell curve w[n] = 0.54 - 0.46 cos(2*pi*u)
    ctx.beginPath();
    const bellPts = 36;
    for (let i = 0; i <= bellPts; i++) {
      const u = i / bellPts;
      const wVal = 0.54 - 0.46 * Math.cos(2 * Math.PI * u);
      const px = winStartX + u * actualW;
      const py = rect.y + rect.h - 2 - wVal * (rect.h - 6);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = theme.amber;
    ctx.lineWidth = 2.1;
    ctx.shadowColor = theme.amberGlow;
    ctx.shadowBlur = 8;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Window boundary ticks
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(winStartX, rect.y);
    ctx.lineTo(winStartX, rect.y + rect.h);
    ctx.moveTo(winEndX, rect.y);
    ctx.lineTo(winEndX, rect.y + rect.h);
    ctx.stroke();
    ctx.restore();

    // Time ticks
    const xTicks = [];
    for (let i = 0; i <= 5; i++) {
      const f = i / 5;
      xTicks.push({ pos: f, label: `${Math.round(f * totalDur * 1000)} ms` });
    }
    drawAxes(ctx, rect, xTicks, [], theme);

    // Frame status pill
    const centerMs = Math.round(activeIdx * this._hopMs + this._frameMs / 2);
    drawPill(
      ctx,
      rect.x + rect.w - 4,
      2,
      `Frame ${activeIdx + 1}/${this._numFrames}  ·  ${centerMs} ms  ·  Hamming 25 ms`,
      {
        align: 'right',
        font: `600 10px ${theme.fontMono}`,
        color: theme.amber,
        bg: 'rgba(245, 158, 11, 0.12)',
        border: 'rgba(245, 158, 11, 0.36)',
        height: 18,
        padX: 8,
        theme
      }
    );

    drawPill(
      ctx, rect.x + 4, 2,
      isEn ? 'Move pointer to scrub frames' : 'ماوس را برای اسکن فریم‌ها حرکت دهید',
      {
      align: 'left',
      font: `500 10px ${theme.fontUi}`,
      color: theme.textMuted,
      bg: 'rgba(18, 26, 43, 0.85)',
      border: theme.border,
      height: 18,
      padX: 8,
      theme
    });

    // Subtle pointer hover indicator
    if (pointer.inside && pointer.x >= rect.x && pointer.x <= rect.x + rect.w) {
      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.25)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(pointer.x, rect.y);
      ctx.lineTo(pointer.x, rect.y + rect.h);
      ctx.stroke();
      ctx.restore();
    }
  }

  _renderMel(activeIdx) {
    if (!this.melHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.melHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (this._numFrames <= 0 || !this._melMeta) {
      drawEmptyState(
        ctx, w, h,
        isEn ? '26 Triangular Mel Filterbanks (120–7200 Hz)' : 'بانک ۲۶ فیلتر مثلثی مل (۱۲۰ تا ۷۲۰۰ هرتز)',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);
    const rect = this._getMelRect(w, h);
    drawGrid(ctx, rect, 4, 4, theme);

    const freqToX = (f) => rect.x + clamp(f / this._nyquist, 0, 1) * rect.w;
    const minDb = this._specGlobalMinDb;
    const maxDb = this._specGlobalMaxDb + 2;
    const dbToY = (db) => rect.y + (1 - (clamp(db, minDb, maxDb) - minDb) / Math.max(1, maxDb - minDb)) * rect.h;

    // Axes
    drawAxes(ctx, rect, [
      { pos: 0, label: '0 Hz' },
      { pos: 0.25, label: '2 kHz' },
      { pos: 0.5, label: '4 kHz' },
      { pos: 0.75, label: '6 kHz' },
      { pos: 1.0, label: '8 kHz' }
    ], [
      { pos: 0, label: '0.0' },
      { pos: 0.5, label: '0.5' },
      { pos: 1.0, label: '1.0' }
    ], theme);

    // Determine hovered filter (nearest center frequency)
    const inside = pointer.inside &&
      pointer.x >= rect.x && pointer.x <= rect.x + rect.w &&
      pointer.y >= rect.y && pointer.y <= rect.y + rect.h;
    let hoveredFilter = -1;
    if (inside) {
      const hoverHz = clamp((pointer.x - rect.x) / rect.w, 0, 1) * this._nyquist;
      let bestDist = Infinity;
      this._melMeta.filters.forEach((flt, idx) => {
        const d = Math.abs(flt.fCenter - hoverHz);
        if (d < bestDist && hoverHz >= flt.fLeft - 80 && hoverHz <= flt.fRight + 80) {
          bestDist = d;
          hoveredFilter = idx;
        }
      });
    }

    // 1. Frame FFT power spectrum in background (luminous cyan silhouette)
    if (this._dispFrameSpecDb && this._dispFrameSpecDb.length > 1) {
      const freqs = this._melMeta.freqs;
      const len = Math.min(freqs.length, this._dispFrameSpecDb.length);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(freqToX(freqs[0]), rect.y + rect.h);
      for (let k = 0; k < len; k++) {
        ctx.lineTo(freqToX(freqs[k]), dbToY(this._dispFrameSpecDb[k]));
      }
      ctx.lineTo(freqToX(freqs[len - 1]), rect.y + rect.h);
      ctx.closePath();

      const sGrad = ctx.createLinearGradient(0, rect.y, 0, rect.y + rect.h);
      sGrad.addColorStop(0, 'rgba(56, 189, 248, 0.24)');
      sGrad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');
      ctx.fillStyle = sGrad;
      ctx.fill();

      ctx.beginPath();
      for (let k = 0; k < len; k++) {
        const px = freqToX(freqs[k]);
        const py = dbToY(this._dispFrameSpecDb[k]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }

    // 2. 26 Triangular Mel Filterbank curves + lit activation bars!
    const filters = this._melMeta.filters;
    const numF = filters.length;
    ctx.save();
    for (let m = 0; m < numF; m++) {
      const flt = filters[m];
      const act = clamp(this._dispMelActivations[m] || 0, 0.05, 1);
      const isHover = m === hoveredFilter;

      const xL = freqToX(flt.fLeft);
      const xC = freqToX(flt.fCenter);
      const xR = freqToX(flt.fRight);
      const baseY = rect.y + rect.h;

      // Lit activation bar centered inside filter triangle
      const actTopY = baseY - act * (rect.h * 0.86);
      const barW = Math.max(3, Math.min(10, (xR - xL) * 0.28));
      ctx.fillStyle = melFilterColor(m, numF, isHover ? 0.65 : (0.14 + act * 0.34));
      ctx.fillRect(xC - barW / 2, actTopY, barW, baseY - actTopY);

      // Triangular Mel filter curve (peak scaled softly by activation, full outline visible)
      const peakY = rect.y + rect.h * 0.14;
      ctx.beginPath();
      ctx.moveTo(xL, baseY);
      ctx.lineTo(xC, peakY);
      ctx.lineTo(xR, baseY);

      if (isHover) {
        ctx.fillStyle = melFilterColor(m, numF, 0.24);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2.0;
        ctx.shadowColor = melFilterColor(m, numF, 0.8);
        ctx.shadowBlur = 10;
        ctx.stroke();
        ctx.shadowBlur = 0;
      } else {
        ctx.strokeStyle = melFilterColor(m, numF, 0.28 + act * 0.55);
        ctx.lineWidth = 1.0 + act * 0.6;
        ctx.stroke();
      }
    }
    ctx.restore();

    // Top-right band badge
    drawPill(ctx, rect.x + rect.w - 4, 4, `26 Mel Filters · ${this._lowHz}–${this._highHz} Hz · Frame #${activeIdx + 1}`, {
      align: 'right',
      font: `600 10px ${theme.fontMono}`,
      color: theme.cyan,
      bg: 'rgba(18, 26, 43, 0.88)',
      border: 'rgba(56, 189, 248, 0.30)',
      height: 19,
      padX: 8,
      theme
    });

    // Hover tooltip on nearest Mel filter
    if (inside && hoveredFilter >= 0) {
      const flt = filters[hoveredFilter];
      const rawLogE = this._melEnergies && this._melEnergies[activeIdx]
        ? this._melEnergies[activeIdx][hoveredFilter]
        : NaN;
      const actPct = Math.round((this._dispMelActivations[hoveredFilter] || 0) * 100);

      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn ? `Mel Filter #${hoveredFilter + 1}` : `فیلتر مثلثی مل ${ltr('#' + (hoveredFilter + 1))}`,
        [
          { label: isEn ? 'Center Freq' : 'فرکانس مرکزی', value: `${Math.round(flt.fCenter)} Hz`, color: melFilterColor(hoveredFilter, numF, 1) },
          { label: isEn ? 'Passband' : 'بازه فیلتر', value: `${Math.round(flt.fLeft)}–${Math.round(flt.fRight)} Hz`, color: theme.cyan },
          { label: isEn ? 'Log Energy' : 'انرژی لگاریتمی', value: formatNum(rawLogE, 2), color: theme.amber },
          { label: isEn ? 'Activation' : 'سطح فعال‌سازی', value: `${actPct}%`, color: theme.emerald }
        ],
        theme
      );
    }
  }

  _renderHeatmap(activeIdx) {
    if (!this.heatHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.heatHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (!this._heatmapOffscreen || !this._features || this._numFrames <= 0) {
      drawEmptyState(
        ctx, w, h,
        isEn ? '39-Dim CMVN MFCC + Δ + ΔΔ Heatmap' : 'نقشه حرارتی ویژگی‌های ۳۹ بعدی MFCC + Δ + ΔΔ',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);
    const rect = this._getHeatRect(w, h);

    // Draw pre-rendered CMVN heatmap smoothly stretched to plot rect
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'medium';
    ctx.drawImage(this._heatmapOffscreen, rect.x, rect.y, rect.w, rect.h);

    // Subtle crisp frame border
    ctx.strokeStyle = theme.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(rect.x) + 0.5, Math.round(rect.y) + 0.5, Math.round(rect.w), Math.round(rect.h));

    // Demarcation lines separating Static (0..12), Delta (13..25), Delta-Delta (26..38)
    const yBand1 = rect.y + (13 / 39) * rect.h;
    const yBand2 = rect.y + (26 / 39) * rect.h;
    ctx.strokeStyle = 'rgba(241, 245, 249, 0.55)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(rect.x, yBand1);
    ctx.lineTo(rect.x + rect.w, yBand1);
    ctx.moveTo(rect.x, yBand2);
    ctx.lineTo(rect.x + rect.w, yBand2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Left band labels (clean, non-overlapping)
    const drawBandLabel = (yCenter, title, sub, color) => {
      ctx.font = `700 10.5px ${theme.fontMono}`;
      ctx.fillStyle = color;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText(title, rect.x - 8, yCenter);
      ctx.font = `500 9.5px ${theme.fontMono}`;
      ctx.fillStyle = theme.textMuted;
      ctx.textBaseline = 'top';
      ctx.fillText(sub, rect.x - 8, yCenter + 2);
    };
    drawBandLabel(rect.y + (6.5 / 39) * rect.h, 'MFCC', 'c0–c12', theme.cyan);
    drawBandLabel(rect.y + (19.5 / 39) * rect.h, 'Δ', '13–25', theme.emerald);
    drawBandLabel(rect.y + (32.5 / 39) * rect.h, 'ΔΔ', '26–38', theme.violet);

    // Synced vertical amber cursor line for current scrubbed frame
    const colFrac = this._numFrames > 1 ? this._dispFrame / (this._numFrames - 1) : 0.5;
    const curX = rect.x + colFrac * rect.w;
    const colW = Math.max(2, rect.w / Math.max(1, this._numFrames));

    ctx.fillStyle = 'rgba(245, 158, 11, 0.20)';
    ctx.fillRect(clamp(curX - colW / 2, rect.x, rect.x + rect.w - colW), rect.y, colW, rect.h);

    ctx.strokeStyle = theme.amber;
    ctx.lineWidth = 1.8;
    ctx.shadowColor = theme.amberGlow;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    ctx.moveTo(curX, rect.y);
    ctx.lineTo(curX, rect.y + rect.h);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Compact vertical colorbar on right margin
    const cbX = rect.x + rect.w + 10;
    const cbW = 8;
    const cbGrad = ctx.createLinearGradient(0, rect.y + rect.h, 0, rect.y);
    cbGrad.addColorStop(0.00, '#0F1734');
    cbGrad.addColorStop(0.25, '#1E408A');
    cbGrad.addColorStop(0.50, '#162033');
    cbGrad.addColorStop(0.72, '#10B981');
    cbGrad.addColorStop(0.88, '#FACC15');
    cbGrad.addColorStop(1.00, '#FB7185');
    ctx.fillStyle = cbGrad;
    ctx.fillRect(cbX, rect.y, cbW, rect.h);
    ctx.strokeStyle = theme.border;
    ctx.strokeRect(cbX, rect.y, cbW, rect.h);

    ctx.font = `500 9px ${theme.fontMono}`;
    ctx.fillStyle = theme.textMuted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('+2.6', cbX - 2, rect.y - 12);
    ctx.textBaseline = 'bottom';
    ctx.fillText('-2.6', cbX - 2, rect.y + rect.h + 12);
    ctx.restore();

    // Bottom X-axis frame ticks
    const xTicks = [];
    const tickN = Math.min(5, Math.max(2, this._numFrames - 1));
    for (let i = 0; i <= tickN; i++) {
      const f = i / tickN;
      const frameNum = Math.round(f * (this._numFrames - 1)) + 1;
      xTicks.push({ pos: f, label: `T=${frameNum}` });
    }
    drawAxes(ctx, rect, xTicks, [], theme);

    drawPill(ctx, rect.x + rect.w - 4, 4, `CMVN [39 × ${this._numFrames}]`, {
      align: 'right',
      font: `600 10px ${theme.fontMono}`,
      color: theme.violet,
      bg: 'rgba(18, 26, 43, 0.88)',
      border: 'rgba(167, 139, 250, 0.30)',
      height: 18,
      padX: 8,
      theme
    });

    // Hover cell inspection tooltip
    const inside = pointer.inside &&
      pointer.x >= rect.x && pointer.x <= rect.x + rect.w &&
      pointer.y >= rect.y && pointer.y <= rect.y + rect.h;

    if (inside) {
      const col = clamp(Math.floor(((pointer.x - rect.x) / rect.w) * this._numFrames), 0, this._numFrames - 1);
      const row = clamp(Math.floor(((pointer.y - rect.y) / rect.h) * 39), 0, 38);
      const val = this._features[row] ? this._features[row][col] : 0;

      let bandName = isEn ? 'Static MFCC' : 'MFCC ایستا';
      let coeffLabel = `c${row}`;
      let bandCol = theme.cyan;
      if (row >= 26) {
        bandName = isEn ? 'Acceleration (ΔΔ)' : 'شتاب (ΔΔ)';
        coeffLabel = `ΔΔc${row - 26}`;
        bandCol = theme.violet;
      } else if (row >= 13) {
        bandName = isEn ? 'Velocity (Δ)' : 'سرعت (Δ)';
        coeffLabel = `Δc${row - 13}`;
        bandCol = theme.emerald;
      }

      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn ? `Frame #${col + 1} · ${coeffLabel}` : `فریم ${ltr('#' + (col + 1))} · ${ltr(coeffLabel)}`,
        [
          { label: isEn ? 'Feature Band' : 'بخش ویژگی', value: bandName, color: bandCol },
          { label: isEn ? 'CMVN Value' : 'مقدار استاندارد (CMVN)', value: `${val >= 0 ? '+' : ''}${formatNum(val, 3)} σ`, color: theme.amber },
          { label: isEn ? 'Frame Center' : 'زمان مرکز فریم', value: `${Math.round(col * this._hopMs + this._frameMs / 2)} ms`, color: theme.textMuted }
        ],
        theme
      );
    }
  }
}
