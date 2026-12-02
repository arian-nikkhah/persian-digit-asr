/**
 * stage5_hmm_decision.js
 * Stage 5: Animated 7-State Bakis Left-to-Right HMM + Interactive K=8 GMM Curve Inspector
 * + 60 FPS 10-Digit Cumulative Log-Likelihood Race Bar Chart (۰–۹).
 */

import {
  CanvasHost,
  AnimationLoop,
  getTheme,
  getDigitChar,
  getDigitName,
  normalizeLang,
  clamp,
  expLerp,
  lerpArray,
  melFilterColor,
  formatNum,
  ltr,
  fillStudioBackground,
  drawGrid,
  drawRoundedRect,
  drawPill,
  drawTooltip,
  drawEmptyState
} from './canvas_utils.js';

const GMM_GRID_N = 128;
const GMM_X_MIN = -3.4;
const GMM_X_MAX = 3.4;

function evalGaussian(x, mean, variance) {
  const v = Math.max(variance, 0.05);
  const diff = x - mean;
  return (1 / Math.sqrt(2 * Math.PI * v)) * Math.exp(-0.5 * (diff * diff) / v);
}

export class Stage5HmmDecisionViz {
  constructor(options = {}) {
    const hmmEl = options.hmmCanvas || '#canvas-stage5-hmm';
    const raceEl = options.raceCanvas || options.scoresCanvas || '#canvas-stage5-scores';

    this.onStateSelect = options.onStateSelect || null;
    this.onDigitSelect = options.onDigitSelect || null;
    this.theme = getTheme();
    this._lang = normalizeLang(
      options.lang || (typeof document !== 'undefined' ? document.documentElement?.lang : 'fa')
    );

    // Model & inference data
    this._models = null;           // Array[10] of HMM models from baseline_gmm_hmm.json
    this._numFrames = 0;
    this._features = null;         // [39][T] for live observation dot in GMM plot
    this._predictedDigit = 0;
    this._selectedDigit = 0;       // Which digit's HMM/GMM is displayed
    this._selectedState = null;    // User-pinned state (0..6) or null to follow Viterbi
    this._hoveredState = -1;
    this._hoveredDigit = -1;

    this._finalScores = new Float32Array(10);
    this._cumLogLik = null;        // [10][T] cumulative log-likelihood trace
    this._viterbiByDigit = null;   // Array[10] of Int32Array(T) or single Int32Array(T)
    this._posteriorsByDigit = null;// Optional [7][T] posteriors
    this._confidenceMargin = 0;
    this._posteriorProbs = null;
    this._vadStartFrac = 0;
    this._vadEndFrac = 1;

    // Track utterance signature so switching inspected digit doesn't restart the 10-digit race
    this._lastScoreSig = '';

    // 60 FPS animated state
    this._targetFrame = 0;
    this._dispFrame = 0;
    this._autoPlayingRace = false;
    this._isAudioPlaying = false;
    this._raceSpeedFps = 45;

    this._stateGlows = new Float32Array(7);
    this._dispBarFracs = new Float32Array(10);
    this._dispBarScores = new Float32Array(10);

    // Smoothly interpolated GMM density curves (8 components + total sum)
    this._gmmDim = 1; // Primary cepstral axis c1 (richer discriminative shape than c0)
    this._dispGmmTotal = new Float32Array(GMM_GRID_N);
    this._dispGmmComps = Array.from({ length: 8 }, () => new Float32Array(GMM_GRID_N));

    // Cached geometry for hit testing
    this._nodePositions = [];
    this._barRects = [];
    this._timelineRect = null;
    this._gmmRect = null;

    this.hmmHost = new CanvasHost(hmmEl, {
      onPointerMove: (ptr) => this._handleHmmHover(ptr),
      onPointerDown: (ptr) => this._handleHmmDown(ptr),
      onClick: (ptr) => this._handleHmmClick(ptr)
    });

    this.raceHost = new CanvasHost(raceEl, {
      onPointerMove: (ptr) => this._handleRaceHover(ptr),
      onClick: (ptr) => this._handleRaceClick(ptr)
    });

    this.loop = new AnimationLoop((dt, time) => this._render(dt, time));
    this.loop.start();
  }

  _extractViterbiPath(digit) {
    if (!this._viterbiByDigit) return null;
    // Support either per-digit map/array [10][T] or single winning path [T]
    if (Array.isArray(this._viterbiByDigit) && this._viterbiByDigit.length === 10 &&
        (Array.isArray(this._viterbiByDigit[0]) || ArrayBuffer.isView(this._viterbiByDigit[0]))) {
      return this._viterbiByDigit[digit] || this._viterbiByDigit[this._predictedDigit];
    }
    return this._viterbiByDigit;
  }

  _extractPosteriors(digit) {
    if (!this._posteriorsByDigit) return null;
    if (Array.isArray(this._posteriorsByDigit) && this._posteriorsByDigit.length === 10 &&
        Array.isArray(this._posteriorsByDigit[0])) {
      return this._posteriorsByDigit[digit] || this._posteriorsByDigit[this._predictedDigit];
    }
    return this._posteriorsByDigit;
  }

  update(pipelineData) {
    if (!pipelineData) return;
    const s5 = pipelineData.stage5 || pipelineData.decision || pipelineData.hmm || pipelineData;
    const s4 = pipelineData.stage4 || pipelineData.mfcc || {};
    const s3 = pipelineData.stage3 || pipelineData.vad || {};
    const s1 = pipelineData.stage1 || {};

    // Models array [10]
    const models = s5.models || pipelineData.models || pipelineData.modelData?.models || null;
    if (models && models.length >= 10) {
      this._models = models;
    }

    // Features for live frame observation dot
    const feats = s4.features || s4.cmvnFeatures || s5.features || null;
    if (feats && feats.length === 39) {
      this._features = feats;
    }

    // VAD span for syncing audio playback progress
    const fullLen = (s1.normalizedWaveform || s1.waveform || s3.inputWaveform || []).length || 1;
    if (s3.startSample !== undefined && s3.endSample !== undefined) {
      this._vadStartFrac = clamp(s3.startSample / fullLen, 0, 1);
      this._vadEndFrac = clamp(s3.endSample / fullLen, this._vadStartFrac + 0.01, 1);
    } else {
      this._vadStartFrac = 0;
      this._vadEndFrac = 1;
    }

    const pred = s5.predIndex ?? s5.predDigit ?? s5.predictedDigit ?? 0;
    this._predictedDigit = clamp(Math.round(pred), 0, 9);
    const sel = s5.selectedModelIndex ?? this._predictedDigit;
    this._selectedDigit = clamp(Math.round(sel), 0, 9);

    const scores = s5.scores || s5.logLikelihoods || null;
    if (scores && scores.length >= 10) {
      for (let d = 0; d < 10; d++) {
        this._finalScores[d] = Number.isFinite(scores[d]) ? scores[d] : -1e6;
      }
    }

    this._posteriorProbs = s5.posteriorProbs || s5.posteriors || null;
    this._confidenceMargin = s5.confidence ?? s5.confidenceMargin ?? 0;

    // Cumulative frame-by-frame trace [10][T]
    const trace = s5.frameLogLikTrace || s5.cumulativeScores || s5.cumulativeLogLik || null;
    if (trace && trace.length === 10 && trace[0] && trace[0].length > 0) {
      this._cumLogLik = trace;
      this._numFrames = trace[0].length;
    } else {
      this._cumLogLik = null;
      this._numFrames = s5.numFrames || s4.numFrames || (this._features && this._features[0] ? this._features[0].length : 0);
    }

    this._viterbiByDigit = s5.viterbiPath || s5.viterbiPaths || null;
    this._posteriorsByDigit = s5.statePosteriors || s5.statePosteriorsByDigit || null;

    // Only restart the 60 FPS bar race if utterance or inference scores changed!
    const scoreSig = `${this._numFrames}|${this._predictedDigit}|${formatNum(this._finalScores[0], 2)}|${formatNum(this._finalScores[this._predictedDigit], 2)}`;
    const isNewInference = scoreSig !== this._lastScoreSig;
    this._lastScoreSig = scoreSig;

    if (isNewInference && this._numFrames > 0) {
      this._selectedState = null;
      this._dispFrame = 0;
      this._targetFrame = this._numFrames - 1;
      this._autoPlayingRace = true;
      this._raceSpeedFps = clamp(this._numFrames / 1.65, 22, 95);
    }
  }

  setSelectedState(stateIndex) {
    if (stateIndex === null || stateIndex === undefined) {
      this._selectedState = null;
    } else {
      this._selectedState = clamp(Math.round(stateIndex), 0, 6);
    }
  }

  setLang(lang) {
    this._lang = normalizeLang(lang);
  }

  replay() {
    if (this._numFrames <= 0) return;
    this._dispFrame = 0;
    this._targetFrame = this._numFrames - 1;
    this._autoPlayingRace = true;
    this._raceSpeedFps = clamp(this._numFrames / 1.65, 22, 95);
  }

  setFrame(frameIndex) {
    if (this._numFrames <= 0) return;
    this._autoPlayingRace = false;
    this._targetFrame = clamp(Math.round(frameIndex), 0, this._numFrames - 1);
  }

  setModelDigit(digit) {
    this._selectedDigit = clamp(Math.round(digit), 0, 9);
    if (this.onDigitSelect) this.onDigitSelect(this._selectedDigit);
  }

  setPlayhead(progress01, isPlaying = false) {
    this._isAudioPlaying = Boolean(isPlaying);
    if (!this._isAudioPlaying || this._numFrames <= 0) return;
    this._autoPlayingRace = false;
    const span = Math.max(0.01, this._vadEndFrac - this._vadStartFrac);
    const localFrac = clamp((progress01 - this._vadStartFrac) / span, 0, 1);
    this._targetFrame = clamp(localFrac * (this._numFrames - 1), 0, this._numFrames - 1);
  }

  setActive(visible) {
    this.loop.setActive(visible);
    if (visible) {
      this.hmmHost.resize();
      this.raceHost.resize();
      // Gently replay race when user arrives at Stage 5 so it feels alive!
      if (this._numFrames > 0 && !this._isAudioPlaying) {
        this.replay();
      }
    }
  }

  destroy() {
    this.loop.destroy();
    this.hmmHost.destroy();
    this.raceHost.destroy();
  }

  _hitTestState(x, y) {
    for (let i = 0; i < this._nodePositions.length; i++) {
      const n = this._nodePositions[i];
      const dx = x - n.x;
      const dy = y - n.y;
      if (dx * dx + dy * dy <= (n.r + 8) * (n.r + 8)) return i;
    }
    return -1;
  }

  _handleHmmHover(ptr) {
    this._hoveredState = this._hitTestState(ptr.x, ptr.y);
    if (ptr.down && this._timelineRect && this._numFrames > 0) {
      const tr = this._timelineRect;
      if (ptr.x >= tr.x && ptr.x <= tr.x + tr.w && ptr.y >= tr.y - 8 && ptr.y <= tr.y + tr.h + 8) {
        this._autoPlayingRace = false;
        const frac = clamp((ptr.x - tr.x) / tr.w, 0, 1);
        this._targetFrame = clamp(Math.round(frac * (this._numFrames - 1)), 0, this._numFrames - 1);
      }
    }
    if (this.hmmHost.canvas) {
      const overTimeline = this._timelineRect &&
        ptr.x >= this._timelineRect.x && ptr.x <= this._timelineRect.x + this._timelineRect.w &&
        ptr.y >= this._timelineRect.y - 6 && ptr.y <= this._timelineRect.y + this._timelineRect.h + 6;
      this.hmmHost.canvas.style.cursor = (this._hoveredState >= 0 || overTimeline) ? 'pointer' : 'default';
    }
  }

  _handleHmmDown(ptr) {
    if (this._timelineRect && this._numFrames > 0) {
      const tr = this._timelineRect;
      if (ptr.x >= tr.x && ptr.x <= tr.x + tr.w && ptr.y >= tr.y - 8 && ptr.y <= tr.y + tr.h + 8) {
        this._autoPlayingRace = false;
        const frac = clamp((ptr.x - tr.x) / tr.w, 0, 1);
        this._targetFrame = clamp(Math.round(frac * (this._numFrames - 1)), 0, this._numFrames - 1);
      }
    }
  }

  _handleHmmClick(ptr) {
    const hit = this._hitTestState(ptr.x, ptr.y);
    if (hit >= 0) {
      this._selectedState = this._selectedState === hit ? null : hit;
      if (this.onStateSelect) this.onStateSelect(hit, this._selectedDigit);
    }
  }

  _handleRaceHover(ptr) {
    let hit = -1;
    for (let d = 0; d < this._barRects.length; d++) {
      const r = this._barRects[d];
      if (r && ptr.x >= r.x && ptr.x <= r.x + r.w && ptr.y >= r.y && ptr.y <= r.y + r.h) {
        hit = d;
        break;
      }
    }
    this._hoveredDigit = hit;
    if (this.raceHost.canvas) {
      this.raceHost.canvas.style.cursor = hit >= 0 ? 'pointer' : 'default';
    }
  }

  _handleRaceClick(ptr) {
    this._handleRaceHover(ptr);
    if (this._hoveredDigit >= 0) {
      this.setModelDigit(this._hoveredDigit);
    }
  }

  _computeGmmTargetCurves(model, stateIdx) {
    const total = new Float32Array(GMM_GRID_N);
    const comps = Array.from({ length: 8 }, () => new Float32Array(GMM_GRID_N));

    if (!model || !model.gmm || !model.gmm[stateIdx]) {
      return { total, comps };
    }
    const gmm = model.gmm[stateIdx];
    const weights = gmm.weights || [];
    const meansRow = gmm.means ? (gmm.means[this._gmmDim] || gmm.means[0]) : null;
    const varsRow = gmm.vars ? (gmm.vars[this._gmmDim] || gmm.vars[0]) : null;
    if (!meansRow || !varsRow) return { total, comps };

    const K = Math.min(8, weights.length, meansRow.length, varsRow.length);
    for (let i = 0; i < GMM_GRID_N; i++) {
      const x = GMM_X_MIN + (i / (GMM_GRID_N - 1)) * (GMM_X_MAX - GMM_X_MIN);
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const val = (weights[k] || 0) * evalGaussian(x, meansRow[k], varsRow[k]);
        comps[k][i] = val;
        sum += val;
      }
      total[i] = sum;
    }
    return { total, comps };
  }

  _render(dt, time) {
    // Advance race animation or smoothly lerp toward scrubbed frame
    if (this._numFrames > 0) {
      if (this._autoPlayingRace) {
        this._dispFrame += this._raceSpeedFps * dt;
        if (this._dispFrame >= this._numFrames - 1) {
          this._dispFrame = this._numFrames - 1;
          this._autoPlayingRace = false;
        }
        this._targetFrame = this._dispFrame;
      } else {
        this._dispFrame = expLerp(this._dispFrame, this._targetFrame, 18, dt);
      }
    }

    const activeFrame = this._numFrames > 0
      ? clamp(Math.round(this._dispFrame), 0, this._numFrames - 1)
      : 0;

    // Determine active Viterbi state & inspected GMM state
    const vPath = this._extractViterbiPath(this._selectedDigit);
    const activeViterbiState = (vPath && vPath.length > activeFrame)
      ? clamp(Math.round(vPath[activeFrame]), 0, 6)
      : clamp(Math.floor((activeFrame / Math.max(1, this._numFrames)) * 7), 0, 6);

    const post = this._extractPosteriors(this._selectedDigit);
    for (let s = 0; s < 7; s++) {
      let targetGlow = 0;
      if (post && post[s] && post[s].length > activeFrame) {
        targetGlow = clamp(post[s][activeFrame], 0, 1);
      } else {
        targetGlow = s === activeViterbiState ? 1.0 : (s < activeViterbiState ? 0.22 : 0.0);
      }
      this._stateGlows[s] = expLerp(this._stateGlows[s], targetGlow, 14, dt);
    }

    const inspectState = this._hoveredState >= 0
      ? this._hoveredState
      : (this._selectedState !== null ? this._selectedState : activeViterbiState);

    // Smoothly morph K=8 GMM curves toward inspected state
    const model = this._models ? this._models[this._selectedDigit] : null;
    const { total, comps } = this._computeGmmTargetCurves(model, inspectState);
    this._dispGmmTotal = lerpArray(this._dispGmmTotal, total, 14, dt);
    for (let k = 0; k < 8; k++) {
      this._dispGmmComps[k] = lerpArray(this._dispGmmComps[k], comps[k], 14, dt);
    }

    this._renderHmmAndGmm(dt, time, activeFrame, activeViterbiState, inspectState, model, vPath);
    this._renderScoreRace(dt, time, activeFrame);
  }

  _renderHmmAndGmm(dt, time, activeFrame, activeViterbiState, inspectState, model, vPath) {
    if (!this.hmmHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.hmmHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (!this._models || this._numFrames <= 0) {
      drawEmptyState(
        ctx, w, h,
        isEn
          ? '7-State Bakis GMM-HMM renders after audio processing'
          : 'مدل ۷ حالته باکیس GMM-HMM پس از پردازش صوت نمایش داده می‌شود',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);

    const numStates = 7;
    const topBandH = Math.round(h * 0.50);
    const padX = Math.max(30, Math.min(46, w * 0.07));
    const nodeY = Math.round(topBandH * 0.56);
    const nodeR = clamp(Math.floor((w - padX * 2) / 21), 15, 22);
    const spacing = (w - padX * 2) / (numStates - 1);

    const nodes = [];
    for (let i = 0; i < numStates; i++) {
      nodes.push({ x: padX + i * spacing, y: nodeY, r: nodeR });
    }
    this._nodePositions = nodes;

    // Header badge showing inspected digit model
    const dName = getDigitName(this._selectedDigit, this._lang);
    const dChar = getDigitChar(this._selectedDigit, this._lang);
    const isWinner = this._selectedDigit === this._predictedDigit;
    drawPill(
      ctx,
      w - 14,
      8,
      isEn
        ? `Digit ${dChar} (${dName})${isWinner ? ' · Winner ✓' : ''}`
        : `مدل رقم ${dChar} (${dName})${isWinner ? ' · برنده ✓' : ''}`,
      {
        align: 'right',
        font: `600 11px ${theme.fontUi}`,
        color: isWinner ? theme.emerald : theme.cyan,
        bg: isWinner ? 'rgba(52, 211, 153, 0.14)' : 'rgba(56, 189, 248, 0.14)',
        border: isWinner ? 'rgba(52, 211, 153, 0.42)' : 'rgba(56, 189, 248, 0.40)',
        height: 21,
        padX: 10,
        theme
      }
    );

    drawPill(ctx, 14, 8, `Bakis HMM (S=7) · Frame ${activeFrame + 1}/${this._numFrames}`, {
      align: 'left',
      font: `600 10px ${theme.fontMono}`,
      color: theme.textMuted,
      bg: 'rgba(18, 26, 43, 0.85)',
      border: theme.border,
      height: 21,
      padX: 9,
      theme
    });

    const A = model && model.A ? model.A : null;

    // Detect transition direction at current frame for energy pulse animation
    const prevState = (vPath && activeFrame > 0) ? clamp(vPath[activeFrame - 1], 0, 6) : activeViterbiState;

    ctx.save();
    // 1. Draw Skip +2 arcs (underneath, subtle indigo)
    for (let i = 0; i < numStates - 2; i++) {
      const pSkip = A ? (A[i][i + 2] || 0) : 0.12;
      if (pSkip <= 1e-4) continue;
      const n1 = nodes[i];
      const n2 = nodes[i + 2];
      const isActiveJump = (prevState === i && activeViterbiState === i + 2);
      const ctrlX = (n1.x + n2.x) / 2;
      const ctrlY = nodeY + nodeR + 30;

      ctx.beginPath();
      ctx.moveTo(n1.x + nodeR * 0.45, n1.y + nodeR * 0.85);
      ctx.quadraticCurveTo(ctrlX, ctrlY, n2.x - nodeR * 0.45, n2.y + nodeR * 0.85);
      ctx.strokeStyle = isActiveJump
        ? theme.emerald
        : `rgba(129, 140, 248, ${(0.20 + clamp(pSkip * 2.2, 0, 0.55)).toFixed(2)})`;
      ctx.lineWidth = isActiveJump ? 2.4 : (1.0 + clamp(pSkip * 2, 0, 1.2));
      ctx.setLineDash(isActiveJump ? [] : [4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 2. Draw Step +1 forward arcs (horizontal arrows)
    for (let i = 0; i < numStates - 1; i++) {
      const pNext = A ? (A[i][i + 1] || 0) : 0.25;
      const n1 = nodes[i];
      const n2 = nodes[i + 1];
      const x1 = n1.x + nodeR + 2;
      const x2 = n2.x - nodeR - 4;
      const isVisited = i < activeViterbiState;
      const isActiveStep = (prevState === i && activeViterbiState === i + 1);

      ctx.beginPath();
      ctx.moveTo(x1, nodeY);
      ctx.lineTo(x2, nodeY);
      ctx.strokeStyle = isActiveStep
        ? theme.emerald
        : (isVisited ? 'rgba(56, 189, 248, 0.65)' : `rgba(148, 163, 184, ${(0.25 + clamp(pNext * 1.4, 0, 0.45)).toFixed(2)})`);
      ctx.lineWidth = isActiveStep ? 2.6 : (1.2 + clamp(pNext * 1.5, 0, 1.1));
      ctx.stroke();

      // Arrowhead
      ctx.beginPath();
      ctx.moveTo(x2 + 4, nodeY);
      ctx.lineTo(x2 - 2, nodeY - 3.5);
      ctx.lineTo(x2 - 2, nodeY + 3.5);
      ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fill();
    }

    // 3. Draw Self-Loops (i -> i) above each node
    for (let i = 0; i < numStates; i++) {
      const pSelf = A ? (A[i][i] || 0) : 0.7;
      if (pSelf <= 1e-4) continue;
      const n = nodes[i];
      const glow = this._stateGlows[i];
      const loopR = nodeR * 0.56;
      const loopCy = n.y - nodeR - loopR * 0.58;

      ctx.beginPath();
      ctx.arc(n.x, loopCy, loopR, Math.PI * 0.78, Math.PI * 2.22);
      ctx.strokeStyle = glow > 0.4
        ? `rgba(52, 211, 153, ${(0.45 + glow * 0.55).toFixed(2)})`
        : `rgba(56, 189, 248, ${(0.22 + clamp(pSelf * 0.55, 0, 0.55)).toFixed(2)})`;
      ctx.lineWidth = 1.2 + pSelf * 1.2 + glow * 0.8;
      ctx.stroke();
    }

    // 4. Draw 7 State Nodes (S1..S7) with smooth Viterbi pulse & selection ring
    for (let i = 0; i < numStates; i++) {
      const n = nodes[i];
      const glow = this._stateGlows[i];
      const isInspected = i === inspectState;
      const isActive = i === activeViterbiState;

      // Ambient pulse aura on active Viterbi state
      if (glow > 0.08 || isActive) {
        const pulseR = n.r + 6 + glow * 8 + (isActive ? Math.sin(time * 6) * 2.5 : 0);
        const halo = ctx.createRadialGradient(n.x, n.y, n.r * 0.5, n.x, n.y, pulseR);
        halo.addColorStop(0, `rgba(52, 211, 153, ${(0.38 * Math.max(glow, isActive ? 0.8 : 0)).toFixed(3)})`);
        halo.addColorStop(1, 'rgba(52, 211, 153, 0)');
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(n.x, n.y, pulseR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Node body
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = isActive
        ? '#0E2E2B'
        : (isInspected ? '#1E2942' : theme.surfaceSoft);
      ctx.fill();

      // Node border
      ctx.lineWidth = isActive ? 2.6 : (isInspected ? 2.2 : 1.5);
      ctx.strokeStyle = isActive
        ? theme.emerald
        : (isInspected ? theme.violet : (glow > 0.15 ? theme.cyan : '#334155'));
      if (isActive || isInspected) {
        ctx.shadowColor = isActive ? theme.emeraldGlow : theme.violetGlow;
        ctx.shadowBlur = 10;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;

      // State label S1..S7
      ctx.font = `700 11.5px ${theme.fontMono}`;
      ctx.fillStyle = isActive ? '#FFFFFF' : (isInspected ? theme.violet : theme.text);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`S${i + 1}`, n.x, n.y + 0.5);
    }

    // 5. Sleek Viterbi State-Alignment Scrubber Bar between HMM & GMM zones
    const tlRect = { x: 46, y: topBandH - 12, w: Math.max(60, w - 64), h: 10 };
    this._timelineRect = tlRect;
    drawRoundedRect(ctx, tlRect.x, tlRect.y, tlRect.w, tlRect.h, 5);
    ctx.fillStyle = 'rgba(25, 35, 56, 0.85)';
    ctx.fill();

    if (vPath && vPath.length > 0) {
      const T = vPath.length;
      const segW = tlRect.w / T;
      ctx.save();
      drawRoundedRect(ctx, tlRect.x, tlRect.y, tlRect.w, tlRect.h, 5);
      ctx.clip();
      for (let t = 0; t < T; t++) {
        const s = clamp(vPath[t], 0, 6);
        const passed = t <= activeFrame;
        ctx.fillStyle = melFilterColor(s, 7, passed ? 0.82 : 0.24);
        ctx.fillRect(tlRect.x + t * segW, tlRect.y, segW + 0.6, tlRect.h);
      }
      ctx.restore();
    }

    // Current frame playhead dot on Viterbi bar
    const tlFrac = this._numFrames > 1 ? this._dispFrame / (this._numFrames - 1) : 0;
    const tlX = tlRect.x + tlFrac * tlRect.w;
    ctx.beginPath();
    ctx.arc(tlX, tlRect.y + tlRect.h / 2, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.strokeStyle = theme.emerald;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.restore();

    /* ---- BOTTOM ZONE: 8-COMPONENT GAUSSIAN MIXTURE (K=8) INSPECTOR ---- */
    const gmmRect = {
      x: 46,
      y: topBandH + 20,
      w: Math.max(60, w - 64),
      h: Math.max(54, h - (topBandH + 20) - 24)
    };
    this._gmmRect = gmmRect;

    drawGrid(ctx, gmmRect, 4, 2, theme);

    // Find max density for crisp vertical scaling
    let maxPdf = 0.25;
    for (let i = 0; i < GMM_GRID_N; i++) {
      if (this._dispGmmTotal[i] > maxPdf) maxPdf = this._dispGmmTotal[i];
    }
    maxPdf *= 1.12;

    const xValToPx = (val) => gmmRect.x + clamp((val - GMM_X_MIN) / (GMM_X_MAX - GMM_X_MIN), 0, 1) * gmmRect.w;
    const pdfToPy = (pdf) => gmmRect.y + gmmRect.h - clamp(pdf / maxPdf, 0, 1) * (gmmRect.h - 6);

    ctx.save();
    // Draw K=8 individual weighted Gaussian components
    for (let k = 0; k < 8; k++) {
      const comp = this._dispGmmComps[k];
      ctx.beginPath();
      ctx.moveTo(gmmRect.x, gmmRect.y + gmmRect.h);
      for (let i = 0; i < GMM_GRID_N; i++) {
        const px = gmmRect.x + (i / (GMM_GRID_N - 1)) * gmmRect.w;
        ctx.lineTo(px, pdfToPy(comp[i]));
      }
      ctx.lineTo(gmmRect.x + gmmRect.w, gmmRect.y + gmmRect.h);
      ctx.closePath();
      ctx.fillStyle = melFilterColor(k, 8, 0.11);
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < GMM_GRID_N; i++) {
        const px = gmmRect.x + (i / (GMM_GRID_N - 1)) * gmmRect.w;
        const py = pdfToPy(comp[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = melFilterColor(k, 8, 0.62);
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }

    // Draw summed K=8 GMM mixture density envelope (luminous violet)
    ctx.beginPath();
    for (let i = 0; i < GMM_GRID_N; i++) {
      const px = gmmRect.x + (i / (GMM_GRID_N - 1)) * gmmRect.w;
      const py = pdfToPy(this._dispGmmTotal[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = theme.violet;
    ctx.lineWidth = 2.2;
    ctx.shadowColor = theme.violetGlow;
    ctx.shadowBlur = 8;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Live frame observation marker on cepstral axis c1!
    if (this._features && this._features[this._gmmDim] && this._features[this._gmmDim].length > activeFrame) {
      const obsVal = this._features[this._gmmDim][activeFrame];
      const obsX = xValToPx(obsVal);
      const gridIdx = clamp(Math.round(((obsVal - GMM_X_MIN) / (GMM_X_MAX - GMM_X_MIN)) * (GMM_GRID_N - 1)), 0, GMM_GRID_N - 1);
      const obsY = pdfToPy(this._dispGmmTotal[gridIdx]);

      ctx.strokeStyle = theme.amber;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(obsX, gmmRect.y);
      ctx.lineTo(obsX, gmmRect.y + gmmRect.h);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(obsX, obsY, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = theme.amber;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    ctx.restore();

    // Clean labels for GMM panel
    ctx.save();
    ctx.direction = isEn ? 'ltr' : 'rtl';
    ctx.font = `600 10.5px ${theme.fontUi}`;
    ctx.fillStyle = theme.violet;
    ctx.textAlign = isEn ? 'left' : 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(
      isEn
        ? `State S${inspectState + 1} Gaussian Mixture (K = 8, c₁ axis)`
        : `توزیع مخلوط گوسی حالت ${ltr('S' + (inspectState + 1))} (${ltr('K = 8')}، محور ${ltr('c₁')})`,
      isEn ? gmmRect.x : (gmmRect.x + gmmRect.w),
      gmmRect.y - 4
    );

    ctx.direction = 'ltr';
    ctx.font = `500 9.5px ${theme.fontMono}`;
    ctx.fillStyle = theme.textMuted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    [-3, -1.5, 0, 1.5, 3].forEach((v) => {
      ctx.fillText(v === 0 ? '0' : `${v > 0 ? '+' : ''}${v}σ`, xValToPx(v), gmmRect.y + gmmRect.h + 4);
    });
    ctx.restore();

    // Hover tooltip on state node
    if (this._hoveredState >= 0 && A) {
      const s = this._hoveredState;
      const node = nodes[s];
      const pSelf = A[s][s] || 0;
      const pNext = s + 1 < 7 ? (A[s][s + 1] || 0) : 0;
      const pSkip = s + 2 < 7 ? (A[s][s + 2] || 0) : 0;
      drawTooltip(
        ctx, w, h, node.x, node.y - node.r,
        isEn ? `State S${s + 1} (Digit ${dName})` : `حالت ${ltr('S' + (s + 1))} (مدل ${dName})`,
        [
          { label: isEn ? 'Self-Loop (A[i,i])' : 'ماندن در حالت (Self)', value: `${(pSelf * 100).toFixed(1)}%`, color: theme.cyan },
          { label: isEn ? 'Step +1 (A[i,i+1])' : 'انتقال +۱ (Step)', value: `${(pNext * 100).toFixed(1)}%`, color: theme.emerald },
          { label: isEn ? 'Skip +2 (A[i,i+2])' : 'پرش +۲ (Skip)', value: `${(pSkip * 100).toFixed(1)}%`, color: theme.indigo },
          { label: isEn ? 'GMM Components' : 'اجزای گوسی', value: 'K = 8', color: theme.violet }
        ],
        theme
      );
    } else if (pointer.inside && pointer.x >= gmmRect.x && pointer.x <= gmmRect.x + gmmRect.w &&
               pointer.y >= gmmRect.y && pointer.y <= gmmRect.y + gmmRect.h) {
      const xVal = GMM_X_MIN + ((pointer.x - gmmRect.x) / gmmRect.w) * (GMM_X_MAX - GMM_X_MIN);
      const gi = clamp(Math.round(((xVal - GMM_X_MIN) / (GMM_X_MAX - GMM_X_MIN)) * (GMM_GRID_N - 1)), 0, GMM_GRID_N - 1);
      let bestK = 0;
      let bestVal = -1;
      for (let k = 0; k < 8; k++) {
        if (this._dispGmmComps[k][gi] > bestVal) {
          bestVal = this._dispGmmComps[k][gi];
          bestK = k;
        }
      }
      const gmm = model.gmm[inspectState];
      const wK = gmm?.weights?.[bestK] ?? 0;
      const muK = gmm?.means?.[this._gmmDim]?.[bestK] ?? 0;
      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn
          ? `State S${inspectState + 1} GMM @ c₁ = ${formatNum(xVal, 2)}`
          : `مخلوط گوسی ${ltr('S' + (inspectState + 1))} در ${ltr('c₁ = ' + formatNum(xVal, 2))}`,
        [
          { label: isEn ? 'Total Density p(x|S)' : 'چگالی کل p(x|S)', value: formatNum(this._dispGmmTotal[gi], 3), color: theme.violet },
          { label: isEn ? `Top Component #${bestK + 1}` : `مؤلفه غالب ${ltr('#' + (bestK + 1))}`, value: `w = ${(wK * 100).toFixed(1)}%`, color: melFilterColor(bestK, 8, 1) },
          { label: isEn ? 'Component Mean μ' : 'میانگین مؤلفه μ', value: formatNum(muK, 2), color: theme.cyan }
        ],
        theme
      );
    }
  }

  _renderScoreRace(dt, time, activeFrame) {
    if (!this.raceHost.prepareFrame()) return;
    const { ctx, width: w, height: h, pointer } = this.raceHost;
    const theme = this.theme;

    const isEn = this._lang === 'en';
    if (this._numFrames <= 0) {
      drawEmptyState(
        ctx, w, h,
        isEn ? '10-Digit Log-Likelihood Race (0–9)' : 'نمودار رقابت امتیاز ۱۰ رقم فارسی (۰ تا ۹)',
        theme
      );
      return;
    }

    fillStudioBackground(ctx, w, h, theme);

    // Compute current frame's cumulative log-likelihood per digit
    const curScores = new Float32Array(10);
    let maxS = -Infinity;
    let minS = Infinity;
    let curLeader = 0;
    let secondBest = -Infinity;

    for (let d = 0; d < 10; d++) {
      let s = this._finalScores[d];
      if (this._cumLogLik && this._cumLogLik[d] && this._cumLogLik[d].length > activeFrame) {
        s = this._cumLogLik[d][activeFrame];
      }
      if (!Number.isFinite(s)) s = -1e5;
      curScores[d] = s;
      if (s > maxS) {
        secondBest = maxS;
        maxS = s;
        curLeader = d;
      } else if (s > secondBest) {
        secondBest = s;
      }
      if (s < minS) minS = s;
    }

    const span = Math.max(1e-3, maxS - minS);
    const marginNow = Number.isFinite(secondBest) ? (maxS - secondBest) : 0;

    // Smoothly interpolate bar lengths and displayed scores at 60 FPS
    for (let d = 0; d < 10; d++) {
      // Map [minS, maxS] cleanly to [0.10, 1.00] using gentle power curve so runner-up separation is super legible
      const linear = clamp((curScores[d] - minS) / span, 0, 1);
      const targetFrac = 0.10 + 0.90 * Math.pow(linear, 1.15);
      this._dispBarFracs[d] = expLerp(this._dispBarFracs[d], targetFrac, 15, dt);
      this._dispBarScores[d] = expLerp(this._dispBarScores[d], curScores[d], 15, dt);
    }

    // Header badge
    const leaderChar = getDigitChar(curLeader, this._lang);
    const leaderName = getDigitName(curLeader, this._lang);
    drawPill(
      ctx,
      w - 14,
      8,
      isEn
        ? `Leader: ${leaderChar} (${leaderName})  ·  Margin: +${formatNum(marginNow, 1)}`
        : `پیشتاز: ${leaderChar} (${leaderName})  ·  حاشیه اطمینان: ${ltr('+' + formatNum(marginNow, 1))}`,
      {
        align: 'right',
        font: `600 11px ${theme.fontUi}`,
        color: theme.emerald,
        bg: 'rgba(52, 211, 153, 0.14)',
        border: 'rgba(52, 211, 153, 0.42)',
        height: 22,
        padX: 10,
        theme
      }
    );

    drawPill(ctx, 14, 8, `Frame ${activeFrame + 1}/${this._numFrames}`, {
      align: 'left',
      font: `600 10px ${theme.fontMono}`,
      color: theme.textMuted,
      bg: 'rgba(18, 26, 43, 0.85)',
      border: theme.border,
      height: 22,
      padX: 8,
      theme
    });

    const padL = 78;
    const padR = 76;
    const padT = 40;
    const padB = 14;
    const trackW = Math.max(60, w - padL - padR);
    const availH = Math.max(120, h - padT - padB);
    const rowStep = availH / 10;
    const barH = clamp(Math.floor(rowStep * 0.64), 14, 24);

    this._barRects = new Array(10);

    for (let d = 0; d < 10; d++) {
      const rowY = padT + d * rowStep;
      const barY = rowY + (rowStep - barH) / 2;
      const isLeader = d === curLeader;
      const isSelected = d === this._selectedDigit;
      const isHovered = d === this._hoveredDigit;

      this._barRects[d] = { x: 8, y: rowY, w: w - 16, h: rowStep };

      // Subtle hover/selected row highlight
      if (isHovered || isSelected) {
        drawRoundedRect(ctx, 8, rowY + 1, w - 16, rowStep - 2, 7);
        ctx.fillStyle = isHovered ? 'rgba(148, 163, 184, 0.08)' : 'rgba(56, 189, 248, 0.06)';
        ctx.fill();
      }

      // Left digit badge: digit glyph + spoken name
      ctx.save();
      ctx.direction = isEn ? 'ltr' : 'rtl';
      ctx.font = `700 13px ${theme.fontUi}`;
      ctx.fillStyle = isLeader ? theme.emerald : (isSelected ? theme.cyan : theme.text);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(getDigitChar(d, this._lang), 26, barY + barH / 2 + 0.5);

      ctx.font = `500 11px ${theme.fontUi}`;
      ctx.fillStyle = isLeader ? theme.text : theme.textMuted;
      ctx.textAlign = 'left';
      ctx.fillText(getDigitName(d, this._lang), 33, barY + barH / 2 + 0.5);
      ctx.direction = 'ltr';

      // Background track pill
      drawRoundedRect(ctx, padL, barY, trackW, barH, barH / 2);
      ctx.fillStyle = 'rgba(25, 35, 56, 0.72)';
      ctx.fill();

      // Animated filled score bar
      const fillW = Math.max(barH, this._dispBarFracs[d] * trackW);
      drawRoundedRect(ctx, padL, barY, fillW, barH, barH / 2);
      const grad = ctx.createLinearGradient(padL, 0, padL + fillW, 0);
      if (isLeader) {
        const pulse = 0.5 + 0.5 * Math.sin(time * 4.5);
        grad.addColorStop(0, '#059669');
        grad.addColorStop(1, '#34D399');
        ctx.shadowColor = `rgba(52, 211, 153, ${(0.32 + pulse * 0.18).toFixed(2)})`;
        ctx.shadowBlur = 12;
      } else if (isSelected) {
        grad.addColorStop(0, '#0284C7');
        grad.addColorStop(1, '#38BDF8');
      } else {
        grad.addColorStop(0, '#1E293B');
        grad.addColorStop(1, '#475569');
      }
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.shadowBlur = 0;

      // Subtle inner highlight on leader
      if (isLeader) {
        ctx.strokeStyle = 'rgba(167, 243, 208, 0.65)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Right numeric log-likelihood score
      ctx.font = `${isLeader ? '700' : '500'} 10.5px ${theme.fontMono}`;
      ctx.fillStyle = isLeader ? theme.emerald : theme.textMuted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatNum(this._dispBarScores[d], 1), w - 12, barY + barH / 2 + 0.5);
      ctx.restore();
    }

    // Hover tooltip on any digit bar
    if (this._hoveredDigit >= 0 && pointer.inside) {
      const d = this._hoveredDigit;
      const scoreNow = curScores[d];
      const deltaFromBest = scoreNow - maxS;
      const avgPerFrame = scoreNow / Math.max(1, activeFrame + 1);
      const prob = this._posteriorProbs && Number.isFinite(this._posteriorProbs[d])
        ? `${(this._posteriorProbs[d] * 100).toFixed(1)}%`
        : '—';

      drawTooltip(
        ctx, w, h, pointer.x, pointer.y,
        isEn
          ? `Digit ${getDigitChar(d, 'en')} (${getDigitName(d, 'en')}) — Click to inspect HMM`
          : `مدل رقم ${getDigitChar(d, 'fa')} (${getDigitName(d, 'fa')}) — کلیک برای بررسی HMM`,
        [
          { label: isEn ? 'Log-Likelihood' : 'لگاریتم درست‌نمایی', value: formatNum(scoreNow, 2), color: d === curLeader ? theme.emerald : theme.cyan },
          { label: isEn ? 'Avg per Frame' : 'میانگین بر هر فریم', value: formatNum(avgPerFrame, 2), color: theme.violet },
          {
            label: isEn ? 'Gap to Leader' : 'فاصله از برنده',
            value: deltaFromBest >= -0.01 ? (isEn ? 'Winner (0.0)' : 'برنده (0.0)') : formatNum(deltaFromBest, 2),
            color: theme.amber
          },
          { label: isEn ? 'Final Posterior' : 'احتمال پسین نهایی', value: prob, color: theme.textMuted }
        ],
        theme
      );
    }
  }
}
