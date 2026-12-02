/**
 * pipeline_controller.js
 * Stateful real-time ASR DSP + GMM-HMM simulation orchestrator with
 * stage-level caching for 60 FPS interactive slider & scrubbing performance.
 *
 * Executes the exact MATLAB R2024a `preprocess_utterance` ->
 * `extract_mfcc_features` -> `classify_utterance` chain in pure browser ES modules.
 */

import {
  DEFAULT_TARGET_FS,
  decodeAudioArrayBuffer,
  loadAudioFromBlob,
  loadAudioFromUrl,
  standardizeAudio,
  waveformToAudioBuffer
} from './dsp/audio_loader.js';

import {
  DEFAULT_PREEMPHASIS_ALPHA,
  DEFAULT_SPECSUB_CONFIG,
  DEFAULT_VAD_CONFIG,
  applyPreemphasis,
  applySpectralSubtraction,
  computePreemphasisResponse,
  peakNormalize,
  trimSilenceVad
} from './dsp/filters_and_vad.js';

import {
  DEFAULT_MFCC_CONFIG,
  extractMfccFeatures
} from './dsp/mfcc_extractor.js';

import {
  classifyUtterance,
  evaluateStateGmm1D,
  loadModelBundle,
  switchInspectedModel
} from './model/gmm_hmm_engine.js';

/**
 * Default live-tunable parameter set matching `config/project_config.m`.
 */
export const DEFAULT_PIPELINE_PARAMS = Object.freeze({
  alpha: DEFAULT_PREEMPHASIS_ALPHA,          // 0.97
  specsubEnabled: DEFAULT_SPECSUB_CONFIG.enabled, // true
  oversub: DEFAULT_SPECSUB_CONFIG.oversub,   // 1.5
  spectralFloor: DEFAULT_SPECSUB_CONFIG.spectralFloor, // 0.05
  vadEnabled: DEFAULT_VAD_CONFIG.enabled,    // true
  maxVadDb: DEFAULT_VAD_CONFIG.maxEnergyThreshDb, // -10
  minVadDb: DEFAULT_VAD_CONFIG.energyThreshDb,    // -38
  snrMarginDb: DEFAULT_VAD_CONFIG.snrMarginDb,    // 10
  hangoverFrames: DEFAULT_VAD_CONFIG.hangoverFrames, // 6
  zcrThresh: DEFAULT_VAD_CONFIG.zcrThresh,   // 0.18
  cmvnEnabled: DEFAULT_MFCC_CONFIG.cmvnEnabled, // true
  inspectDigitIndex: null                    // null => follow winning predicted digit
});

/**
 * Build default parameter overrides from `modelBundle.config` if present.
 * @param {object | null} modelBundle
 * @returns {object}
 */
export function getDefaultParamsFromBundle(modelBundle) {
  const cfg = modelBundle?.config;
  if (!cfg) return { ...DEFAULT_PIPELINE_PARAMS };

  return {
    ...DEFAULT_PIPELINE_PARAMS,
    alpha: cfg.audio?.preemphasis_coeff ?? DEFAULT_PIPELINE_PARAMS.alpha,
    specsubEnabled: cfg.audio?.specsub?.enabled ?? DEFAULT_PIPELINE_PARAMS.specsubEnabled,
    oversub: cfg.audio?.specsub?.oversub ?? DEFAULT_PIPELINE_PARAMS.oversub,
    spectralFloor: cfg.audio?.specsub?.spectral_floor ?? DEFAULT_PIPELINE_PARAMS.spectralFloor,
    vadEnabled: cfg.audio?.vad?.enabled ?? DEFAULT_PIPELINE_PARAMS.vadEnabled,
    maxVadDb: cfg.audio?.vad?.max_energy_thresh_db ?? DEFAULT_PIPELINE_PARAMS.maxVadDb,
    minVadDb: cfg.audio?.vad?.energy_thresh_db ?? DEFAULT_PIPELINE_PARAMS.minVadDb,
    snrMarginDb: cfg.audio?.vad?.snr_margin_db ?? DEFAULT_PIPELINE_PARAMS.snrMarginDb,
    hangoverFrames: cfg.audio?.vad?.hangover_frames ?? DEFAULT_PIPELINE_PARAMS.hangoverFrames,
    zcrThresh: cfg.audio?.vad?.zcr_thresh ?? DEFAULT_PIPELINE_PARAMS.zcrThresh,
    cmvnEnabled: cfg.features?.cmvn_enabled ?? DEFAULT_PIPELINE_PARAMS.cmvnEnabled,
    inspectDigitIndex: null
  };
}

/**
 * Pure stateless execution of the full 5-stage ASR pipeline.
 * Useful for batch verification (e.g., comparing all 11 samples against MATLAB).
 *
 * @param {{ waveform: Float64Array, normalizedWaveform?: Float64Array, sampleRate: number, info?: object }} audioData
 * @param {object} modelBundle - Prepared bundle from `loadModelBundle`
 * @param {object} [overrides={}] - Live parameter overrides
 * @returns {object} Unified 5-stage PipelineResult
 */
export function runFullPipeline(audioData, modelBundle, overrides = {}) {
  const t0 = performance.now();
  const baseParams = getDefaultParamsFromBundle(modelBundle);
  const params = { ...baseParams, ...overrides };
  const fs = audioData.sampleRate ?? DEFAULT_TARGET_FS;
  const rawWaveform = audioData.waveform;
  const displayWaveform = audioData.normalizedWaveform ?? peakNormalize(rawWaveform);

  // Stage 2a: Pre-emphasis + analytic frequency response
  const preEmphasisResponse = computePreemphasisResponse(params.alpha, fs, 257);
  const preEmphasized = params.alpha > 0
    ? applyPreemphasis(rawWaveform, params.alpha)
    : new Float64Array(rawWaveform);

  // Stage 2b: Pre-VAD STFT Spectral Subtraction
  const specsub = applySpectralSubtraction(preEmphasized, fs, {
    enabled: params.specsubEnabled,
    oversub: params.oversub,
    spectralFloor: params.spectralFloor
  });

  // Peak-normalize before VAD (exact match to preprocess_utterance.m lines 42-49)
  const preVadNormalized = peakNormalize(specsub.waveform, DEFAULT_SPECSUB_CONFIG.peakEps);

  // Stage 3: Dominant-Island Adaptive Energy + ZCR VAD
  const vad = trimSilenceVad(preVadNormalized, fs, {
    enabled: params.vadEnabled,
    energyThreshDb: params.minVadDb,
    snrMarginDb: params.snrMarginDb,
    maxEnergyThreshDb: params.maxVadDb,
    zcrThresh: params.zcrThresh,
    hangoverFrames: params.hangoverFrames
  });

  // Post-VAD peak normalization (exact match to preprocess_utterance.m lines 55-62)
  const trimmedNormalized = peakNormalize(vad.waveform, DEFAULT_VAD_CONFIG.peakEps);

  // Stage 4: Mel Filterbank + 39-dim MFCC + Delta + Delta-Delta + CMVN
  const mfcc = extractMfccFeatures(trimmedNormalized, fs, {
    cmvnEnabled: params.cmvnEnabled
  });

  // Stage 5: 10-Digit Bakis GMM-HMM Forward Scoring + Viterbi + Posteriors
  const inference = classifyUtterance(modelBundle, mfcc.features, {
    inspectDigitIndex: params.inspectDigitIndex
  });

  const computeMs = performance.now() - t0;

  return {
    sampleRate: fs,
    params,
    computeMs,
    stage1: {
      waveform: rawWaveform,
      normalizedWaveform: displayWaveform,
      sampleRate: fs,
      durationSec: rawWaveform.length / Math.max(fs, 1e-12),
      numSamples: rawWaveform.length,
      info: audioData.info ?? {}
    },
    stage2: {
      preEmphasisResponse,
      preEmphasizedWaveform: preEmphasized,
      denoisedWaveform: specsub.waveform,
      preVadWaveform: preVadNormalized,
      freqsHz: specsub.freqsHz,
      noisePsd: specsub.noisePsd,
      noisePsdDb: specsub.noisePsdDb,
      beforePsd: specsub.beforePsd,
      beforePsdDb: specsub.beforePsdDb,
      afterPsd: specsub.afterPsd,
      afterPsdDb: specsub.afterPsdDb,
      info: specsub.info
    },
    stage3: {
      inputWaveform: preVadNormalized,
      trimmedWaveform: trimmedNormalized,
      frameDb: vad.frameDb,
      frameZcr: vad.frameZcr,
      frameTimesSec: vad.frameTimesSec,
      effThreshDb: vad.effThreshDb,
      noiseDb: vad.noiseDb,
      unvoicedDbFloor: vad.unvoicedDbFloor,
      energyMask: vad.energyMask,
      coreMask: vad.coreMask,
      activeMask: vad.activeMask,
      zcrExtendedMask: vad.zcrExtendedMask,
      startFrame: vad.startFrame,
      endFrame: vad.endFrame,
      startSample: vad.startSample,
      endSample: vad.endSample,
      info: vad.info
    },
    stage4: {
      trimmedWaveform: trimmedNormalized,
      features: mfcc.features,
      rawFeatures: mfcc.rawFeatures,
      powSpec: mfcc.powSpec,
      powSpecDb: mfcc.powSpecDb,
      melFilterbank: mfcc.melFilterbank,
      melCenterFreqsHz: mfcc.melCenterFreqsHz,
      melBandEdgesHz: mfcc.melBandEdgesHz,
      melEnergies: mfcc.melEnergies,
      logMel: mfcc.logMel,
      freqsHz: mfcc.freqsHz,
      frameTimesSec: mfcc.frameTimesSec,
      frameStartsSample: mfcc.frameStartsSample,
      window: mfcc.window,
      numFrames: mfcc.numFrames,
      featDim: mfcc.featDim,
      info: mfcc.info
    },
    stage5: {
      ...inference,
      models: modelBundle.models,
      persianLabels: modelBundle.persianLabels,
      persianDigits: modelBundle.persianDigits
    }
  };
}

/**
 * Stateful interactive pipeline controller for the web application.
 * Caches intermediate stage outputs so dragging any Stage 2/3/4/5 control
 * only recomputes downstream stages in a few milliseconds.
 */
export class AsrPipelineController {
  constructor(options = {}) {
    this.modelUrl = options.modelUrl ?? 'assets/models/baseline_gmm_hmm.json';
    this.modelBundle = null;
    this.audioData = null;
    this.params = { ...DEFAULT_PIPELINE_PARAMS };
    this.result = null;
    this._listeners = new Set();

    // Intermediate stage cache for fast incremental recomputation
    this._cache = {
      stage2aKey: '',
      preEmphasisResponse: null,
      preEmphasized: null,

      stage2bKey: '',
      specsub: null,
      preVadNormalized: null,

      stage3Key: '',
      vad: null,
      trimmedNormalized: null,

      stage4Key: '',
      mfcc: null,

      stage5Key: '',
      inference: null
    };
  }

  /**
   * Load the trained GMM-HMM model JSON. Must be called once before processing audio.
   * @param {string | object} [urlOrJson]
   * @returns {Promise<object>}
   */
  async init(urlOrJson = this.modelUrl) {
    this.modelBundle = await loadModelBundle(urlOrJson);
    this.params = getDefaultParamsFromBundle(this.modelBundle);
    this._invalidateFrom(2);
    return this.modelBundle;
  }

  /**
   * Subscribe to pipeline updates. Returns an unsubscribe function.
   * @param {(result: object) => void} listener
   * @returns {() => void}
   */
  subscribe(listener) {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  _emit() {
    if (!this.result) return;
    for (const fn of this._listeners) {
      try {
        fn(this.result);
      } catch (err) {
        console.error('Pipeline subscriber error:', err);
      }
    }
  }

  _invalidateFrom(stageNum) {
    if (stageNum <= 2) {
      this._cache.stage2aKey = '';
      this._cache.stage2bKey = '';
      this._cache.stage3Key = '';
      this._cache.stage4Key = '';
      this._cache.stage5Key = '';
    } else if (stageNum === 3) {
      this._cache.stage3Key = '';
      this._cache.stage4Key = '';
      this._cache.stage5Key = '';
    } else if (stageNum === 4) {
      this._cache.stage4Key = '';
      this._cache.stage5Key = '';
    } else if (stageNum === 5) {
      this._cache.stage5Key = '';
    }
  }

  /**
   * Load audio from a URL (e.g. built-in sample WAV) and immediately run the pipeline.
   * @param {string} url
   * @param {object} [meta={}]
   * @returns {Promise<object>}
   */
  async loadAudioUrl(url, meta = {}) {
    const audioData = await loadAudioFromUrl(url);
    audioData.info = { ...audioData.info, ...meta };
    return this.setAudioData(audioData);
  }

  /**
   * Load audio from a user-uploaded File or microphone recording Blob.
   * @param {File | Blob} fileOrBlob
   * @param {object} [meta={}]
   * @returns {Promise<object>}
   */
  async loadAudioBlob(fileOrBlob, meta = {}) {
    const audioData = await loadAudioFromBlob(fileOrBlob);
    audioData.info = { ...audioData.info, ...meta };
    return this.setAudioData(audioData);
  }

  /**
   * Load audio from a raw ArrayBuffer.
   * @param {ArrayBuffer} arrayBuffer
   * @param {object} [meta={}]
   * @returns {Promise<object>}
   */
  async loadAudioArrayBuffer(arrayBuffer, meta = {}) {
    const audioData = await decodeAudioArrayBuffer(arrayBuffer);
    audioData.info = { ...audioData.info, ...meta };
    return this.setAudioData(audioData);
  }

  /**
   * Load audio directly from raw PCM Float32Array/Float64Array (e.g., Web Audio recorder).
   * @param {Float32Array | Float64Array | Array<Float32Array>} samples
   * @param {number} sampleRate
   * @param {object} [meta={}]
   * @returns {object}
   */
  loadRawPcm(samples, sampleRate, meta = {}) {
    const audioData = standardizeAudio(samples, sampleRate, { decoder: 'live-pcm' });
    audioData.info = { ...audioData.info, ...meta };
    return this.setAudioData(audioData);
  }

  /**
   * Set pre-standardized audio data and execute the pipeline.
   * @param {object} audioData
   * @returns {object}
   */
  setAudioData(audioData) {
    this.audioData = audioData;
    this.params.inspectDigitIndex = null;
    this._invalidateFrom(2);
    return this.recompute();
  }

  /**
   * Update one or more live parameters (e.g., from UI sliders) and recompute
   * only the affected downstream stages.
   *
   * @param {Partial<typeof DEFAULT_PIPELINE_PARAMS>} patch
   * @returns {object | null}
   */
  updateParams(patch) {
    this.params = { ...this.params, ...patch };
    if (!this.audioData || !this.modelBundle) {
      return null;
    }
    return this.recompute();
  }

  /**
   * Reset all DSP & VAD sliders back to the exact trained model defaults.
   * @returns {object | null}
   */
  resetParams() {
    this.params = getDefaultParamsFromBundle(this.modelBundle);
    if (!this.audioData || !this.modelBundle) {
      return null;
    }
    return this.recompute();
  }

  /**
   * Switch which digit's 7-state Bakis HMM is shown in Stage 5 (`null` = winner).
   * Instant (<0.1 ms) using cached forward pass outputs.
   *
   * @param {number | null} digitIndex
   * @returns {object | null}
   */
  setInspectDigit(digitIndex) {
    this.params = { ...this.params, inspectDigitIndex: digitIndex };
    if (!this.result || !this.modelBundle || !this._cache.inference) {
      return null;
    }
    const targetIdx = (digitIndex === null || digitIndex === undefined)
      ? this._cache.inference.predIndex
      : digitIndex;
    const updatedInf = switchInspectedModel(this.modelBundle, this._cache.inference, targetIdx);
    this._cache.inference = updatedInf;
    this.result = {
      ...this.result,
      params: { ...this.params },
      stage5: {
        ...updatedInf,
        models: this.modelBundle.models,
        persianLabels: this.modelBundle.persianLabels,
        persianDigits: this.modelBundle.persianDigits
      }
    };
    this._emit();
    return this.result;
  }

  /**
   * Helper for Stage 5 K=8 GMM hover/click curve evaluation.
   */
  evaluateStateGmm1D(stateIndex, featureDim = 0, options = {}) {
    if (!this.result?.stage5?.selectedModel) return null;
    return evaluateStateGmm1D(this.result.stage5.selectedModel, stateIndex, featureDim, options);
  }

  /**
   * Create a Web Audio AudioBuffer for synchronized playback of any stage's audio:
   *   'raw' | 'denoised' | 'trimmed'
   *
   * @param {AudioContext} audioContext
   * @param {'raw' | 'denoised' | 'trimmed'} [stage='raw']
   * @returns {AudioBuffer | null}
   */
  createPlaybackBuffer(audioContext, stage = 'raw') {
    if (!this.result) return null;
    const fs = this.result.sampleRate;
    let wave;
    if (stage === 'trimmed') {
      wave = this.result.stage3.trimmedWaveform;
    } else if (stage === 'denoised') {
      wave = this.result.stage2.preVadWaveform;
    } else {
      wave = this.result.stage1.normalizedWaveform;
    }
    return waveformToAudioBuffer(audioContext, wave, fs);
  }

  /**
   * Run incremental stage-cached recomputation and notify subscribers.
   * @returns {object}
   */
  recompute() {
    if (!this.modelBundle) {
      throw new Error('AsrPipelineController: call init() before running the pipeline.');
    }
    if (!this.audioData) {
      throw new Error('AsrPipelineController: no audio loaded.');
    }

    const t0 = performance.now();
    const fs = this.audioData.sampleRate ?? DEFAULT_TARGET_FS;
    const rawWaveform = this.audioData.waveform;
    const displayWaveform = this.audioData.normalizedWaveform ?? peakNormalize(rawWaveform);
    const p = this.params;
    const c = this._cache;

    // Stage 2a: Pre-emphasis
    const key2a = `${p.alpha}`;
    if (c.stage2aKey !== key2a) {
      c.preEmphasisResponse = computePreemphasisResponse(p.alpha, fs, 257);
      c.preEmphasized = p.alpha > 0
        ? applyPreemphasis(rawWaveform, p.alpha)
        : new Float64Array(rawWaveform);
      c.stage2aKey = key2a;
      c.stage2bKey = '';
      c.stage3Key = '';
      c.stage4Key = '';
      c.stage5Key = '';
    }

    // Stage 2b: Spectral Subtraction
    const key2b = `${key2a}|${p.specsubEnabled}|${p.oversub}|${p.spectralFloor}`;
    if (c.stage2bKey !== key2b) {
      c.specsub = applySpectralSubtraction(c.preEmphasized, fs, {
        enabled: p.specsubEnabled,
        oversub: p.oversub,
        spectralFloor: p.spectralFloor
      });
      c.preVadNormalized = peakNormalize(c.specsub.waveform, DEFAULT_SPECSUB_CONFIG.peakEps);
      c.stage2bKey = key2b;
      c.stage3Key = '';
      c.stage4Key = '';
      c.stage5Key = '';
    }

    // Stage 3: Dominant-Island Energy + ZCR VAD
    const key3 = `${key2b}|${p.vadEnabled}|${p.minVadDb}|${p.snrMarginDb}|${p.maxVadDb}|${p.zcrThresh}|${p.hangoverFrames}`;
    if (c.stage3Key !== key3) {
      c.vad = trimSilenceVad(c.preVadNormalized, fs, {
        enabled: p.vadEnabled,
        energyThreshDb: p.minVadDb,
        snrMarginDb: p.snrMarginDb,
        maxEnergyThreshDb: p.maxVadDb,
        zcrThresh: p.zcrThresh,
        hangoverFrames: p.hangoverFrames
      });
      c.trimmedNormalized = peakNormalize(c.vad.waveform, DEFAULT_VAD_CONFIG.peakEps);
      c.stage3Key = key3;
      c.stage4Key = '';
      c.stage5Key = '';
    }

    // Stage 4: MFCC + Delta + Delta-Delta + CMVN
    const key4 = `${key3}|${p.cmvnEnabled}`;
    if (c.stage4Key !== key4) {
      c.mfcc = extractMfccFeatures(c.trimmedNormalized, fs, {
        cmvnEnabled: p.cmvnEnabled
      });
      c.stage4Key = key4;
      c.stage5Key = '';
    }

    // Stage 5: GMM-HMM Classification + Viterbi + Posteriors
    const key5 = `${key4}`;
    if (c.stage5Key !== key5) {
      c.inference = classifyUtterance(this.modelBundle, c.mfcc.features, {
        inspectDigitIndex: p.inspectDigitIndex
      });
      c.stage5Key = key5;
    } else if (p.inspectDigitIndex !== null && p.inspectDigitIndex !== c.inference.selectedModelIndex) {
      c.inference = switchInspectedModel(this.modelBundle, c.inference, p.inspectDigitIndex);
    }

    const computeMs = performance.now() - t0;

    this.result = {
      sampleRate: fs,
      params: { ...p },
      computeMs,
      stage1: {
        waveform: rawWaveform,
        normalizedWaveform: displayWaveform,
        sampleRate: fs,
        durationSec: rawWaveform.length / Math.max(fs, 1e-12),
        numSamples: rawWaveform.length,
        info: this.audioData.info ?? {}
      },
      stage2: {
        preEmphasisResponse: c.preEmphasisResponse,
        preEmphasizedWaveform: c.preEmphasized,
        denoisedWaveform: c.specsub.waveform,
        preVadWaveform: c.preVadNormalized,
        freqsHz: c.specsub.freqsHz,
        noisePsd: c.specsub.noisePsd,
        noisePsdDb: c.specsub.noisePsdDb,
        beforePsd: c.specsub.beforePsd,
        beforePsdDb: c.specsub.beforePsdDb,
        afterPsd: c.specsub.afterPsd,
        afterPsdDb: c.specsub.afterPsdDb,
        info: c.specsub.info
      },
      stage3: {
        inputWaveform: c.preVadNormalized,
        trimmedWaveform: c.trimmedNormalized,
        frameDb: c.vad.frameDb,
        frameZcr: c.vad.frameZcr,
        frameTimesSec: c.vad.frameTimesSec,
        effThreshDb: c.vad.effThreshDb,
        noiseDb: c.vad.noiseDb,
        unvoicedDbFloor: c.vad.unvoicedDbFloor,
        energyMask: c.vad.energyMask,
        coreMask: c.vad.coreMask,
        activeMask: c.vad.activeMask,
        zcrExtendedMask: c.vad.zcrExtendedMask,
        startFrame: c.vad.startFrame,
        endFrame: c.vad.endFrame,
        startSample: c.vad.startSample,
        endSample: c.vad.endSample,
        info: c.vad.info
      },
      stage4: {
        trimmedWaveform: c.trimmedNormalized,
        features: c.mfcc.features,
        rawFeatures: c.mfcc.rawFeatures,
        powSpec: c.mfcc.powSpec,
        powSpecDb: c.mfcc.powSpecDb,
        melFilterbank: c.mfcc.melFilterbank,
        melCenterFreqsHz: c.mfcc.melCenterFreqsHz,
        melBandEdgesHz: c.mfcc.melBandEdgesHz,
        melEnergies: c.mfcc.melEnergies,
        logMel: c.mfcc.logMel,
        freqsHz: c.mfcc.freqsHz,
        frameTimesSec: c.mfcc.frameTimesSec,
        frameStartsSample: c.mfcc.frameStartsSample,
        window: c.mfcc.window,
        numFrames: c.mfcc.numFrames,
        featDim: c.mfcc.featDim,
        info: c.mfcc.info
      },
      stage5: {
        ...c.inference,
        models: this.modelBundle.models,
        persianLabels: this.modelBundle.persianLabels,
        persianDigits: this.modelBundle.persianDigits
      }
    };

    this._emit();
    return this.result;
  }

  getResult() {
    return this.result;
  }

  getParams() {
    return { ...this.params };
  }
}

export {
  decodeAudioArrayBuffer,
  loadAudioFromUrl,
  loadAudioFromBlob,
  standardizeAudio,
  waveformToAudioBuffer,
  loadModelBundle,
  evaluateStateGmm1D
};
