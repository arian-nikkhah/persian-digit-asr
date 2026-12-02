/**
 * mfcc_extractor.js
 * Exact JavaScript port of ASR.AI MATLAB R2024a `extract_mfcc_features.m`.
 *
 * Pipeline:
 *   25 ms periodic Hamming framing (10 ms hop) -> 512-pt one-sided power spectrum ->
 *   26 triangular Mel filters (120–7200 Hz) -> natural log -> ortho DCT-II (c0..c12) ->
 *   5-frame regression Delta (N=2) + Delta-Delta -> per-utterance CMVN -> [39][T].
 *
 * Also returns per-frame spectra, triangular Mel filter shapes, and per-frame
 * Mel filter activations for 60 FPS interactive scrubbing in Stage 4.
 */

import { fftRadix2, hammingPeriodic, nextPowerOfTwo } from './filters_and_vad.js';

export const DEFAULT_MFCC_CONFIG = Object.freeze({
  frameMs: 25,
  hopMs: 10,
  nfft: 512,
  numMelFilters: 26,
  fminHz: 120,
  fmaxHz: 7200,
  numCeps: 13,
  logEnergyFloor: 1e-12,
  deltaWindow: 2,
  cmvnEnabled: true,
  cmvnVarNorm: true,
  cmvnEps: 1e-8
});

const melFilterbankCache = new Map();
const dctMatrixCache = new Map();

export function hzToMel(f) {
  return 2595.0 * Math.log10(1.0 + f / 700.0);
}

export function melToHz(m) {
  return 700.0 * (Math.pow(10.0, m / 2595.0) - 1.0);
}

/**
 * Construct (and cache) the exact MATLAB triangular Mel filterbank matrix.
 * Matches `build_mel_filterbank` in `extract_mfcc_features.m`.
 *
 * @param {number} fs
 * @param {number} nfft
 * @param {number} numFilters
 * @param {number} fminHz
 * @param {number} fmaxHz
 * @returns {{
 *   filters: Float64Array[],
 *   freqsHz: Float64Array,
 *   centerFreqsHz: Float64Array,
 *   bandEdgesHz: Float64Array,
 *   numBins: number
 * }}
 */
export function buildMelFilterbank(fs, nfft, numFilters, fminHz, fmaxHz) {
  const fmaxEff = Math.min(fmaxHz, fs * 0.5);
  const key = `${fs}|${nfft}|${numFilters}|${fminHz}|${fmaxEff}`;
  const cached = melFilterbankCache.get(key);
  if (cached) return cached;

  const numBins = (nfft >> 1) + 1;
  const freqsHz = new Float64Array(numBins);
  const nyquist = fs * 0.5;
  const binDenom = Math.max(1, numBins - 1);
  for (let b = 0; b < numBins; b++) {
    freqsHz[b] = (b / binDenom) * nyquist;
  }

  const melMin = hzToMel(fminHz);
  const melMax = hzToMel(fmaxEff);
  const numPts = numFilters + 2;
  const bandEdgesHz = new Float64Array(numPts);
  for (let i = 0; i < numPts; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (numPts - 1);
    bandEdgesHz[i] = melToHz(mel);
  }

  const centerFreqsHz = new Float64Array(numFilters);
  const filters = new Array(numFilters);

  for (let m = 0; m < numFilters; m++) {
    const fLeft = bandEdgesHz[m];
    const fCenter = bandEdgesHz[m + 1];
    const fRight = bandEdgesHz[m + 2];
    centerFreqsHz[m] = fCenter;

    const h = new Float64Array(numBins);
    let rowSum = 0.0;

    if (fCenter > fLeft) {
      const invUp = 1.0 / (fCenter - fLeft);
      for (let b = 0; b < numBins; b++) {
        const f = freqsHz[b];
        if (f >= fLeft && f <= fCenter) {
          const val = (f - fLeft) * invUp;
          h[b] = val;
          rowSum += val;
        }
      }
    }

    if (fRight > fCenter) {
      const invDown = 1.0 / (fRight - fCenter);
      for (let b = 0; b < numBins; b++) {
        const f = freqsHz[b];
        if (f > fCenter && f <= fRight) {
          const val = (fRight - f) * invDown;
          h[b] = val;
          rowSum += val;
        }
      }
    }

    // Fallback to nearest FFT bin if a very narrow filter falls between bins
    if (rowSum <= 0.0) {
      let bestBin = 0;
      let bestDist = Infinity;
      for (let b = 0; b < numBins; b++) {
        const d = Math.abs(freqsHz[b] - fCenter);
        if (d < bestDist) {
          bestDist = d;
          bestBin = b;
        }
      }
      h[bestBin] = 1.0;
    }

    filters[m] = h;
  }

  const result = { filters, freqsHz, centerFreqsHz, bandEdgesHz, numBins };
  melFilterbankCache.set(key, result);
  return result;
}

/**
 * Orthogonal DCT-II transform matrix matching MATLAB `dct(log_mel)` for the
 * first `numCeps` coefficients out of `numFilters` Mel channels.
 *
 * @param {number} numCeps
 * @param {number} numFilters
 * @returns {Float64Array[]} [numCeps][numFilters]
 */
function buildOrthoDctMatrix(numCeps, numFilters) {
  const key = `${numCeps}|${numFilters}`;
  const cached = dctMatrixCache.get(key);
  if (cached) return cached;

  const mat = new Array(numCeps);
  const s0 = Math.sqrt(1.0 / numFilters);
  const sK = Math.sqrt(2.0 / numFilters);

  for (let k = 0; k < numCeps; k++) {
    const row = new Float64Array(numFilters);
    const scale = k === 0 ? s0 : sK;
    const factor = (Math.PI * k) / (2.0 * numFilters);
    for (let n = 0; n < numFilters; n++) {
      row[n] = scale * Math.cos(factor * (2 * n + 1));
    }
    mat[k] = row;
  }

  dctMatrixCache.set(key, mat);
  return mat;
}

/**
 * Regression temporal derivatives with edge replication.
 * Exact match to `compute_delta_features` in `extract_mfcc_features.m`.
 *
 * @param {Float64Array[]} feat - [D][T]
 * @param {number} halfWin - N (default 2)
 * @returns {Float64Array[]} [D][T]
 */
export function computeDeltaFeatures(feat, halfWin = 2) {
  const featDim = feat.length;
  const numFrames = featDim > 0 ? feat[0].length : 0;
  const delta = new Array(featDim);

  for (let d = 0; d < featDim; d++) {
    delta[d] = new Float64Array(numFrames);
  }

  if (numFrames <= 1 || halfWin < 1) {
    return delta;
  }

  let denom = 0.0;
  for (let n = 1; n <= halfWin; n++) {
    denom += n * n;
  }
  denom *= 2.0;
  const invDenom = 1.0 / denom;

  for (let d = 0; d < featDim; d++) {
    const src = feat[d];
    const dst = delta[d];
    for (let t = 0; t < numFrames; t++) {
      let acc = 0.0;
      for (let n = 1; n <= halfWin; n++) {
        const idxPlus = t + n < numFrames ? t + n : numFrames - 1;
        const idxMinus = t - n >= 0 ? t - n : 0;
        acc += n * (src[idxPlus] - src[idxMinus]);
      }
      dst[t] = acc * invDenom;
    }
  }

  return delta;
}

/**
 * Extract 39-dimensional CMVN-normalized MFCC + Delta + Delta-Delta features
 * plus full frame-by-frame spectral & Mel filterbank data for live scrubbing.
 *
 * @param {Float64Array} x - Preprocessed, VAD-trimmed mono waveform
 * @param {number} [fs=16000]
 * @param {object} [userCfg={}]
 * @returns {{
 *   features: Float64Array[],         // [39][T] CMVN-normalized MFCC+D+DD
 *   rawFeatures: Float64Array[],      // [39][T] pre-CMVN MFCC+D+DD
 *   powSpec: Float64Array[],          // [T][257] linear one-sided power spectrum per frame
 *   powSpecDb: Float64Array[],        // [T][257] dB power spectrum per frame
 *   melFilterbank: Float64Array[],    // [26][257] triangular Mel filter shapes
 *   melCenterFreqsHz: Float64Array,   // [26] center frequencies (Hz)
 *   melBandEdgesHz: Float64Array,     // [28] band edge frequencies (Hz)
 *   melEnergies: Float64Array[],      // [T][26] per-frame Mel energies
 *   logMel: Float64Array[],           // [T][26] per-frame natural-log Mel energies
 *   freqsHz: Float64Array,            // [257] FFT frequency axis (0..fs/2)
 *   frameTimesSec: Float64Array,      // [T] frame center times in trimmed audio (s)
 *   frameStartsSample: Int32Array,    // [T] frame start sample indices in trimmed audio
 *   window: Float64Array,             // [frameLen] 25 ms Hamming window
 *   numFrames: number,                // T
 *   featDim: number,                  // 39
 *   info: object
 * }}
 */
export function extractMfccFeatures(x, fs = 16000, userCfg = {}) {
  const cfg = { ...DEFAULT_MFCC_CONFIG, ...userCfg };
  const frameLen = Math.max(2, Math.round(cfg.frameMs * 1e-3 * fs));
  const hopLen = Math.max(1, Math.round(cfg.hopMs * 1e-3 * fs));
  const nfft = Math.max(cfg.nfft, nextPowerOfTwo(frameLen));
  const numBins = (nfft >> 1) + 1;
  const fmaxHz = Math.min(cfg.fmaxHz, fs * 0.5);

  // Clean and zero-pad if shorter than 1 frame
  const sigLen = Math.max(frameLen, x.length);
  const sig = new Float64Array(sigLen);
  for (let i = 0; i < x.length; i++) {
    sig[i] = Number.isFinite(x[i]) ? x[i] : 0.0;
  }

  const numFrames = Math.floor((sigLen - frameLen) / hopLen) + 1;
  const win = hammingPeriodic(frameLen);
  const fb = buildMelFilterbank(fs, nfft, cfg.numMelFilters, cfg.fminHz, fmaxHz);
  const dctMat = buildOrthoDctMatrix(cfg.numCeps, cfg.numMelFilters);

  const powSpec = new Array(numFrames);
  const powSpecDb = new Array(numFrames);
  const melEnergies = new Array(numFrames);
  const logMel = new Array(numFrames);
  const frameTimesSec = new Float64Array(numFrames);
  const frameStartsSample = new Int32Array(numFrames);

  const staticMfcc = new Array(cfg.numCeps);
  for (let c = 0; c < cfg.numCeps; c++) {
    staticMfcc[c] = new Float64Array(numFrames);
  }

  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const invNfft = 1.0 / nfft;
  const floor = cfg.logEnergyFloor;
  const numFilters = cfg.numMelFilters;
  const numCeps = cfg.numCeps;

  for (let t = 0; t < numFrames; t++) {
    const start = t * hopLen;
    frameStartsSample[t] = start;
    frameTimesSec[t] = (start + frameLen * 0.5) / fs;

    re.fill(0.0);
    im.fill(0.0);
    for (let i = 0; i < frameLen; i++) {
      re[i] = sig[start + i] * win[i];
    }

    fftRadix2(re, im);

    const pFrame = new Float64Array(numBins);
    const pDbFrame = new Float64Array(numBins);
    for (let b = 0; b < numBins; b++) {
      const p = (re[b] * re[b] + im[b] * im[b]) * invNfft;
      pFrame[b] = p;
      pDbFrame[b] = 10.0 * Math.log10(Math.max(p, 1e-16));
    }
    powSpec[t] = pFrame;
    powSpecDb[t] = pDbFrame;

    // Mel filterbank energies and natural log
    const melFrame = new Float64Array(numFilters);
    const logMelFrame = new Float64Array(numFilters);
    for (let m = 0; m < numFilters; m++) {
      const h = fb.filters[m];
      let e = 0.0;
      for (let b = 0; b < numBins; b++) {
        if (h[b] > 0.0) {
          e += h[b] * pFrame[b];
        }
      }
      melFrame[m] = e;
      logMelFrame[m] = Math.log(e > floor ? e : floor);
    }
    melEnergies[t] = melFrame;
    logMel[t] = logMelFrame;

    // Orthogonal DCT-II -> static MFCC c0..c12
    for (let c = 0; c < numCeps; c++) {
      const dRow = dctMat[c];
      let sum = 0.0;
      for (let m = 0; m < numFilters; m++) {
        sum += dRow[m] * logMelFrame[m];
      }
      staticMfcc[c][t] = sum;
    }
  }

  // First- and second-order regression derivatives
  const deltaMfcc = computeDeltaFeatures(staticMfcc, cfg.deltaWindow);
  const delta2Mfcc = computeDeltaFeatures(deltaMfcc, cfg.deltaWindow);

  const featDim = numCeps * 3;
  const rawFeatures = new Array(featDim);
  const features = new Array(featDim);

  for (let c = 0; c < numCeps; c++) {
    rawFeatures[c] = staticMfcc[c];
    rawFeatures[c + numCeps] = deltaMfcc[c];
    rawFeatures[c + 2 * numCeps] = delta2Mfcc[c];

    features[c] = new Float64Array(staticMfcc[c]);
    features[c + numCeps] = new Float64Array(deltaMfcc[c]);
    features[c + 2 * numCeps] = new Float64Array(delta2Mfcc[c]);
  }

  // Per-utterance CMVN (exact MATLAB `mean(feat, 2)` and unbiased `std(feat, 0, 2)`)
  let cmvnApplied = false;
  let maxAbsMean = 0.0;
  let minStd = Infinity;

  if (cfg.cmvnEnabled && numFrames > 0) {
    for (let d = 0; d < featDim; d++) {
      const row = features[d];
      let sum = 0.0;
      for (let t = 0; t < numFrames; t++) {
        sum += row[t];
      }
      const mu = sum / numFrames;
      for (let t = 0; t < numFrames; t++) {
        row[t] -= mu;
      }

      if (cfg.cmvnVarNorm && numFrames > 1) {
        let sumSq = 0.0;
        for (let t = 0; t < numFrames; t++) {
          sumSq += row[t] * row[t];
        }
        // MATLAB std(feat, 0, 2) uses N - 1 denominator
        const sigma = Math.max(Math.sqrt(sumSq / (numFrames - 1)), cfg.cmvnEps);
        const invSigma = 1.0 / sigma;
        for (let t = 0; t < numFrames; t++) {
          row[t] *= invSigma;
        }
      }
    }
    cmvnApplied = true;
  }

  // Diagnostics & finiteness guard
  for (let d = 0; d < featDim; d++) {
    const row = features[d];
    let sum = 0.0;
    for (let t = 0; t < numFrames; t++) {
      if (!Number.isFinite(row[t])) row[t] = 0.0;
      sum += row[t];
    }
    const mu = numFrames > 0 ? sum / numFrames : 0.0;
    if (Math.abs(mu) > maxAbsMean) maxAbsMean = Math.abs(mu);

    if (numFrames > 1) {
      let sq = 0.0;
      for (let t = 0; t < numFrames; t++) {
        const diff = row[t] - mu;
        sq += diff * diff;
      }
      const sd = Math.sqrt(sq / (numFrames - 1));
      if (sd < minStd) minStd = sd;
    } else {
      minStd = 0.0;
    }
  }

  return {
    features,
    rawFeatures,
    powSpec,
    powSpecDb,
    melFilterbank: fb.filters,
    melCenterFreqsHz: fb.centerFreqsHz,
    melBandEdgesHz: fb.bandEdgesHz,
    melEnergies,
    logMel,
    freqsHz: fb.freqsHz,
    frameTimesSec,
    frameStartsSample,
    window: win,
    numFrames,
    featDim,
    info: {
      numFrames,
      featDim,
      frameLen,
      hopLen,
      nfft,
      numMelFilters: numFilters,
      numCeps,
      fminHz: cfg.fminHz,
      fmaxHz,
      cmvnApplied,
      maxAbsMean,
      minStd: Number.isFinite(minStd) ? minStd : 0.0
    }
  };
}
