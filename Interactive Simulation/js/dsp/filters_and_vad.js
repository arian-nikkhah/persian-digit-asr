/**
 * filters_and_vad.js
 * Exact JavaScript port of ASR.AI MATLAB R2024a preprocessing DSP stages:
 *   1. First-order high-pass pre-emphasis + analytic frequency response |H(e^{jw})|
 *   2. Fast cached Radix-2 Cooley-Tukey FFT & IFFT (exact 64-bit IEEE float)
 *   3. Pre-VAD STFT power spectral subtraction with WOLA synthesis
 *   4. Dominant-island adaptive Energy + ZCR Voice Activity Detection (VAD)
 *
 * Matches:
 *   - src/preprocessing/apply_preemphasis.m
 *   - src/preprocessing/apply_spectral_subtraction.m
 *   - src/preprocessing/trim_silence_vad.m
 */

export const DEFAULT_PREEMPHASIS_ALPHA = 0.97;

export const DEFAULT_SPECSUB_CONFIG = Object.freeze({
  enabled: true,
  frameMs: 25,
  hopMs: 10,
  nfft: 512,
  noiseQuantile: 0.20,
  oversub: 1.5,
  spectralFloor: 0.05,
  fminHz: 120,
  fmaxHz: 7200,
  peakEps: 1e-8
});

export const DEFAULT_VAD_CONFIG = Object.freeze({
  enabled: true,
  frameMs: 25,
  hopMs: 10,
  energyThreshDb: -38,
  noisePercentile: 15,
  snrMarginDb: 10,
  maxEnergyThreshDb: -10,
  minActiveFrames: 3,
  gapBridgeFrames: 12,
  dominantIslandOnly: true,
  zcrThresh: 0.18,
  unvoicedEnergyThreshDb: -50,
  zcrMaxExtendFrames: 15,
  hangoverFrames: 6,
  minSpeechSec: 0.12,
  peakEps: 1e-8
});

// ---------------------------------------------------------------------------
// Fast Cached Radix-2 FFT / IFFT & Window Utilities
// ---------------------------------------------------------------------------

const fftPlanCache = new Map();
const hammingCache = new Map();

/**
 * Smallest power of two >= n.
 * @param {number} n
 * @returns {number}
 */
export function nextPowerOfTwo(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function getFftPlan(n) {
  let plan = fftPlanCache.get(n);
  if (plan) return plan;

  if ((n & (n - 1)) !== 0 || n < 2) {
    throw new Error(`FFT size must be a power of 2 >= 2, got ${n}`);
  }

  const bits = Math.round(Math.log2(n));
  const bitRev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>>= 1;
    }
    bitRev[i] = r;
  }

  const half = n >> 1;
  const cosTable = new Float64Array(half);
  const sinTable = new Float64Array(half);
  const angleStep = (-2.0 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    const theta = angleStep * k;
    cosTable[k] = Math.cos(theta);
    sinTable[k] = Math.sin(theta);
  }

  plan = { n, bitRev, cosTable, sinTable };
  fftPlanCache.set(n, plan);
  return plan;
}

/**
 * In-place Radix-2 Cooley-Tukey FFT.
 * Computes X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N).
 *
 * @param {Float64Array} re - Real part (length N, power of 2), modified in place
 * @param {Float64Array} im - Imaginary part (length N, power of 2), modified in place
 */
export function fftRadix2(re, im) {
  const n = re.length;
  const { bitRev, cosTable, sinTable } = getFftPlan(n);

  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (j > i) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }

  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const tableStep = n / size;
    for (let i = 0; i < n; i += size) {
      let k = 0;
      for (let j = i; j < i + halfSize; j++) {
        const wr = cosTable[k];
        const wi = sinTable[k];
        const j2 = j + halfSize;
        const tpre = re[j2] * wr - im[j2] * wi;
        const tpim = re[j2] * wi + im[j2] * wr;
        re[j2] = re[j] - tpre;
        im[j2] = im[j] - tpim;
        re[j] += tpre;
        im[j] += tpim;
        k += tableStep;
      }
    }
  }
}

/**
 * In-place Radix-2 Inverse FFT (scaled by 1/N).
 * Exact conjugate identity: IFFT(X) = conj(FFT(conj(X))) / N.
 *
 * @param {Float64Array} re - Real part (length N), modified in place
 * @param {Float64Array} im - Imaginary part (length N), modified in place
 */
export function ifftRadix2(re, im) {
  const n = re.length;
  for (let i = 0; i < n; i++) {
    im[i] = -im[i];
  }
  fftRadix2(re, im);
  const invN = 1.0 / n;
  for (let i = 0; i < n; i++) {
    re[i] *= invN;
    im[i] = -im[i] * invN;
  }
}

/**
 * Periodic Hamming window matching MATLAB `hamming(L, 'periodic')`:
 *   w[n] = 0.54 - 0.46 * cos(2 * pi * n / L), n = 0..L-1
 *
 * @param {number} length
 * @returns {Float64Array}
 */
export function hammingPeriodic(length) {
  let win = hammingCache.get(length);
  if (win) return win;

  win = new Float64Array(length);
  const scale = (2.0 * Math.PI) / length;
  for (let n = 0; n < length; n++) {
    win[n] = 0.54 - 0.46 * Math.cos(scale * n);
  }
  hammingCache.set(length, win);
  return win;
}

/**
 * MATLAB-compatible percentile (`prctile(values, p)`).
 * Maps bin centers to `100 * (k + 0.5) / N` with linear interpolation.
 *
 * @param {Float64Array | number[]} values
 * @param {number} p - Percentile in [0, 100]
 * @returns {number}
 */
export function matlabPrctile(values, p) {
  const n = values.length;
  if (n === 0) return NaN;
  if (n === 1) return values[0];

  const sorted = Float64Array.from(values);
  sorted.sort();

  const pos = (p / 100.0) * n - 0.5;
  if (pos <= 0) return sorted[0];
  if (pos >= n - 1) return sorted[n - 1];

  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/**
 * Peak-normalize a waveform to [-1, 1] matching MATLAB `preprocess_utterance.m`.
 *
 * @param {Float64Array} x
 * @param {number} [peakEps=1e-8]
 * @returns {Float64Array}
 */
export function peakNormalize(x, peakEps = 1e-8) {
  const n = x.length;
  const out = new Float64Array(n);
  if (n === 0) return out;

  let peak = 0.0;
  for (let i = 0; i < n; i++) {
    const av = Math.abs(x[i]);
    if (av > peak) peak = av;
  }

  if (peak > peakEps) {
    const inv = 1.0 / peak;
    for (let i = 0; i < n; i++) {
      out[i] = x[i] * inv;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. Pre-Emphasis Filter & Analytic Frequency Response
// ---------------------------------------------------------------------------

/**
 * Apply first-order high-pass pre-emphasis filter:
 *   y[0] = x[0]
 *   y[n] = x[n] - alpha * x[n - 1]  for n >= 1
 *
 * @param {Float64Array | Float32Array} x
 * @param {number} [alpha=0.97]
 * @returns {Float64Array}
 */
export function applyPreemphasis(x, alpha = DEFAULT_PREEMPHASIS_ALPHA) {
  const n = x.length;
  const y = new Float64Array(n);
  if (n === 0) return y;

  const a = Math.max(0.0, Math.min(0.9999, Number(alpha)));
  if (a <= 0.0) {
    for (let i = 0; i < n; i++) {
      y[i] = Number.isFinite(x[i]) ? x[i] : 0.0;
    }
    return y;
  }

  let prev = Number.isFinite(x[0]) ? x[0] : 0.0;
  y[0] = prev;
  for (let i = 1; i < n; i++) {
    const cur = Number.isFinite(x[i]) ? x[i] : 0.0;
    const val = cur - a * prev;
    y[i] = Number.isFinite(val) ? val : 0.0;
    prev = cur;
  }
  return y;
}

/**
 * Analytic frequency response of H(z) = 1 - alpha * z^{-1} across [0, fs/2].
 *
 * |H(e^{jw})| = sqrt(1 + alpha^2 - 2 * alpha * cos(w)), w = 2*pi*f/fs.
 *
 * @param {number} [alpha=0.97]
 * @param {number} [fs=16000]
 * @param {number} [numPoints=257]
 * @returns {{
 *   alpha: number,
 *   sampleRate: number,
 *   freqsHz: Float64Array,
 *   magnitude: Float64Array,
 *   magnitudeDb: Float64Array,
 *   phaseRad: Float64Array
 * }}
 */
export function computePreemphasisResponse(alpha = DEFAULT_PREEMPHASIS_ALPHA, fs = 16000, numPoints = 257) {
  const a = Math.max(0.0, Math.min(0.9999, Number(alpha)));
  const freqsHz = new Float64Array(numPoints);
  const magnitude = new Float64Array(numPoints);
  const magnitudeDb = new Float64Array(numPoints);
  const phaseRad = new Float64Array(numPoints);

  const nyquist = fs * 0.5;
  const denom = Math.max(1, numPoints - 1);
  const onePlusA2 = 1.0 + a * a;
  const twoA = 2.0 * a;

  for (let k = 0; k < numPoints; k++) {
    const f = (k / denom) * nyquist;
    const w = (2.0 * Math.PI * f) / fs;
    const cosW = Math.cos(w);
    const sinW = Math.sin(w);
    const mag = Math.sqrt(Math.max(0.0, onePlusA2 - twoA * cosW));
    freqsHz[k] = f;
    magnitude[k] = mag;
    magnitudeDb[k] = 20.0 * Math.log10(Math.max(mag, 1e-12));
    phaseRad[k] = Math.atan2(a * sinW, 1.0 - a * cosW);
  }

  return {
    alpha: a,
    sampleRate: fs,
    freqsHz,
    magnitude,
    magnitudeDb,
    phaseRad
  };
}

// ---------------------------------------------------------------------------
// 2. Pre-VAD STFT Power Spectral Subtraction (WOLA)
// ---------------------------------------------------------------------------

/**
 * Exact port of MATLAB `apply_spectral_subtraction.m`.
 * Estimates stationary noise PSD from quietest `noiseQuantile` frames in
 * [fminHz, fmaxHz], applies power spectral subtraction with `oversub` and
 * `spectralFloor`, and reconstructs via Weighted Overlap-Add (WOLA).
 *
 * Also returns frequency axis, estimated noise PSD, and average pre/post
 * power spectra (linear & dB) for real-time Stage 2 visualization.
 *
 * @param {Float64Array} x
 * @param {number} [fs=16000]
 * @param {object} [userCfg={}]
 * @returns {{
 *   waveform: Float64Array,
 *   freqsHz: Float64Array,
 *   noisePsd: Float64Array,
 *   noisePsdDb: Float64Array,
 *   beforePsd: Float64Array,
 *   beforePsdDb: Float64Array,
 *   afterPsd: Float64Array,
 *   afterPsdDb: Float64Array,
 *   info: object
 * }}
 */
export function applySpectralSubtraction(x, fs = 16000, userCfg = {}) {
  const cfg = { ...DEFAULT_SPECSUB_CONFIG, ...userCfg };
  const nSamples = x.length;
  const frameLen = Math.max(2, Math.round(cfg.frameMs * 1e-3 * fs));
  const hopLen = Math.max(1, Math.round(cfg.hopMs * 1e-3 * fs));
  const nfft = Math.max(cfg.nfft, nextPowerOfTwo(frameLen));
  const numBins = (nfft >> 1) + 1;

  const freqsHz = new Float64Array(numBins);
  const df = fs / nfft;
  for (let b = 0; b < numBins; b++) {
    freqsHz[b] = b * df;
  }

  // Compute signal peak and clean non-finite values
  const cleanX = new Float64Array(nSamples);
  let peak = 0.0;
  for (let i = 0; i < nSamples; i++) {
    const v = Number.isFinite(x[i]) ? x[i] : 0.0;
    cleanX[i] = v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }

  const emptySpec = () => new Float64Array(numBins);
  const emptyDb = () => new Float64Array(numBins).fill(-120);

  if (!cfg.enabled || nSamples < frameLen || peak <= cfg.peakEps) {
    return {
      waveform: cleanX,
      freqsHz,
      noisePsd: emptySpec(),
      noisePsdDb: emptyDb(),
      beforePsd: emptySpec(),
      beforePsdDb: emptyDb(),
      afterPsd: emptySpec(),
      afterPsdDb: emptyDb(),
      info: {
        enabled: Boolean(cfg.enabled),
        applied: false,
        numFrames: 0,
        noiseFramesUsed: 0,
        oversub: cfg.oversub,
        spectralFloor: cfg.spectralFloor,
        estSnrDb: 0.0,
        frameLen,
        hopLen,
        nfft
      }
    };
  }

  // Build exact MATLAB frame start indices covering 0..nSamples-1
  const frameStarts = [];
  for (let s = 0; s <= nSamples - frameLen; s += hopLen) {
    frameStarts.push(s);
  }
  if (frameStarts[frameStarts.length - 1] + frameLen < nSamples) {
    frameStarts.push(nSamples - frameLen);
  }
  const numFrames = frameStarts.length;

  const win = hammingPeriodic(frameLen);
  const winSq = new Float64Array(frameLen);
  for (let i = 0; i < frameLen; i++) {
    winSq[i] = win[i] * win[i];
  }

  // Band mask for noise-frame energy ranking
  const fmaxEff = Math.min(cfg.fmaxHz, fs * 0.5);
  const bandBins = [];
  for (let b = 0; b < numBins; b++) {
    if (freqsHz[b] >= cfg.fminHz && freqsHz[b] <= fmaxEff) {
      bandBins.push(b);
    }
  }
  if (bandBins.length === 0) {
    for (let b = 0; b < numBins; b++) bandBins.push(b);
  }

  // Store STFT spectra and one-sided power spectra per frame
  const specReAll = new Array(numFrames);
  const specImAll = new Array(numFrames);
  const powAll = new Array(numFrames);
  const bandEnergy = new Float64Array(numFrames);

  for (let m = 0; m < numFrames; m++) {
    const start = frameStarts[m];
    const re = new Float64Array(nfft);
    const im = new Float64Array(nfft);
    for (let i = 0; i < frameLen; i++) {
      re[i] = cleanX[start + i] * win[i];
    }
    fftRadix2(re, im);
    specReAll[m] = re;
    specImAll[m] = im;

    const pFrame = new Float64Array(numBins);
    for (let b = 0; b < numBins; b++) {
      pFrame[b] = re[b] * re[b] + im[b] * im[b];
    }
    powAll[m] = pFrame;

    let be = 0.0;
    for (let k = 0; k < bandBins.length; k++) {
      be += pFrame[bandBins[k]];
    }
    bandEnergy[m] = be;
  }

  // Sort frame indices ascending by band energy
  const order = new Int32Array(numFrames);
  for (let m = 0; m < numFrames; m++) order[m] = m;
  order.sort((a, b) => bandEnergy[a] - bandEnergy[b]);

  const kNoise = Math.max(1, Math.min(numFrames, Math.round(cfg.noiseQuantile * numFrames)));
  const noisePsd = new Float64Array(numBins);
  const invKNoise = 1.0 / kNoise;
  for (let k = 0; k < kNoise; k++) {
    const pFrame = powAll[order[k]];
    for (let b = 0; b < numBins; b++) {
      noisePsd[b] += pFrame[b];
    }
  }
  for (let b = 0; b < numBins; b++) {
    noisePsd[b] *= invKNoise;
  }

  // Spectral subtraction + WOLA synthesis + mean pre/post PSD accumulation
  const yAcc = new Float64Array(nSamples);
  const wAcc = new Float64Array(nSamples);
  const beforePsd = new Float64Array(numBins);
  const afterPsd = new Float64Array(numBins);
  const gainPos = new Float64Array(numBins);

  const oversub = cfg.oversub;
  const specFloor = cfg.spectralFloor;
  const ifftRe = new Float64Array(nfft);
  const ifftIm = new Float64Array(nfft);

  for (let m = 0; m < numFrames; m++) {
    const pFrame = powAll[m];
    const sRe = specReAll[m];
    const sIm = specImAll[m];

    for (let b = 0; b < numBins; b++) {
      const pVal = pFrame[b];
      const pClean = Math.max(pVal - oversub * noisePsd[b], specFloor * pVal);
      beforePsd[b] += pVal;
      afterPsd[b] += pClean;
      gainPos[b] = Math.sqrt(pClean / Math.max(pVal, 1e-16));
    }

    // Apply Hermitian-symmetric gain across all nfft bins (even nfft)
    ifftRe[0] = sRe[0] * gainPos[0];
    ifftIm[0] = sIm[0] * gainPos[0];
    const nyqBin = numBins - 1;
    ifftRe[nyqBin] = sRe[nyqBin] * gainPos[nyqBin];
    ifftIm[nyqBin] = sIm[nyqBin] * gainPos[nyqBin];

    for (let b = 1; b < nyqBin; b++) {
      const g = gainPos[b];
      ifftRe[b] = sRe[b] * g;
      ifftIm[b] = sIm[b] * g;
      const mirror = nfft - b;
      ifftRe[mirror] = sRe[mirror] * g;
      ifftIm[mirror] = sIm[mirror] * g;
    }

    ifftRadix2(ifftRe, ifftIm);

    const start = frameStarts[m];
    for (let i = 0; i < frameLen; i++) {
      const idx = start + i;
      yAcc[idx] += ifftRe[i] * win[i];
      wAcc[idx] += winSq[i];
    }
  }

  const y = new Float64Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    const val = yAcc[i] / Math.max(wAcc[i], 1e-8);
    y[i] = Number.isFinite(val) ? val : 0.0;
  }

  // Average spectra for visualization (10 * log10(PSD / nfft))
  const invFrames = 1.0 / numFrames;
  const noisePsdDb = new Float64Array(numBins);
  const beforePsdDb = new Float64Array(numBins);
  const afterPsdDb = new Float64Array(numBins);

  for (let b = 0; b < numBins; b++) {
    beforePsd[b] *= invFrames;
    afterPsd[b] *= invFrames;
    noisePsdDb[b] = 10.0 * Math.log10(Math.max(noisePsd[b] / nfft, 1e-16));
    beforePsdDb[b] = 10.0 * Math.log10(Math.max(beforePsd[b] / nfft, 1e-16));
    afterPsdDb[b] = 10.0 * Math.log10(Math.max(afterPsd[b] / nfft, 1e-16));
  }

  // Estimated SNR matching MATLAB lines 112-119
  const kTop = Math.max(1, Math.round(0.15 * numFrames));
  let speechPow = 0.0;
  for (let k = numFrames - kTop; k < numFrames; k++) {
    speechPow += bandEnergy[order[k]];
  }
  speechPow /= kTop;

  let noisePow = 0.0;
  for (let k = 0; k < kNoise; k++) {
    noisePow += bandEnergy[order[k]];
  }
  noisePow /= kNoise;

  const estSnrDb = 10.0 * Math.log10(Math.max(speechPow, 1e-16) / Math.max(noisePow, 1e-16));

  return {
    waveform: y,
    freqsHz,
    noisePsd,
    noisePsdDb,
    beforePsd,
    beforePsdDb,
    afterPsd,
    afterPsdDb,
    info: {
      enabled: true,
      applied: true,
      numFrames,
      noiseFramesUsed: kNoise,
      oversub,
      spectralFloor: specFloor,
      estSnrDb,
      frameLen,
      hopLen,
      nfft
    }
  };
}

// ---------------------------------------------------------------------------
// 3. Dominant-Island Adaptive Energy + ZCR VAD
// ---------------------------------------------------------------------------

function keepMinRunLength(mask, minRun) {
  const n = mask.length;
  const out = new Uint8Array(n);
  if (minRun <= 1) {
    out.set(mask);
    return out;
  }

  let i = 0;
  while (i < n) {
    if (!mask[i]) {
      i++;
      continue;
    }
    const start = i;
    while (i < n && mask[i]) i++;
    const len = i - start;
    if (len >= minRun) {
      for (let k = start; k < i; k++) out[k] = 1;
    }
  }
  return out;
}

function bridgeShortGaps(mask, maxGap) {
  const n = mask.length;
  const out = new Uint8Array(mask);
  if (maxGap <= 0) return out;

  let prevTrue = -1;
  for (let i = 0; i < n; i++) {
    if (out[i]) {
      if (prevTrue >= 0) {
        const gap = i - prevTrue - 1;
        if (gap > 0 && gap <= maxGap) {
          for (let k = prevTrue + 1; k < i; k++) out[k] = 1;
        }
      }
      prevTrue = i;
    }
  }
  return out;
}

function selectDominantIsland(mask, frameEnergy) {
  const n = mask.length;
  let bestEnergy = -Infinity;
  let bestStart = 0;
  let bestEnd = n - 1;

  let i = 0;
  while (i < n) {
    if (!mask[i]) {
      i++;
      continue;
    }
    const start = i;
    let energy = 0.0;
    while (i < n && mask[i]) {
      energy += frameEnergy[i];
      i++;
    }
    const end = i - 1;
    if (energy > bestEnergy) {
      bestEnergy = energy;
      bestStart = start;
      bestEnd = end;
    }
  }
  return { firstIdx: bestStart, lastIdx: bestEnd };
}

/**
 * Exact port of MATLAB `trim_silence_vad.m`.
 *
 * Returns trimmed waveform plus full frame-level energy (dB), ZCR, adaptive
 * threshold, active/core/ZCR masks, and 0-based sample bounds `[startSample, endSample)`
 * (plus 1-based MATLAB sample bounds in `info.matlabStartSample` / `info.matlabEndSample`).
 *
 * @param {Float64Array} x
 * @param {number} [fs=16000]
 * @param {object} [userCfg={}]
 * @returns {{
 *   waveform: Float64Array,
 *   frameDb: Float64Array,
 *   frameZcr: Float64Array,
 *   frameTimesSec: Float64Array,
 *   effThreshDb: number,
 *   noiseDb: number,
 *   unvoicedDbFloor: number,
 *   energyMask: Uint8Array,
 *   coreMask: Uint8Array,
 *   activeMask: Uint8Array,
 *   zcrExtendedMask: Uint8Array,
 *   startFrame: number,
 *   endFrame: number,
 *   startSample: number,
 *   endSample: number,
 *   info: object
 * }}
 */
export function trimSilenceVad(x, fs = 16000, userCfg = {}) {
  const cfg = { ...DEFAULT_VAD_CONFIG, ...userCfg };
  const nSamples = x.length;
  const frameLen = Math.max(2, Math.round(cfg.frameMs * 1e-3 * fs));
  const hopLen = Math.max(1, Math.round(cfg.hopMs * 1e-3 * fs));
  const minSpeechSamples = Math.max(frameLen, Math.round(cfg.minSpeechSec * fs));

  const cleanX = new Float64Array(nSamples);
  let peak = 0.0;
  for (let i = 0; i < nSamples; i++) {
    const v = Number.isFinite(x[i]) ? x[i] : 0.0;
    cleanX[i] = v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }

  const makeFallbackResult = (reason, extra = {}) => ({
    waveform: cleanX,
    frameDb: extra.frameDb ?? new Float64Array(0),
    frameZcr: extra.frameZcr ?? new Float64Array(0),
    frameTimesSec: extra.frameTimesSec ?? new Float64Array(0),
    effThreshDb: extra.effThreshDb ?? cfg.energyThreshDb,
    noiseDb: extra.noiseDb ?? -60,
    unvoicedDbFloor: extra.unvoicedDbFloor ?? cfg.unvoicedEnergyThreshDb,
    energyMask: extra.energyMask ?? new Uint8Array(0),
    coreMask: extra.coreMask ?? new Uint8Array(0),
    activeMask: extra.activeMask ?? new Uint8Array(extra.numFrames ?? 0).fill(1),
    zcrExtendedMask: extra.zcrExtendedMask ?? new Uint8Array(extra.numFrames ?? 0),
    startFrame: 0,
    endFrame: Math.max(0, (extra.numFrames ?? 1) - 1),
    startSample: 0,
    endSample: nSamples,
    info: {
      enabled: Boolean(cfg.enabled),
      numFrames: extra.numFrames ?? 0,
      origSamples: nSamples,
      trimmedSamples: nSamples,
      origDurationSec: nSamples / Math.max(fs, 1e-12),
      trimmedDurationSec: nSamples / Math.max(fs, 1e-12),
      startFrame: 0,
      endFrame: Math.max(0, (extra.numFrames ?? 1) - 1),
      coreStartFrame: 0,
      coreEndFrame: Math.max(0, (extra.numFrames ?? 1) - 1),
      startSample: 0,
      endSample: nSamples,
      matlabStartSample: 1,
      matlabEndSample: nSamples,
      effThreshDb: extra.effThreshDb ?? cfg.energyThreshDb,
      noiseDb: extra.noiseDb ?? -60,
      usedFallback: reason !== '',
      fallbackReason: reason
    }
  });

  if (!cfg.enabled || nSamples === 0) {
    return makeFallbackResult('');
  }
  if (nSamples < frameLen || peak <= cfg.peakEps) {
    return makeFallbackResult('too_short_or_silent');
  }

  const numFrames = Math.floor((nSamples - frameLen) / hopLen) + 1;
  const frameRms = new Float64Array(numFrames);
  const frameEnergy = new Float64Array(numFrames);
  const frameZcr = new Float64Array(numFrames);
  const frameTimesSec = new Float64Array(numFrames);

  let refRms = 0.0;
  const invFrameLen = 1.0 / frameLen;
  const invZcrDenom = 1.0 / Math.max(frameLen - 1, 1);

  for (let m = 0; m < numFrames; m++) {
    const start = m * hopLen;
    let sumSq = 0.0;
    let zc = 0;
    let prevSign = cleanX[start] >= 0 ? 1 : 0;
    sumSq += cleanX[start] * cleanX[start];

    for (let i = 1; i < frameLen; i++) {
      const v = cleanX[start + i];
      sumSq += v * v;
      const sign = v >= 0 ? 1 : 0;
      if (sign !== prevSign) zc++;
      prevSign = sign;
    }

    const rms = Math.sqrt(sumSq * invFrameLen + 1e-16);
    frameRms[m] = rms;
    frameEnergy[m] = rms * rms;
    if (rms > refRms) refRms = rms;
    frameZcr[m] = zc * invZcrDenom;
    frameTimesSec[m] = (start + frameLen * 0.5) / fs;
  }

  const frameDb = new Float64Array(numFrames);
  const refSafe = Math.max(refRms, 1e-16);
  for (let m = 0; m < numFrames; m++) {
    frameDb[m] = 20.0 * Math.log10(frameRms[m] / refSafe);
  }

  // Stage 1: Adaptive noise-floor-aware energy threshold
  const noiseDb = matlabPrctile(frameDb, cfg.noisePercentile);
  let effThreshDb = Math.max(cfg.energyThreshDb, noiseDb + cfg.snrMarginDb);
  if (Number.isFinite(cfg.maxEnergyThreshDb)) {
    effThreshDb = Math.min(effThreshDb, cfg.maxEnergyThreshDb);
  }

  const energyMask = new Uint8Array(numFrames);
  let anyEnergy = false;
  for (let m = 0; m < numFrames; m++) {
    if (frameDb[m] >= effThreshDb) {
      energyMask[m] = 1;
      anyEnergy = true;
    }
  }

  const minRun = Math.max(1, Math.round(cfg.minActiveFrames));
  let coreMask = keepMinRunLength(energyMask, minRun);
  let anyCore = false;
  for (let m = 0; m < numFrames; m++) {
    if (coreMask[m]) { anyCore = true; break; }
  }
  if (!anyCore && anyEnergy) {
    coreMask = new Uint8Array(energyMask);
    anyCore = true;
  }

  if (!anyCore) {
    return makeFallbackResult('no_active_frames', {
      numFrames, frameDb, frameZcr, frameTimesSec, effThreshDb, noiseDb, energyMask, coreMask
    });
  }

  // Bridge short internal silence/stop-closure gaps
  const gapBridge = Math.max(0, Math.round(cfg.gapBridgeFrames));
  if (gapBridge > 0) {
    coreMask = bridgeShortGaps(coreMask, gapBridge);
  }

  // Select dominant (highest total linear energy) island or full outer span
  let firstIdx = 0;
  let lastIdx = numFrames - 1;
  if (cfg.dominantIslandOnly) {
    const dom = selectDominantIsland(coreMask, frameEnergy);
    firstIdx = dom.firstIdx;
    lastIdx = dom.lastIdx;
  } else {
    for (let m = 0; m < numFrames; m++) {
      if (coreMask[m]) { firstIdx = m; break; }
    }
    for (let m = numFrames - 1; m >= 0; m--) {
      if (coreMask[m]) { lastIdx = m; break; }
    }
  }

  const coreStartFrame = firstIdx;
  const coreEndFrame = lastIdx;

  // Stage 2: Outward ZCR endpoint expansion for weak unvoiced fricatives
  const unvoicedDbFloor = Math.max(cfg.unvoicedEnergyThreshDb, effThreshDb - 12.0);
  const maxExtend = Math.max(0, Math.round(cfg.zcrMaxExtendFrames));
  const zcrExtendedMask = new Uint8Array(numFrames);

  let extSteps = 0;
  while (firstIdx > 0 && extSteps < maxExtend) {
    const prevIdx = firstIdx - 1;
    if (frameZcr[prevIdx] >= cfg.zcrThresh && frameDb[prevIdx] >= unvoicedDbFloor) {
      firstIdx = prevIdx;
      zcrExtendedMask[prevIdx] = 1;
      extSteps++;
    } else {
      break;
    }
  }

  extSteps = 0;
  while (lastIdx < numFrames - 1 && extSteps < maxExtend) {
    const nextIdx = lastIdx + 1;
    if (frameZcr[nextIdx] >= cfg.zcrThresh && frameDb[nextIdx] >= unvoicedDbFloor) {
      lastIdx = nextIdx;
      zcrExtendedMask[nextIdx] = 1;
      extSteps++;
    } else {
      break;
    }
  }

  // Stage 3: Symmetric hangover margin
  const hang = Math.max(0, Math.round(cfg.hangoverFrames));
  const startFrame = Math.max(0, firstIdx - hang);
  const endFrame = Math.min(numFrames - 1, lastIdx + hang);

  // 0-based sample bounds [startSample, endSample) matching MATLAB 1-based [start_sample..end_sample]
  const startSample = startFrame * hopLen;
  const endSample = Math.min(nSamples, endFrame * hopLen + frameLen);
  const candLen = endSample - startSample;

  if (candLen < minSpeechSamples) {
    return makeFallbackResult('below_min_speech_sec', {
      numFrames, frameDb, frameZcr, frameTimesSec, effThreshDb, noiseDb, unvoicedDbFloor,
      energyMask, coreMask, zcrExtendedMask
    });
  }

  const activeMask = new Uint8Array(numFrames);
  for (let m = startFrame; m <= endFrame; m++) {
    activeMask[m] = 1;
  }

  const trimmedWaveform = cleanX.slice(startSample, endSample);

  return {
    waveform: trimmedWaveform,
    frameDb,
    frameZcr,
    frameTimesSec,
    effThreshDb,
    noiseDb,
    unvoicedDbFloor,
    energyMask,
    coreMask,
    activeMask,
    zcrExtendedMask,
    startFrame,
    endFrame,
    startSample,
    endSample,
    info: {
      enabled: true,
      numFrames,
      origSamples: nSamples,
      trimmedSamples: trimmedWaveform.length,
      origDurationSec: nSamples / Math.max(fs, 1e-12),
      trimmedDurationSec: trimmedWaveform.length / Math.max(fs, 1e-12),
      startFrame,
      endFrame,
      coreStartFrame,
      coreEndFrame,
      zcrStartFrame: firstIdx,
      zcrEndFrame: lastIdx,
      startSample,
      endSample,
      matlabStartSample: startSample + 1,
      matlabEndSample: endSample,
      effThreshDb,
      noiseDb,
      unvoicedDbFloor,
      usedFallback: false,
      fallbackReason: ''
    }
  };
}
