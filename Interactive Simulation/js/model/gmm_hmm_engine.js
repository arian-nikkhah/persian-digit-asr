/**
 * gmm_hmm_engine.js
 * Exact pure-JS log-domain Bakis GMM-HMM inference engine ported from MATLAB R2024a:
 *   - src/models/gmm_logpdf.m
 *   - src/models/forward_log.m
 *   - src/models/fb_logb.m (state posteriors gamma[S][T])
 *   - src/decision/classify_utterance.m
 *   - Exact log-domain Viterbi decoding for 7-state Bakis HMM animation
 *   - 1D Gaussian Mixture marginal evaluator for interactive K=8 state inspection
 *
 * Compatible with `assets/models/baseline_gmm_hmm.json` (where JSON `null` encodes `-Infinity`).
 */

const REALMIN = 2.2250738585072014e-308;
const LOG_2PI = Math.log(2.0 * Math.PI);

const DEFAULT_PERSIAN_LABELS = ['صفر', 'یک', 'دو', 'سه', 'چهار', 'پنج', 'شش', 'هفت', 'هشت', 'نه'];
const DEFAULT_PERSIAN_DIGITS = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹'];

/**
 * Decode JSON-serialized log-probability where `null` / `"-Inf"` represents `-Infinity`.
 * @param {number | null | string | undefined} val
 * @returns {number}
 */
function parseLogVal(val) {
  if (val === null || val === undefined || val === '-Inf' || val === '-Infinity') {
    return -Infinity;
  }
  const num = Number(val);
  return Number.isFinite(num) ? num : -Infinity;
}

/**
 * Numerically stable log-sum-exp over an array/Float64Array.
 * @param {ArrayLike<number>} arr
 * @returns {number}
 */
export function logSumExp(arr) {
  const n = arr.length;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (arr[i] > maxVal) maxVal = arr[i];
  }
  if (!Number.isFinite(maxVal)) return -Infinity;

  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    if (v > -Infinity) {
      sum += Math.exp(v - maxVal);
    }
  }
  return maxVal + Math.log(sum);
}

/**
 * Precompute fast typed arrays for a loaded `baseline_gmm_hmm.json` object.
 *
 * @param {object} rawJson
 * @returns {object} Prepared model bundle ready for real-time inference
 */
export function prepareModelBundle(rawJson) {
  if (!rawJson || !Array.isArray(rawJson.models) || rawJson.models.length === 0) {
    throw new Error('Invalid GMM-HMM model JSON: missing non-empty `models` array.');
  }

  const persianLabels = rawJson.persianLabels ?? DEFAULT_PERSIAN_LABELS;
  const persianDigits = rawJson.persianDigits ?? DEFAULT_PERSIAN_DIGITS;

  const models = rawJson.models.map((raw, idx) => {
    const S = Number(raw.numStates);
    const K = Number(raw.numMix);
    const D = Number(raw.featDim ?? (raw.gmm?.[0]?.means?.length ?? 39));
    const digit = Number(raw.digit ?? idx);

    const pi = new Float64Array(S);
    const logPi = new Float64Array(S);
    for (let s = 0; s < S; s++) {
      pi[s] = Number(raw.pi?.[s] ?? 0.0);
      if (raw.logPi && s < raw.logPi.length) {
        logPi[s] = parseLogVal(raw.logPi[s]);
      } else {
        logPi[s] = pi[s] > 0 ? Math.log(pi[s]) : -Infinity;
      }
    }

    const A = new Array(S);
    const logA = new Array(S);
    for (let i = 0; i < S; i++) {
      A[i] = new Float64Array(S);
      logA[i] = new Float64Array(S);
      for (let j = 0; j < S; j++) {
        A[i][j] = Number(raw.A?.[i]?.[j] ?? 0.0);
        if (raw.logA && raw.logA[i]) {
          logA[i][j] = parseLogVal(raw.logA[i][j]);
        } else {
          logA[i][j] = A[i][j] > 0 ? Math.log(A[i][j]) : -Infinity;
        }
      }
    }

    const gmm = new Array(S);
    for (let s = 0; s < S; s++) {
      const gs = raw.gmm[s];
      const weights = new Float64Array(K);
      const logWeights = new Float64Array(K);
      const constTerms = new Float64Array(K);

      // Keep [D][K] original orientation plus transposed [K][D] for fast unit-stride eval
      const means = new Array(D);
      const vars = new Array(D);
      for (let d = 0; d < D; d++) {
        means[d] = new Float64Array(K);
        vars[d] = new Float64Array(K);
        for (let k = 0; k < K; k++) {
          means[d][k] = Number(gs.means[d][k]);
          vars[d][k] = Math.max(Number(gs.vars[d][k]), REALMIN);
        }
      }

      const meansT = new Array(K);
      const varsT = new Array(K);
      const invVarsT = new Array(K);

      for (let k = 0; k < K; k++) {
        weights[k] = Number(gs.weights[k]);
        if (gs.logWeights && k < gs.logWeights.length) {
          logWeights[k] = parseLogVal(gs.logWeights[k]);
        } else {
          logWeights[k] = Math.log(Math.max(weights[k], REALMIN));
        }

        const mRow = new Float64Array(D);
        const vRow = new Float64Array(D);
        const ivRow = new Float64Array(D);
        let sumLogVar = 0.0;

        for (let d = 0; d < D; d++) {
          const mVal = means[d][k];
          const vVal = vars[d][k];
          mRow[d] = mVal;
          vRow[d] = vVal;
          ivRow[d] = 1.0 / vVal;
          sumLogVar += Math.log(vVal);
        }

        meansT[k] = mRow;
        varsT[k] = vRow;
        invVarsT[k] = ivRow;
        constTerms[k] = -0.5 * (D * LOG_2PI + sumLogVar);
      }

      gmm[s] = {
        numMix: K,
        featDim: D,
        weights,
        logWeights,
        constTerms,
        means,
        vars,
        meansT,
        varsT,
        invVarsT
      };
    }

    return {
      index: idx,
      digit,
      label: raw.label ?? `${digit}`,
      persianLabel: raw.persianLabel ?? persianLabels[digit] ?? `${digit}`,
      persianDigit: raw.persianDigit ?? persianDigits[digit] ?? `${digit}`,
      numStates: S,
      numMix: K,
      featDim: D,
      pi,
      logPi,
      A,
      logA,
      gmm,
      varFloor: raw.varFloor ?? 0.2,
      minWeight: raw.minWeight ?? 1e-3,
      converged: Boolean(raw.converged ?? true),
      logLikHistory: Array.isArray(raw.logLikHistory) ? Float64Array.from(raw.logLikHistory) : new Float64Array(0)
    };
  });

  return {
    schemaVersion: rawJson.schemaVersion ?? '1.0',
    modelType: rawJson.modelType ?? 'bakis_gmm_hmm',
    numClasses: models.length,
    classes: models.map((m) => m.digit),
    persianLabels: models.map((m) => m.persianLabel),
    persianDigits: models.map((m) => m.persianDigit),
    config: rawJson.config ?? null,
    models
  };
}

/**
 * Fetch and prepare `baseline_gmm_hmm.json` from a URL (or accept an already-parsed object).
 *
 * @param {string | object} [urlOrJson='assets/models/baseline_gmm_hmm.json']
 * @returns {Promise<object>}
 */
export async function loadModelBundle(urlOrJson = 'assets/models/baseline_gmm_hmm.json') {
  if (typeof urlOrJson === 'object' && urlOrJson !== null) {
    return prepareModelBundle(urlOrJson);
  }
  const resp = await fetch(urlOrJson);
  if (!resp.ok) {
    throw new Error(`Failed to load GMM-HMM model from ${urlOrJson}: HTTP ${resp.status}`);
  }
  const rawJson = await resp.json();
  return prepareModelBundle(rawJson);
}

/**
 * Evaluate diagonal-covariance GMM log-density for one HMM state across all T frames.
 * Exact port of MATLAB `gmm_logpdf.m`.
 *
 * @param {Float64Array[]} features - [D][T]
 * @param {object} gmmState - Prepared state GMM object
 * @param {boolean} [returnComp=false] - Whether to allocate & return [K][T] logComp
 * @returns {{ logEmission: Float64Array, logComp: Float64Array[] | null }}
 */
export function gmmLogPdf(features, gmmState, returnComp = false) {
  const D = gmmState.featDim;
  const K = gmmState.numMix;
  const isTransposed = features._isTransposed === true;
  const T = isTransposed ? features.length : (features.length > 0 ? features[0].length : 0);

  const logEmission = new Float64Array(T);
  const logComp = returnComp ? Array.from({ length: K }, () => new Float64Array(T)) : null;

  if (T === 0) {
    return { logEmission, logComp };
  }

  const { logWeights, constTerms, meansT, invVarsT } = gmmState;
  const compScratch = new Float64Array(K);

  for (let t = 0; t < T; t++) {
    let maxVal = -Infinity;
    for (let k = 0; k < K; k++) {
      const mRow = meansT[k];
      const ivRow = invVarsT[k];
      let quad = 0.0;

      if (isTransposed) {
        const xRow = features[t];
        for (let d = 0; d < D; d++) {
          const diff = xRow[d] - mRow[d];
          quad += diff * diff * ivRow[d];
        }
      } else {
        for (let d = 0; d < D; d++) {
          const diff = features[d][t] - mRow[d];
          quad += diff * diff * ivRow[d];
        }
      }

      const lc = logWeights[k] + constTerms[k] - 0.5 * quad;
      compScratch[k] = lc;
      if (returnComp) logComp[k][t] = lc;
      if (lc > maxVal) maxVal = lc;
    }

    if (Number.isFinite(maxVal)) {
      let sum = 0.0;
      for (let k = 0; k < K; k++) {
        const lc = compScratch[k];
        if (lc > -Infinity) {
          sum += Math.exp(lc - maxVal);
        }
      }
      logEmission[t] = maxVal + Math.log(sum);
    } else {
      logEmission[t] = -Infinity;
    }
  }

  return { logEmission, logComp };
}

function transposeFeaturesForInference(features) {
  const D = features.length;
  const T = D > 0 ? features[0].length : 0;
  const ft = new Array(T);
  for (let t = 0; t < T; t++) {
    const row = new Float64Array(D);
    for (let d = 0; d < D; d++) {
      row[d] = features[d][t];
    }
    ft[t] = row;
  }
  ft._isTransposed = true;
  return ft;
}

/**
 * Pure log-domain HMM forward pass (exact port of MATLAB `forward_log.m`),
 * additionally returning the cumulative frame-by-frame log-likelihood trace
 * `cumulativeLogLik[t] = log P(x_0..x_t | hmm)` for real-time racing score charts.
 *
 * @param {object} model - Prepared single-digit GMM-HMM
 * @param {Float64Array[]} features - [D][T] (or pre-transposed [T][D])
 * @returns {{
 *   logLik: number,
 *   avgLogLik: number,
 *   logAlpha: Float64Array[],         // [S][T]
 *   logB: Float64Array[],             // [S][T]
 *   cumulativeLogLik: Float64Array,   // [T]
 *   avgCumulativeLogLik: Float64Array // [T]
 * }}
 */
export function forwardLog(model, features) {
  const S = model.numStates;
  const T = features._isTransposed ? features.length : (features.length > 0 ? features[0].length : 0);
  if (T < 1) {
    throw new Error('forwardLog: Feature matrix must have at least 1 frame.');
  }

  const logB = new Array(S);
  for (let s = 0; s < S; s++) {
    logB[s] = gmmLogPdf(features, model.gmm[s], false).logEmission;
  }

  const { logPi, logA } = model;
  const logAlpha = Array.from({ length: S }, () => new Float64Array(T).fill(-Infinity));
  const cumulativeLogLik = new Float64Array(T);
  const avgCumulativeLogLik = new Float64Array(T);

  // Frame t = 0
  let max0 = -Infinity;
  for (let s = 0; s < S; s++) {
    const v = logPi[s] + logB[s][0];
    logAlpha[s][0] = v;
    if (v > max0) max0 = v;
  }
  if (Number.isFinite(max0)) {
    let sum0 = 0.0;
    for (let s = 0; s < S; s++) {
      const v = logAlpha[s][0];
      if (v > -Infinity) sum0 += Math.exp(v - max0);
    }
    cumulativeLogLik[0] = max0 + Math.log(sum0);
  } else {
    cumulativeLogLik[0] = -Infinity;
  }
  avgCumulativeLogLik[0] = cumulativeLogLik[0];

  // Recursion t = 1..T-1
  const colScratch = new Float64Array(S);
  for (let t = 1; t < T; t++) {
    let frameMax = -Infinity;

    for (let j = 0; j < S; j++) {
      let maxScore = -Infinity;
      for (let i = 0; i < S; i++) {
        const aPrev = logAlpha[i][t - 1];
        const tr = logA[i][j];
        const sc = (aPrev > -Infinity && tr > -Infinity) ? (aPrev + tr) : -Infinity;
        colScratch[i] = sc;
        if (sc > maxScore) maxScore = sc;
      }

      if (Number.isFinite(maxScore)) {
        let sum = 0.0;
        for (let i = 0; i < S; i++) {
          const sc = colScratch[i];
          if (sc > -Infinity) sum += Math.exp(sc - maxScore);
        }
        const val = maxScore + Math.log(sum) + logB[j][t];
        logAlpha[j][t] = val;
        if (val > frameMax) frameMax = val;
      } else {
        logAlpha[j][t] = -Infinity;
      }
    }

    if (Number.isFinite(frameMax)) {
      let sumEnd = 0.0;
      for (let s = 0; s < S; s++) {
        const v = logAlpha[s][t];
        if (v > -Infinity) sumEnd += Math.exp(v - frameMax);
      }
      const ll = frameMax + Math.log(sumEnd);
      cumulativeLogLik[t] = ll;
      avgCumulativeLogLik[t] = ll / (t + 1);
    } else {
      cumulativeLogLik[t] = -Infinity;
      avgCumulativeLogLik[t] = -Infinity;
    }
  }

  const logLik = cumulativeLogLik[T - 1];
  const avgLogLik = logLik / T;

  return {
    logLik,
    avgLogLik,
    logAlpha,
    logB,
    cumulativeLogLik,
    avgCumulativeLogLik
  };
}

/**
 * Compute exact log-domain Viterbi state path (`0..S-1`) and exact Forward-Backward
 * state occupation posteriors `gamma[S][T]` (`sum_s gamma[s][t] == 1`) from
 * precomputed `logB` and `logAlpha`.
 *
 * @param {object} model
 * @param {Float64Array[]} logB - [S][T]
 * @param {Float64Array[]} logAlpha - [S][T]
 * @returns {{
 *   viterbiPath: Int32Array,
 *   viterbiLogLik: number,
 *   statePosteriors: Float64Array[], // [S][T]
 *   stateDurations: Int32Array,      // [S]
 *   transitions: Array<{ from: number, to: number, frame: number }>
 * }}
 */
export function decodeStatePathAndPosteriors(model, logB, logAlpha) {
  const S = model.numStates;
  const T = logB[0].length;
  const { logPi, logA } = model;

  // --- 1. Exact Viterbi decoding ---
  const delta = Array.from({ length: S }, () => new Float64Array(T).fill(-Infinity));
  const psi = Array.from({ length: S }, () => new Int32Array(T));

  for (let s = 0; s < S; s++) {
    delta[s][0] = logPi[s] + logB[s][0];
    psi[s][0] = 0;
  }

  for (let t = 1; t < T; t++) {
    for (let j = 0; j < S; j++) {
      let bestScore = -Infinity;
      let bestPrev = 0;
      for (let i = 0; i < S; i++) {
        const prev = delta[i][t - 1];
        const tr = logA[i][j];
        if (prev > -Infinity && tr > -Infinity) {
          const cand = prev + tr;
          if (cand > bestScore) {
            bestScore = cand;
            bestPrev = i;
          }
        }
      }
      delta[j][t] = bestScore > -Infinity ? (bestScore + logB[j][t]) : -Infinity;
      psi[j][t] = bestPrev;
    }
  }

  let bestEndState = 0;
  let viterbiLogLik = -Infinity;
  for (let s = 0; s < S; s++) {
    if (delta[s][T - 1] > viterbiLogLik) {
      viterbiLogLik = delta[s][T - 1];
      bestEndState = s;
    }
  }

  const viterbiPath = new Int32Array(T);
  viterbiPath[T - 1] = bestEndState;
  for (let t = T - 2; t >= 0; t--) {
    viterbiPath[t] = psi[viterbiPath[t + 1]][t + 1];
  }

  const stateDurations = new Int32Array(S);
  const transitions = [];
  for (let t = 0; t < T; t++) {
    stateDurations[viterbiPath[t]]++;
    if (t > 0) {
      transitions.push({ from: viterbiPath[t - 1], to: viterbiPath[t], frame: t });
    }
  }

  // --- 2. Exact Backward pass & normalized state posteriors gamma[S][T] ---
  const logBeta = Array.from({ length: S }, () => new Float64Array(T).fill(-Infinity));
  for (let s = 0; s < S; s++) {
    logBeta[s][T - 1] = 0.0;
  }

  const rowScratch = new Float64Array(S);
  for (let t = T - 2; t >= 0; t--) {
    for (let i = 0; i < S; i++) {
      let maxVal = -Infinity;
      for (let j = 0; j < S; j++) {
        const tr = logA[i][j];
        const bNext = logB[j][t + 1];
        const betaNext = logBeta[j][t + 1];
        const sc = (tr > -Infinity && bNext > -Infinity && betaNext > -Infinity)
          ? (tr + bNext + betaNext)
          : -Infinity;
        rowScratch[j] = sc;
        if (sc > maxVal) maxVal = sc;
      }
      if (Number.isFinite(maxVal)) {
        let sum = 0.0;
        for (let j = 0; j < S; j++) {
          if (rowScratch[j] > -Infinity) {
            sum += Math.exp(rowScratch[j] - maxVal);
          }
        }
        logBeta[i][t] = maxVal + Math.log(sum);
      }
    }
  }

  const statePosteriors = Array.from({ length: S }, () => new Float64Array(T));
  const lgScratch = new Float64Array(S);
  for (let t = 0; t < T; t++) {
    let maxLg = -Infinity;
    for (let s = 0; s < S; s++) {
      const a = logAlpha[s][t];
      const b = logBeta[s][t];
      const lg = (a > -Infinity && b > -Infinity) ? (a + b) : -Infinity;
      lgScratch[s] = lg;
      if (lg > maxLg) maxLg = lg;
    }

    if (Number.isFinite(maxLg)) {
      let sum = 0.0;
      for (let s = 0; s < S; s++) {
        const p = lgScratch[s] > -Infinity ? Math.exp(lgScratch[s] - maxLg) : 0.0;
        statePosteriors[s][t] = p;
        sum += p;
      }
      const invSum = 1.0 / Math.max(sum, REALMIN);
      for (let s = 0; s < S; s++) {
        statePosteriors[s][t] *= invSum;
      }
    } else {
      statePosteriors[viterbiPath[t]][t] = 1.0;
    }
  }

  return {
    viterbiPath,
    viterbiLogLik,
    statePosteriors,
    stateDurations,
    transitions
  };
}

/**
 * Evaluate the 1D marginal Gaussian Mixture density for state `stateIndex`
 * along acoustic feature dimension `featureDim` (0..38; 0 = c0, 1 = c1, etc.).
 * Used by Stage 5's interactive K=8 GMM inspector when hovering/clicking S1..S7.
 *
 * @param {object} model - Prepared single-digit GMM-HMM
 * @param {number} stateIndex - 0..numStates-1
 * @param {number} [featureDim=0] - Feature axis index (0..38)
 * @param {object} [options={}] - { numPoints?: number, xMin?: number, xMax?: number }
 * @returns {{
 *   stateIndex: number,
 *   featureDim: number,
 *   x: Float64Array,
 *   totalPdf: Float64Array,
 *   componentPdfs: Float64Array[],
 *   components: Array<{ k: number, weight: number, mean: number, variance: number, std: number }>,
 *   xMin: number,
 *   xMax: number,
 *   maxPdf: number
 * }}
 */
export function evaluateStateGmm1D(model, stateIndex, featureDim = 0, options = {}) {
  const s = Math.max(0, Math.min(model.numStates - 1, stateIndex));
  const d = Math.max(0, Math.min(model.featDim - 1, featureDim));
  const gs = model.gmm[s];
  const K = gs.numMix;
  const numPoints = options.numPoints ?? 120;

  const components = new Array(K);
  let autoMin = Infinity;
  let autoMax = -Infinity;

  for (let k = 0; k < K; k++) {
    const weight = gs.weights[k];
    const mean = gs.means[d][k];
    const variance = gs.vars[d][k];
    const std = Math.sqrt(variance);
    components[k] = { k, weight, mean, variance, std };
    if (mean - 3.0 * std < autoMin) autoMin = mean - 3.0 * std;
    if (mean + 3.0 * std > autoMax) autoMax = mean + 3.0 * std;
  }

  const xMin = options.xMin ?? autoMin;
  const xMax = options.xMax ?? autoMax;
  const span = Math.max(xMax - xMin, 1e-3);

  const x = new Float64Array(numPoints);
  const totalPdf = new Float64Array(numPoints);
  const componentPdfs = Array.from({ length: K }, () => new Float64Array(numPoints));
  const invSqrt2Pi = 1.0 / Math.sqrt(2.0 * Math.PI);

  let maxPdf = 0.0;
  for (let i = 0; i < numPoints; i++) {
    const xv = xMin + (span * i) / Math.max(1, numPoints - 1);
    x[i] = xv;
    let total = 0.0;
    for (let k = 0; k < K; k++) {
      const { weight, mean, variance, std } = components[k];
      const z = xv - mean;
      const pdf = weight * (invSqrt2Pi / std) * Math.exp(-0.5 * (z * z) / variance);
      componentPdfs[k][i] = pdf;
      total += pdf;
    }
    totalPdf[i] = total;
    if (total > maxPdf) maxPdf = total;
  }

  return {
    stateIndex: s,
    featureDim: d,
    x,
    totalPdf,
    componentPdfs,
    components,
    xMin,
    xMax,
    maxPdf
  };
}

/**
 * Classify one utterance across all 10 digit Bakis GMM-HMM models.
 * Exact port of MATLAB `classify_utterance.m`, enriched with frame-by-frame
 * score traces `[10][T]`, Viterbi path `[T]`, and state posteriors `[7][T]`.
 *
 * @param {object} modelBundle - Prepared bundle from `loadModelBundle`
 * @param {Float64Array[]} features - [39][T] CMVN MFCC features
 * @param {object} [options={}] - { inspectDigitIndex?: number | null }
 * @returns {object}
 */
export function classifyUtterance(modelBundle, features, options = {}) {
  const models = modelBundle.models;
  const C = models.length;
  const T = features.length > 0 ? features[0].length : 0;
  if (T < 1) {
    throw new Error('classifyUtterance: Input feature matrix has zero frames.');
  }

  // Transpose once so scoring all 10*7 = 70 GMM states has unit-stride inner loops
  const featuresT = transposeFeaturesForInference(features);

  const scores = new Float64Array(C);
  const avgScores = new Float64Array(C);
  const frameLogLikTrace = new Array(C);
  const frameAvgLogLikTrace = new Array(C);
  const forwardResults = new Array(C);

  for (let c = 0; c < C; c++) {
    const fwd = forwardLog(models[c], featuresT);
    forwardResults[c] = fwd;
    scores[c] = fwd.logLik;
    avgScores[c] = fwd.avgLogLik;
    frameLogLikTrace[c] = fwd.cumulativeLogLik;
    frameAvgLogLikTrace[c] = fwd.avgCumulativeLogLik;
  }

  // Sort classes descending by log-likelihood
  const order = Array.from({ length: C }, (_, i) => i);
  order.sort((a, b) => scores[b] - scores[a]);

  const predIndex = order[0];
  const winner = models[predIndex];
  const predDigit = winner.digit;
  const confidence = C >= 2 ? (scores[order[0]] - scores[order[1]]) : Infinity;
  const normMargin = confidence / Math.max(T, 1);

  // Softmax posterior under uniform class prior (final + per-frame)
  const logZ = logSumExp(scores);
  const posteriorProbs = new Float64Array(C);
  for (let c = 0; c < C; c++) {
    posteriorProbs[c] = Number.isFinite(logZ) && scores[c] > -Infinity
      ? Math.exp(scores[c] - logZ)
      : 0.0;
  }

  const framePosteriorTrace = Array.from({ length: C }, () => new Float64Array(T));
  const frameCol = new Float64Array(C);
  for (let t = 0; t < T; t++) {
    for (let c = 0; c < C; c++) frameCol[c] = frameLogLikTrace[c][t];
    const lz = logSumExp(frameCol);
    for (let c = 0; c < C; c++) {
      framePosteriorTrace[c][t] = Number.isFinite(lz) && frameCol[c] > -Infinity
        ? Math.exp(frameCol[c] - lz)
        : 0.0;
    }
  }

  const ranking = order.map((idx, rank) => ({
    rank,
    index: idx,
    digit: models[idx].digit,
    label: models[idx].label,
    persianLabel: models[idx].persianLabel,
    persianDigit: models[idx].persianDigit,
    score: scores[idx],
    avgScore: avgScores[idx],
    posterior: posteriorProbs[idx]
  }));

  // Selected model for 7-state Bakis HMM & K=8 GMM animation (defaults to winning digit)
  const selectedModelIndex = (
    options.inspectDigitIndex !== undefined &&
    options.inspectDigitIndex !== null &&
    options.inspectDigitIndex >= 0 &&
    options.inspectDigitIndex < C
  ) ? options.inspectDigitIndex : predIndex;

  const selectedModel = models[selectedModelIndex];
  const selectedFwd = forwardResults[selectedModelIndex];
  const decoded = decodeStatePathAndPosteriors(selectedModel, selectedFwd.logB, selectedFwd.logAlpha);

  return {
    predDigit,
    predIndex,
    predLabel: winner.label,
    predPersianLabel: winner.persianLabel,
    predPersianDigit: winner.persianDigit,
    numFrames: T,
    numClasses: C,
    scores,
    avgScores,
    confidence,
    normMargin,
    posteriorProbs,
    ranking,
    frameLogLikTrace,
    frameAvgLogLikTrace,
    framePosteriorTrace,
    selectedModelIndex,
    selectedModel,
    viterbiPath: decoded.viterbiPath,
    viterbiLogLik: decoded.viterbiLogLik,
    statePosteriors: decoded.statePosteriors,
    stateDurations: decoded.stateDurations,
    transitions: decoded.transitions,
    // Keep forward cache on the result so switching inspected digit in Stage 5 is instant (<0.1 ms)
    _forwardCache: forwardResults,
    evaluateStateGmm1D: (stateIdx, featDim = 0, opts = {}) =>
      evaluateStateGmm1D(selectedModel, stateIdx, featDim, opts)
  };
}

/**
 * Instantly switch the inspected digit model on an existing classification result
 * without re-running the 10-model forward pass.
 *
 * @param {object} modelBundle
 * @param {object} classificationResult
 * @param {number} digitIndex - 0..9
 * @returns {object} Updated shallow copy with new Viterbi path & state posteriors
 */
export function switchInspectedModel(modelBundle, classificationResult, digitIndex) {
  const C = modelBundle.models.length;
  const idx = Math.max(0, Math.min(C - 1, digitIndex));
  const selectedModel = modelBundle.models[idx];
  const fwd = classificationResult._forwardCache[idx];
  const decoded = decodeStatePathAndPosteriors(selectedModel, fwd.logB, fwd.logAlpha);

  return {
    ...classificationResult,
    selectedModelIndex: idx,
    selectedModel,
    viterbiPath: decoded.viterbiPath,
    viterbiLogLik: decoded.viterbiLogLik,
    statePosteriors: decoded.statePosteriors,
    stateDurations: decoded.stateDurations,
    transitions: decoded.transitions,
    evaluateStateGmm1D: (stateIdx, featDim = 0, opts = {}) =>
      evaluateStateGmm1D(selectedModel, stateIdx, featDim, opts)
  };
}
