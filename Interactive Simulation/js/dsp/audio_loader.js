/**
 * audio_loader.js
 * Exact browser audio loader, PCM/IEEE-Float WAV parser, mono downmixer,
 * anti-aliased resampler (to 16 kHz), DC-offset remover, and normalizer.
 *
 * Designed for sample-for-sample parity with MATLAB R2024a's
 * `load_and_standardize_audio.m` on standard WAV inputs, with seamless
 * Web Audio API fallback for MP3/OGG/WebM/microphone recordings.
 */

export const DEFAULT_TARGET_FS = 16000;
export const DEFAULT_PEAK_EPS = 1e-8;

/**
 * Parse a RIFF/WAVE ArrayBuffer directly without Web Audio decoder coloration.
 * Supports:
 *   - PCM integer (format 1): 8-bit unsigned, 16-bit, 24-bit, 32-bit signed LE
 *   - IEEE float (format 3): 32-bit, 64-bit LE
 *   - WAVE_FORMAT_EXTENSIBLE (format 0xFFFE) with PCM or IEEE float subformat
 *
 * Returns null if the buffer is not a supported uncompressed WAV (caller can
 * fall back to AudioContext.decodeAudioData).
 *
 * @param {ArrayBuffer} arrayBuffer
 * @returns {{ channels: Float64Array[], sampleRate: number, numChannels: number, numSamples: number, bitsPerSample: number, formatTag: number } | null}
 */
export function parseWavBuffer(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 44) {
    return null;
  }

  const view = new DataView(arrayBuffer);
  const riff = readAscii(view, 0, 4);
  const wave = readAscii(view, 8, 4);
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    return null;
  }

  let offset = 12;
  const totalBytes = arrayBuffer.byteLength;

  let formatTag = null;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= totalBytes) {
    const chunkId = readAscii(view, offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const chunkDataStart = offset + 8;

    if (chunkId === 'fmt ') {
      if (chunkSize < 16 || chunkDataStart + 16 > totalBytes) {
        return null;
      }
      formatTag = view.getUint16(chunkDataStart, true);
      numChannels = view.getUint16(chunkDataStart + 2, true);
      sampleRate = view.getUint32(chunkDataStart + 4, true);
      bitsPerSample = view.getUint16(chunkDataStart + 14, true);

      // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID's first 2 bytes
      if (formatTag === 0xFFFE && chunkSize >= 40 && chunkDataStart + 40 <= totalBytes) {
        formatTag = view.getUint16(chunkDataStart + 24, true);
      }
    } else if (chunkId === 'data') {
      dataOffset = chunkDataStart;
      dataSize = Math.min(chunkSize, Math.max(0, totalBytes - chunkDataStart));
    }

    // Chunks are word-aligned (even byte boundary)
    const paddedSize = chunkSize + (chunkSize & 1);
    if (paddedSize === 0 && chunkId === '\0\0\0\0') {
      break;
    }
    offset = chunkDataStart + paddedSize;
  }

  if (
    (formatTag !== 1 && formatTag !== 3) ||
    numChannels < 1 ||
    sampleRate < 1 ||
    dataOffset < 0 ||
    dataSize <= 0
  ) {
    return null;
  }

  const bytesPerSample = bitsPerSample >> 3;
  if (bytesPerSample <= 0 || (bitsPerSample % 8) !== 0) {
    return null;
  }

  const blockAlign = numChannels * bytesPerSample;
  const numSamples = Math.floor(dataSize / blockAlign);
  if (numSamples <= 0) {
    return null;
  }

  const channels = new Array(numChannels);
  for (let ch = 0; ch < numChannels; ch++) {
    channels[ch] = new Float64Array(numSamples);
  }

  let pos = dataOffset;

  if (formatTag === 1) {
    // PCM integer: MATLAB `audioread(..., 'double')` divides signed N-bit by 2^(N-1)
    if (bitsPerSample === 16) {
      const invScale = 1.0 / 32768.0;
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          channels[ch][i] = view.getInt16(pos, true) * invScale;
          pos += 2;
        }
      }
    } else if (bitsPerSample === 8) {
      const invScale = 1.0 / 128.0;
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          channels[ch][i] = (view.getUint8(pos) - 128) * invScale;
          pos += 1;
        }
      }
    } else if (bitsPerSample === 24) {
      const invScale = 1.0 / 8388608.0;
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          const b0 = view.getUint8(pos);
          const b1 = view.getUint8(pos + 1);
          const b2 = view.getInt8(pos + 2); // sign-extended MSB
          const sample = b0 | (b1 << 8) | (b2 << 16);
          channels[ch][i] = sample * invScale;
          pos += 3;
        }
      }
    } else if (bitsPerSample === 32) {
      const invScale = 1.0 / 2147483648.0;
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          channels[ch][i] = view.getInt32(pos, true) * invScale;
          pos += 4;
        }
      }
    } else {
      return null;
    }
  } else if (formatTag === 3) {
    // IEEE Float
    if (bitsPerSample === 32) {
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          channels[ch][i] = view.getFloat32(pos, true);
          pos += 4;
        }
      }
    } else if (bitsPerSample === 64) {
      for (let i = 0; i < numSamples; i++) {
        for (let ch = 0; ch < numChannels; ch++) {
          channels[ch][i] = view.getFloat64(pos, true);
          pos += 8;
        }
      }
    } else {
      return null;
    }
  }

  return {
    channels,
    sampleRate,
    numChannels,
    numSamples,
    bitsPerSample,
    formatTag
  };
}

function readAscii(view, offset, length) {
  let out = '';
  for (let i = 0; i < length; i++) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

/**
 * Windowed-sinc anti-aliased resampler (Hann-windowed sinc kernel).
 * Matches MATLAB's `resample` closely when native fs != 16000 Hz, while
 * remaining synchronous and pure JS. When origFs === targetFs, returns a copy
 * untouched.
 *
 * @param {Float64Array} input
 * @param {number} origFs
 * @param {number} targetFs
 * @returns {Float64Array}
 */
export function resampleSignal(input, origFs, targetFs = DEFAULT_TARGET_FS) {
  const nIn = input.length;
  if (nIn === 0 || Math.abs(origFs - targetFs) <= 1e-6) {
    return new Float64Array(input);
  }

  const ratio = targetFs / origFs;
  const nOut = Math.max(1, Math.round(nIn * ratio));
  const out = new Float64Array(nOut);

  // Cutoff prevents aliasing during downsampling
  const cutoff = Math.min(1.0, ratio);
  const halfLobes = 12; // 24-tap windowed sinc per output sample
  const halfWidth = halfLobes / cutoff;

  for (let i = 0; i < nOut; i++) {
    const center = i / ratio;
    const left = Math.max(0, Math.ceil(center - halfWidth));
    const right = Math.min(nIn - 1, Math.floor(center + halfWidth));

    let acc = 0.0;
    let wSum = 0.0;

    for (let j = left; j <= right; j++) {
      const dist = j - center;
      const x = dist * cutoff;
      const sincVal = Math.abs(x) < 1e-12 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
      const winPos = (dist / halfWidth + 1.0) * 0.5; // [0, 1]
      const hann = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * winPos));
      const w = sincVal * hann;
      acc += input[j] * w;
      wSum += w;
    }

    out[i] = wSum > 1e-12 ? acc / wSum : 0.0;
  }

  return out;
}

/**
 * Standardize raw decoded multi-channel or mono audio exactly matching
 * MATLAB `load_and_standardize_audio.m`:
 *   1. Sanitize non-finite samples -> 0
 *   2. Downmix multi-channel to mono via channel average
 *   3. Resample to targetFs (16000 Hz) if origFs differs
 *   4. Subtract DC offset (mean)
 *   5. Guard peak <= 1.0 (and also compute peak-normalized version in [-1, 1])
 *
 * @param {Float64Array[] | Float32Array[] | Float64Array | Float32Array} rawInput
 * @param {number} origFs
 * @param {object} [options]
 * @returns {{
 *   waveform: Float64Array,
 *   normalizedWaveform: Float64Array,
 *   sampleRate: number,
 *   info: object
 * }}
 */
export function standardizeAudio(rawInput, origFs, options = {}) {
  const targetFs = options.targetFs ?? DEFAULT_TARGET_FS;
  const mono = options.mono ?? true;
  const removeDc = options.removeDc ?? true;
  const peakEps = options.peakEps ?? DEFAULT_PEAK_EPS;
  const forcePeakNormalize = options.forcePeakNormalize ?? false;

  let channels;
  if (Array.isArray(rawInput)) {
    channels = rawInput;
  } else {
    channels = [rawInput];
  }

  const origNumChannels = channels.length;
  const origNumSamples = origNumChannels > 0 ? channels[0].length : 0;
  const origDurationSec = origNumSamples / Math.max(origFs, 1e-12);

  // Sanitize non-finite samples and downmix to mono
  let x = new Float64Array(origNumSamples);
  if (origNumChannels === 1 || !mono) {
    const src = channels[0];
    for (let i = 0; i < origNumSamples; i++) {
      const v = src[i];
      x[i] = Number.isFinite(v) ? v : 0.0;
    }
  } else {
    const invCh = 1.0 / origNumChannels;
    for (let i = 0; i < origNumSamples; i++) {
      let sum = 0.0;
      for (let ch = 0; ch < origNumChannels; ch++) {
        const v = channels[ch][i];
        sum += Number.isFinite(v) ? v : 0.0;
      }
      x[i] = sum * invCh;
    }
  }

  // Resample if native sample rate differs from targetFs
  let fs = Number(origFs);
  let resampled = false;
  if (Math.abs(fs - targetFs) > 1e-6 && x.length > 0) {
    x = resampleSignal(x, fs, targetFs);
    fs = targetFs;
    resampled = true;
  }

  // Subtract DC offset
  let dcOffset = 0.0;
  if (removeDc && x.length > 0) {
    let sum = 0.0;
    for (let i = 0; i < x.length; i++) {
      sum += x[i];
    }
    dcOffset = sum / x.length;
    for (let i = 0; i < x.length; i++) {
      x[i] -= dcOffset;
    }
  }

  // Ensure finite and compute peak
  let peakVal = 0.0;
  let sumSq = 0.0;
  for (let i = 0; i < x.length; i++) {
    let v = x[i];
    if (!Number.isFinite(v)) {
      v = 0.0;
      x[i] = 0.0;
    }
    const av = Math.abs(v);
    if (av > peakVal) peakVal = av;
    sumSq += v * v;
  }

  // Exact MATLAB load_and_standardize_audio.m: only scales down if peak > 1.0
  if (peakVal > 1.0) {
    const invPeak = 1.0 / peakVal;
    for (let i = 0; i < x.length; i++) {
      x[i] *= invPeak;
    }
    sumSq *= invPeak * invPeak;
    peakVal = 1.0;
  }

  // Also produce a peak-normalized [-1, 1] copy for Stage 1 display or caller use
  const normalizedWaveform = new Float64Array(x.length);
  if (peakVal > peakEps) {
    const invPeak = 1.0 / peakVal;
    for (let i = 0; i < x.length; i++) {
      normalizedWaveform[i] = x[i] * invPeak;
    }
  }

  if (forcePeakNormalize) {
    x.set(normalizedWaveform);
    peakVal = peakVal > peakEps ? 1.0 : 0.0;
  }

  const rms = x.length > 0 ? Math.sqrt(sumSq / x.length) : 0.0;

  return {
    waveform: x,
    normalizedWaveform,
    sampleRate: fs,
    info: {
      origFs: Number(origFs),
      origNumChannels,
      origNumSamples,
      origDurationSec,
      resampled,
      targetFs: fs,
      numSamples: x.length,
      durationSec: x.length / Math.max(fs, 1e-12),
      dcOffset,
      peakAbs: peakVal,
      rms,
      decoder: options.decoder ?? 'raw'
    }
  };
}

/**
 * Decode any ArrayBuffer (.wav, .mp3, .ogg, .webm, etc.) into standardized 16 kHz mono.
 * Uses exact PCM/IEEE-Float WAV parsing first so WAV files match MATLAB sample-for-sample;
 * falls back to Web Audio API `AudioContext.decodeAudioData` for compressed formats.
 *
 * @param {ArrayBuffer} arrayBuffer
 * @param {object} [options]
 * @returns {Promise<{ waveform: Float64Array, normalizedWaveform: Float64Array, sampleRate: number, info: object }>}
 */
export async function decodeAudioArrayBuffer(arrayBuffer, options = {}) {
  const wav = parseWavBuffer(arrayBuffer);
  if (wav) {
    return standardizeAudio(wav.channels, wav.sampleRate, {
      ...options,
      decoder: `pcm-wav-${wav.bitsPerSample}bit`
    });
  }

  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('Web Audio API AudioContext is unavailable and input is not an uncompressed WAV.');
  }

  const ctx = options.audioContext || new AudioCtx();
  const ownCtx = !options.audioContext;
  try {
    // Copy buffer because decodeAudioData detaches its input ArrayBuffer
    const copy = arrayBuffer.slice(0);
    const audioBuffer = await ctx.decodeAudioData(copy);
    const channels = [];
    for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
      channels.push(audioBuffer.getChannelData(ch));
    }
    return standardizeAudio(channels, audioBuffer.sampleRate, {
      ...options,
      decoder: 'webaudio-decodeAudioData'
    });
  } finally {
    if (ownCtx && typeof ctx.close === 'function') {
      ctx.close().catch(() => {});
    }
  }
}

/**
 * Fetch and decode an audio URL (e.g., `assets/samples/sample_0.wav`).
 *
 * @param {string} url
 * @param {object} [options]
 * @returns {Promise<{ waveform: Float64Array, normalizedWaveform: Float64Array, sampleRate: number, info: object }>}
 */
export async function loadAudioFromUrl(url, options = {}) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch audio from ${url}: HTTP ${resp.status}`);
  }
  const arrayBuffer = await resp.arrayBuffer();
  const result = await decodeAudioArrayBuffer(arrayBuffer, options);
  result.info.sourceUrl = url;
  return result;
}

/**
 * Decode a browser File or Blob (uploaded file or MediaRecorder microphone blob).
 *
 * @param {File | Blob} fileOrBlob
 * @param {object} [options]
 * @returns {Promise<{ waveform: Float64Array, normalizedWaveform: Float64Array, sampleRate: number, info: object }>}
 */
export async function loadAudioFromBlob(fileOrBlob, options = {}) {
  const arrayBuffer = await fileOrBlob.arrayBuffer();
  const result = await decodeAudioArrayBuffer(arrayBuffer, options);
  result.info.fileName = fileOrBlob.name || 'recording';
  return result;
}

/**
 * Convert a mono Float64Array/Float32Array at `sampleRate` into a Web Audio
 * AudioBuffer for clean synchronized playback in the browser.
 *
 * @param {AudioContext} audioContext
 * @param {Float64Array | Float32Array} waveform
 * @param {number} [sampleRate=16000]
 * @returns {AudioBuffer}
 */
export function waveformToAudioBuffer(audioContext, waveform, sampleRate = DEFAULT_TARGET_FS) {
  const len = Math.max(1, waveform.length);
  const buffer = audioContext.createBuffer(1, len, sampleRate);
  const ch = buffer.getChannelData(0);
  for (let i = 0; i < waveform.length; i++) {
    ch[i] = waveform[i];
  }
  return buffer;
}
