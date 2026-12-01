function [x_proc, fs, prep_info] = preprocess_utterance(file_path, cfg)
% PREPROCESS_UTTERANCE End-to-end audio conditioning and VAD endpointing.
%
% Executes the standardized conditioning chain:
%   1. Load .wav, convert to double, mono downmix, resample to target_fs, DC removal
%   2. First-order pre-emphasis (y[n] = x[n] - alpha * x[n-1])
%   3. Pre-VAD STFT power spectral subtraction (apply_spectral_subtraction)
%   4. Peak normalization to [-1, 1]
%   5. Energy + ZCR dominant-island VAD silence trimming with hangover & fallback
%   6. Post-VAD peak normalization to [-1, 1] and finiteness verification
%
% Syntax:
%   [x_proc, fs, prep_info] = preprocess_utterance(file_path, cfg)
%
% Inputs:
%   file_path - Path to .wav file (char or string).
%   cfg       - Configuration struct from project_config() (optional).
%
% Outputs:
%   x_proc    - Conditioned, VAD-trimmed mono waveform, finite double [N, 1] in [-1, 1].
%   fs        - Output sample rate in Hz (cfg.audio.target_fs).
%   prep_info - Struct combining load_info, specsub_info, vad_info, and final signal stats.

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

[x, fs, load_info] = load_and_standardize_audio(file_path, cfg);

% Pre-emphasis boosts higher frequencies and helps separate unvoiced fricatives
if cfg.audio.preemphasis_coeff > 0
    x = apply_preemphasis(x, cfg.audio.preemphasis_coeff);
end

% Pre-VAD STFT spectral subtraction attenuates stationary background noise
specsub_info = struct('enabled', false, 'applied', false);
if isfield(cfg.audio, 'specsub') && cfg.audio.specsub.enabled
    [x, specsub_info] = apply_spectral_subtraction(x, fs, cfg);
end

% Peak-normalize before VAD so signal stays in [-1, 1]
if cfg.audio.normalize_peak && ~isempty(x)
    peak_pre = max(abs(x));
    if peak_pre > cfg.audio.peak_eps
        x = x / peak_pre;
    else
        x = zeros(size(x), 'double');
    end
end

% Trim leading and trailing silence while preserving weak unvoiced consonants
[x_proc, vad_info] = trim_silence_vad(x, fs, cfg);

% Re-normalize peak after trimming so conditioned speech fills [-1, 1]
if cfg.audio.normalize_peak && ~isempty(x_proc)
    peak_post = max(abs(x_proc));
    if peak_post > cfg.audio.peak_eps
        x_proc = x_proc / peak_post;
    else
        x_proc = zeros(size(x_proc), 'double');
    end
end

% Final safety assertion for downstream DSP/HMM numerical stability
x_proc = double(x_proc(:));
if any(~isfinite(x_proc))
    error('ASR:NonFiniteAudio', 'Preprocessed audio contains NaN or Inf: %s', char(file_path));
end

peak_abs = 0;
rms_val = 0;
if ~isempty(x_proc)
    peak_abs = max(abs(x_proc));
    rms_val = sqrt(mean(x_proc .^ 2));
end

prep_info = struct( ...
    'load_info', load_info, ...
    'specsub_info', specsub_info, ...
    'vad_info', vad_info, ...
    'final_num_samples', double(numel(x_proc)), ...
    'final_duration_sec', double(numel(x_proc)) / max(fs, eps), ...
    'peak_abs', double(peak_abs), ...
    'rms', double(rms_val) ...
);

end
