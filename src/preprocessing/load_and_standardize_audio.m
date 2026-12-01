function [x, fs, info] = load_and_standardize_audio(file_path, cfg)
% LOAD_AND_STANDARDIZE_AUDIO Load a .wav file and standardize format, rate, and DC offset.
%
% Syntax:
%   [x, fs, info] = load_and_standardize_audio(file_path, cfg)
%
% Inputs:
%   file_path - Path to input .wav audio file (char or string). Relative
%               paths are resolved against cfg.paths.project_root if needed.
%   cfg       - Configuration struct returned by project_config() (optional).
%
% Outputs:
%   x         - Standardized mono audio signal as finite double [N, 1] in [-1, 1].
%   fs        - Output sample rate in Hz (matches cfg.audio.target_fs).
%   info      - Struct containing raw and standardized metadata:
%               orig_fs, orig_num_channels, orig_num_samples, orig_duration_sec,
%               resampled, target_fs, num_samples, duration_sec, file_path.

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

file_path_str = char(file_path);
if ~isfile(file_path_str) && isfield(cfg, 'paths') && isfield(cfg.paths, 'project_root')
    candidate = fullfile(cfg.paths.project_root, file_path_str);
    if isfile(candidate)
        file_path_str = candidate;
    end
end

if ~isfile(file_path_str)
    error('ASR:AudioFileNotFound', 'Audio file not found: %s', char(file_path));
end

[raw_x, orig_fs] = audioread(file_path_str, 'double');
x = double(raw_x);

% Guard against corrupt non-finite samples in raw recordings
non_finite_mask = ~isfinite(x);
if any(non_finite_mask, 'all')
    x(non_finite_mask) = 0;
end

orig_num_samples = size(x, 1);
orig_num_channels = size(x, 2);
orig_duration_sec = orig_num_samples / max(double(orig_fs), eps);

% Downmix multi-channel audio to mono
if cfg.audio.mono && orig_num_channels > 1
    x = mean(x, 2);
elseif orig_num_channels > 1
    x = x(:, 1);
end
x = x(:);

% Resample to target sample rate if native fs differs
target_fs = double(cfg.audio.target_fs);
resampled = false;
fs = double(orig_fs);
if abs(fs - target_fs) > 1e-6 && ~isempty(x)
    [p, q] = rat(target_fs / fs, 1e-6);
    x = resample(x, p, q);
    fs = target_fs;
    resampled = true;
end

% Subtract DC offset
if cfg.audio.remove_dc && ~isempty(x)
    x = x - mean(x);
end

% Ensure output remains strictly finite and within [-1, 1]
x(~isfinite(x)) = 0;
peak_val = max(abs(x));
if peak_val > 1.0
    x = x / peak_val;
end

info = struct( ...
    'file_path', file_path_str, ...
    'orig_fs', double(orig_fs), ...
    'orig_num_channels', double(orig_num_channels), ...
    'orig_num_samples', double(orig_num_samples), ...
    'orig_duration_sec', double(orig_duration_sec), ...
    'resampled', resampled, ...
    'target_fs', fs, ...
    'num_samples', double(numel(x)), ...
    'duration_sec', double(numel(x)) / max(fs, eps) ...
);

end
