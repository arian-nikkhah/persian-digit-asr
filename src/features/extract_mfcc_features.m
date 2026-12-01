function [feat, feat_info] = extract_mfcc_features(x, fs, cfg)
% EXTRACT_MFCC_FEATURES Extract 39-dim MFCC + Delta + Delta-Delta features with CMVN.
%
% Pipeline:
%   Hamming-windowed framing (25 ms, 10 ms hop) -> FFT power spectrum ->
%   Triangular Mel filterbank -> natural log -> DCT (13 static MFCCs, c0..c12) ->
%   5-frame regression Delta (13) + Delta-Delta (13) -> Per-utterance CMVN.
%
% Syntax:
%   [feat, feat_info] = extract_mfcc_features(x, fs, cfg)
%
% Inputs:
%   x         - Preprocessed mono waveform, double [N, 1].
%   fs        - Sample rate in Hz (default cfg.audio.target_fs).
%   cfg       - Configuration struct from project_config() (optional).
%
% Outputs:
%   feat      - Acoustic feature matrix, finite double [39, T] where rows:
%               1:13  = static MFCCs (decorrelated for diagonal GMMs)
%               14:26 = first-order Delta MFCCs
%               27:39 = second-order Delta-Delta MFCCs
%   feat_info - Struct with extraction diagnostics (num_frames, feat_dim,
%               frame_len, hop_len, nfft, cmvn_applied, max_abs_mean, min_std).

if nargin < 3 || isempty(cfg)
    cfg = project_config();
end
if nargin < 2 || isempty(fs)
    fs = cfg.audio.target_fs;
end

fcfg = cfg.features;
fs = double(fs);
x = double(x(:));
x(~isfinite(x)) = 0;

frame_len = max(2, round(fcfg.frame_ms * 1e-3 * fs));
hop_len = max(1, round(fcfg.hop_ms * 1e-3 * fs));
nfft = max(fcfg.nfft, 2 ^ nextpow2(frame_len));

% Zero-pad very short signals so at least one full frame is extracted
if numel(x) < frame_len
    x = [x; zeros(frame_len - numel(x), 1, 'double')];
end

% Frame signal into [frame_len, T]
num_frames = floor((numel(x) - frame_len) / hop_len) + 1;
idx_offsets = (0:(frame_len - 1))';
frame_starts = (0:(num_frames - 1)) * hop_len + 1;
frames = x(idx_offsets + frame_starts);

% Apply Hamming window
win = hamming(frame_len, 'periodic');
windowed = frames .* win;

% One-sided power spectrum: [nfft/2 + 1, T]
spec = fft(windowed, nfft, 1);
num_bins = floor(nfft / 2) + 1;
pow_spec = (abs(spec(1:num_bins, :)) .^ 2) / nfft;

% Triangular Mel filterbank: [num_mel_filters, num_bins]
fmax_hz = min(fcfg.fmax_hz, fs / 2);
mel_fb = build_mel_filterbank(fs, nfft, fcfg.num_mel_filters, fcfg.fmin_hz, fmax_hz);

% Log Mel filterbank energies and orthogonal DCT -> 13 static MFCCs
mel_energies = mel_fb * pow_spec;
log_mel = log(max(mel_energies, fcfg.log_energy_floor));
cepstra = dct(log_mel);
static_mfcc = cepstra(1:fcfg.num_ceps, :);

% First- and second-order temporal derivatives (Delta & Delta-Delta)
delta_mfcc = compute_delta_features(static_mfcc, fcfg.delta_window);
delta2_mfcc = compute_delta_features(delta_mfcc, fcfg.delta_window);

feat = [static_mfcc; delta_mfcc; delta2_mfcc];

% Per-utterance Cepstral Mean and Variance Normalization (CMVN)
cmvn_applied = false;
if fcfg.cmvn_enabled
    mu = mean(feat, 2);
    feat = feat - mu;
    if fcfg.cmvn_var_norm && num_frames > 1
        sigma = std(feat, 0, 2);
        sigma = max(sigma, fcfg.cmvn_eps);
        feat = feat ./ sigma;
    end
    cmvn_applied = true;
end

if any(~isfinite(feat), 'all')
    error('ASR:NonFiniteFeatures', 'Extracted MFCC feature matrix contains NaN or Inf.');
end

feat_info = struct( ...
    'num_frames', double(num_frames), ...
    'feat_dim', double(size(feat, 1)), ...
    'frame_len', double(frame_len), ...
    'hop_len', double(hop_len), ...
    'nfft', double(nfft), ...
    'cmvn_applied', cmvn_applied, ...
    'max_abs_mean', double(max(abs(mean(feat, 2)))), ...
    'min_std', double(min(std(feat, 0, 2))) ...
);

end

function H = build_mel_filterbank(fs, nfft, num_filters, fmin_hz, fmax_hz)
% BUILD_MEL_FILTERBANK Construct triangular Mel filterbank matrix [M, nfft/2 + 1].
hz_to_mel = @(f) 2595 .* log10(1 + f ./ 700);
mel_to_hz = @(m) 700 .* (10 .^ (m ./ 2595) - 1);

mel_min = hz_to_mel(fmin_hz);
mel_max = hz_to_mel(fmax_hz);
mel_points = linspace(mel_min, mel_max, num_filters + 2);
hz_points = mel_to_hz(mel_points);

num_bins = floor(nfft / 2) + 1;
fft_freqs = linspace(0, fs / 2, num_bins);

H = zeros(num_filters, num_bins, 'double');
for m = 1:num_filters
    f_left = hz_points(m);
    f_center = hz_points(m + 1);
    f_right = hz_points(m + 2);

    if f_center > f_left
        up_mask = (fft_freqs >= f_left) & (fft_freqs <= f_center);
        H(m, up_mask) = (fft_freqs(up_mask) - f_left) / (f_center - f_left);
    end
    if f_right > f_center
        down_mask = (fft_freqs > f_center) & (fft_freqs <= f_right);
        H(m, down_mask) = (f_right - fft_freqs(down_mask)) / (f_right - f_center);
    end

    % Fallback to nearest FFT bin if a very narrow filter falls between bins
    if sum(H(m, :)) <= 0
        [~, nearest_bin] = min(abs(fft_freqs - f_center));
        H(m, nearest_bin) = 1.0;
    end
end
end

function delta = compute_delta_features(feat, half_win)
% COMPUTE_DELTA_FEATURES Regression temporal derivatives with edge replication.
[feat_dim, num_frames] = size(feat);
if num_frames <= 1 || half_win < 1
    delta = zeros(feat_dim, num_frames, 'double');
    return;
end

pad_left = repmat(feat(:, 1), 1, half_win);
pad_right = repmat(feat(:, end), 1, half_win);
padded = [pad_left, feat, pad_right];

denom = 2 * sum((1:half_win) .^ 2);
delta = zeros(feat_dim, num_frames, 'double');
for n = 1:half_win
    idx_plus = (1:num_frames) + half_win + n;
    idx_minus = (1:num_frames) + half_win - n;
    delta = delta + n * (padded(:, idx_plus) - padded(:, idx_minus));
end
delta = delta / denom;
end
