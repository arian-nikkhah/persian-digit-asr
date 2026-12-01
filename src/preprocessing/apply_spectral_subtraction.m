function [y, ss_info] = apply_spectral_subtraction(x, fs, cfg)
% APPLY_SPECTRAL_SUBTRACTION Pre-VAD STFT power spectral subtraction with WOLA.
%
% Estimates stationary background noise PSD from the quietest quantile of
% frames (ranked by band-limited energy in [fmin_hz, fmax_hz]) and applies
% magnitude spectral subtraction with a spectral floor before weighted
% overlap-add (WOLA) waveform reconstruction.
%
% Syntax:
%   [y, ss_info] = apply_spectral_subtraction(x, fs, cfg)
%
% Inputs:
%   x       - Conditioned mono waveform, double [N, 1].
%   fs      - Sample rate in Hz (default cfg.audio.target_fs).
%   cfg     - Configuration struct from project_config() (optional).
%
% Outputs:
%   y       - Denoised mono waveform, finite double [N, 1].
%   ss_info - Struct with diagnostics (enabled, applied, num_frames,
%             noise_frames_used, oversub, spectral_floor, est_snr_db).

if nargin < 3 || isempty(cfg)
    cfg = project_config();
end
if nargin < 2 || isempty(fs)
    fs = cfg.audio.target_fs;
end

x = double(x(:));
x(~isfinite(x)) = 0;
n_samples = numel(x);
fs = double(fs);

ss_cfg = cfg.audio.specsub;
ss_info = struct( ...
    'enabled', logical(ss_cfg.enabled), ...
    'applied', false, ...
    'num_frames', 0, ...
    'noise_frames_used', 0, ...
    'oversub', double(ss_cfg.oversub), ...
    'spectral_floor', double(ss_cfg.spectral_floor), ...
    'est_snr_db', NaN ...
);

frame_len = max(2, round(ss_cfg.frame_ms * 1e-3 * fs));
hop_len = max(1, round(ss_cfg.hop_ms * 1e-3 * fs));
nfft = max(ss_cfg.nfft, 2 ^ nextpow2(frame_len));

if ~ss_cfg.enabled || n_samples < frame_len || max(abs(x)) <= cfg.audio.peak_eps
    y = x;
    return;
end

% Build frame start indices covering every sample 1..n_samples without artificial zero-padding
frame_starts = 1:hop_len:(n_samples - frame_len + 1);
if frame_starts(end) + frame_len - 1 < n_samples
    frame_starts = [frame_starts, n_samples - frame_len + 1];
end
num_frames = numel(frame_starts);

win = hamming(frame_len, 'periodic');
idx_offsets = (0:(frame_len - 1))';
frames = x(idx_offsets + frame_starts);

% STFT analysis
S = fft(frames .* win, nfft, 1);
num_bins = floor(nfft / 2) + 1;
S_pos = S(1:num_bins, :);
P = abs(S_pos) .^ 2;

% Rank frames by energy in [fmin_hz, fmax_hz] to isolate quiet background frames
freqs = (0:(num_bins - 1))' * (fs / nfft);
fmax_eff = min(ss_cfg.fmax_hz, fs / 2);
band_mask = (freqs >= ss_cfg.fmin_hz) & (freqs <= fmax_eff);
if ~any(band_mask)
    band_mask = true(num_bins, 1);
end

band_energy = sum(P(band_mask, :), 1);
[~, order] = sort(band_energy, 'ascend');
k_noise = max(1, min(num_frames, round(ss_cfg.noise_quantile * num_frames)));
noise_psd = mean(P(:, order(1:k_noise)), 2);

% Spectral subtraction with floor guard
P_clean = max(P - ss_cfg.oversub * noise_psd, ss_cfg.spectral_floor * P);
gain_pos = sqrt(P_clean ./ max(P, 1e-16));

% Reconstruct full Hermitian-symmetric spectrum (even nfft)
if mod(nfft, 2) == 0
    gain_full = [gain_pos; gain_pos((num_bins - 1):-1:2, :)];
else
    gain_full = [gain_pos; gain_pos(num_bins:-1:2, :)];
end

frames_clean = real(ifft(S .* gain_full, nfft, 1));
frames_clean = frames_clean(1:frame_len, :);

% Weighted Overlap-Add (WOLA) synthesis
y_acc = zeros(n_samples, 1, 'double');
w_acc = zeros(n_samples, 1, 'double');
win_sq = win .^ 2;
for m = 1:num_frames
    s_idx = frame_starts(m);
    e_idx = s_idx + frame_len - 1;
    y_acc(s_idx:e_idx) = y_acc(s_idx:e_idx) + frames_clean(:, m) .* win;
    w_acc(s_idx:e_idx) = w_acc(s_idx:e_idx) + win_sq;
end

y = y_acc ./ max(w_acc, 1e-8);
y(~isfinite(y)) = 0;

k_top = max(1, round(0.15 * num_frames));
speech_pow = mean(band_energy(order((num_frames - k_top + 1):num_frames)));
noise_pow = mean(band_energy(order(1:k_noise)));

ss_info.applied = true;
ss_info.num_frames = double(num_frames);
ss_info.noise_frames_used = double(k_noise);
ss_info.est_snr_db = double(10 * log10(max(speech_pow, 1e-16) / max(noise_pow, 1e-16)));

end
