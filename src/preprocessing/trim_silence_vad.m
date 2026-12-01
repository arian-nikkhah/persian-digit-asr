function [x_trimmed, vad_info] = trim_silence_vad(x, fs, cfg)
% TRIM_SILENCE_VAD Trim leading and trailing silence via Energy + ZCR VAD.
%
% Combines short-time relative RMS energy (dB) with outward Zero-Crossing
% Rate (ZCR) endpoint extension and symmetric hangover margins so weak
% unvoiced Persian consonants (/s/, /sh/, /f/, /h/) are preserved while
% distant silence is removed. Includes a safety fallback for short/quiet
% utterances.
%
% Syntax:
%   [x_trimmed, vad_info] = trim_silence_vad(x, fs, cfg)
%
% Inputs:
%   x         - Conditioned mono waveform, double [N, 1].
%   fs        - Sample rate in Hz (e.g., 16000).
%   cfg       - Configuration struct from project_config() (optional).
%
% Outputs:
%   x_trimmed - Trimmed mono waveform, finite double [N_trim, 1].
%   vad_info  - Struct with VAD diagnostics (frame counts, endpoints,
%               trimmed duration, used_fallback, fallback_reason).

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

vad_cfg = cfg.audio.vad;
frame_len = max(2, round(vad_cfg.frame_ms * 1e-3 * fs));
hop_len = max(1, round(vad_cfg.hop_ms * 1e-3 * fs));
min_speech_samples = max(frame_len, round(vad_cfg.min_speech_sec * fs));

vad_info = struct( ...
    'enabled', logical(vad_cfg.enabled), ...
    'num_frames', 0, ...
    'orig_samples', double(n_samples), ...
    'trimmed_samples', double(n_samples), ...
    'orig_duration_sec', double(n_samples) / max(fs, eps), ...
    'trimmed_duration_sec', double(n_samples) / max(fs, eps), ...
    'start_frame', 1, ...
    'end_frame', 1, ...
    'start_sample', 1, ...
    'end_sample', double(n_samples), ...
    'used_fallback', false, ...
    'fallback_reason', '' ...
);

if ~vad_cfg.enabled || n_samples == 0
    x_trimmed = x;
    return;
end

if n_samples < frame_len || max(abs(x)) <= cfg.audio.peak_eps
    x_trimmed = x;
    vad_info.used_fallback = true;
    vad_info.fallback_reason = 'too_short_or_silent';
    return;
end

% Frame signal cleanly into [frame_len, num_frames]
num_frames = floor((n_samples - frame_len) / hop_len) + 1;
idx_offsets = (0:(frame_len - 1))';
frame_starts = (0:(num_frames - 1)) * hop_len + 1;
frames = x(idx_offsets + frame_starts);

% Short-time RMS energy relative to peak frame (dB)
frame_rms = sqrt(mean(frames .^ 2, 1) + 1e-16);
ref_rms = max(frame_rms);
frame_db = 20 * log10(frame_rms / max(ref_rms, 1e-16));

% Zero-Crossing Rate per frame in [0, 1]
signs = frames >= 0;
frame_zcr = sum(abs(diff(signs, 1, 1)), 1) / max(frame_len - 1, 1);

vad_info.num_frames = double(num_frames);

% Stage 1: Adaptive noise-floor-aware energy core frames
eff_thresh_db = vad_cfg.energy_thresh_db;
if isfield(vad_cfg, 'noise_percentile') && ~isempty(vad_cfg.noise_percentile) && ...
   isfield(vad_cfg, 'snr_margin_db') && ~isempty(vad_cfg.snr_margin_db)
    noise_db = prctile(frame_db, vad_cfg.noise_percentile);
    eff_thresh_db = max(eff_thresh_db, noise_db + vad_cfg.snr_margin_db);
    if isfield(vad_cfg, 'max_energy_thresh_db') && ~isempty(vad_cfg.max_energy_thresh_db)
        eff_thresh_db = min(eff_thresh_db, vad_cfg.max_energy_thresh_db);
    end
end

energy_mask = frame_db >= eff_thresh_db;
min_run = 3;
if isfield(vad_cfg, 'min_active_frames') && ~isempty(vad_cfg.min_active_frames)
    min_run = max(1, round(vad_cfg.min_active_frames));
end
core_mask = keep_min_run_length(energy_mask, min_run);
if ~any(core_mask)
    core_mask = energy_mask;
end

if ~any(core_mask)
    x_trimmed = x;
    vad_info.used_fallback = true;
    vad_info.fallback_reason = 'no_active_frames';
    return;
end

% Bridge short internal silence/stop-closure gaps (<= gap_bridge_frames)
gap_bridge = 0;
if isfield(vad_cfg, 'gap_bridge_frames') && ~isempty(vad_cfg.gap_bridge_frames)
    gap_bridge = max(0, round(vad_cfg.gap_bridge_frames));
end
if gap_bridge > 0
    core_mask = bridge_short_gaps(core_mask, gap_bridge);
end

% Select dominant (highest total linear energy) island or full outer span
use_dominant = isfield(vad_cfg, 'dominant_island_only') && logical(vad_cfg.dominant_island_only);
if use_dominant
    [first_idx, last_idx] = select_dominant_island(core_mask, frame_rms .^ 2);
else
    first_idx = find(core_mask, 1, 'first');
    last_idx = find(core_mask, 1, 'last');
end

% Stage 2: Outward ZCR endpoint expansion for weak unvoiced fricatives
if isfield(vad_cfg, 'zcr_thresh') && ~isempty(vad_cfg.zcr_thresh)
    zcr_thresh = vad_cfg.zcr_thresh;
    unvoiced_db_floor = -50;
    if isfield(vad_cfg, 'unvoiced_energy_thresh_db') && ~isempty(vad_cfg.unvoiced_energy_thresh_db)
        unvoiced_db_floor = vad_cfg.unvoiced_energy_thresh_db;
    end
    unvoiced_db_floor = max(unvoiced_db_floor, eff_thresh_db - 12);
    max_extend = 15;
    if isfield(vad_cfg, 'zcr_max_extend_frames') && ~isempty(vad_cfg.zcr_max_extend_frames)
        max_extend = max(0, round(vad_cfg.zcr_max_extend_frames));
    end

    % Expand onset backward while unvoiced fricative characteristics hold
    ext_steps = 0;
    while first_idx > 1 && ext_steps < max_extend
        prev_idx = first_idx - 1;
        if frame_zcr(prev_idx) >= zcr_thresh && frame_db(prev_idx) >= unvoiced_db_floor
            first_idx = prev_idx;
            ext_steps = ext_steps + 1;
        else
            break;
        end
    end

    % Expand offset forward while unvoiced fricative characteristics hold
    ext_steps = 0;
    while last_idx < num_frames && ext_steps < max_extend
        next_idx = last_idx + 1;
        if frame_zcr(next_idx) >= zcr_thresh && frame_db(next_idx) >= unvoiced_db_floor
            last_idx = next_idx;
            ext_steps = ext_steps + 1;
        else
            break;
        end
    end
end

% Stage 3: Symmetric hangover margin
hang = max(0, round(vad_cfg.hangover_frames));
start_frame = max(1, first_idx - hang);
end_frame = min(num_frames, last_idx + hang);

start_sample = (start_frame - 1) * hop_len + 1;
end_sample = min(n_samples, (end_frame - 1) * hop_len + frame_len);

x_candidate = x(start_sample:end_sample);

% Safety fallback if trimmed segment is shorter than minimum speech duration
if numel(x_candidate) < min_speech_samples
    x_trimmed = x;
    vad_info.start_frame = 1;
    vad_info.end_frame = double(num_frames);
    vad_info.start_sample = 1;
    vad_info.end_sample = double(n_samples);
    vad_info.used_fallback = true;
    vad_info.fallback_reason = 'below_min_speech_sec';
else
    x_trimmed = x_candidate;
    vad_info.start_frame = double(start_frame);
    vad_info.end_frame = double(end_frame);
    vad_info.start_sample = double(start_sample);
    vad_info.end_sample = double(end_sample);
    vad_info.trimmed_samples = double(numel(x_trimmed));
    vad_info.trimmed_duration_sec = double(numel(x_trimmed)) / max(fs, eps);
end

end

function out_mask = keep_min_run_length(mask, min_run)
% KEEP_MIN_RUN_LENGTH Retain only contiguous true runs of length >= min_run.
mask = logical(mask(:))';
out_mask = false(size(mask));
if min_run <= 1 || ~any(mask)
    out_mask = mask;
    return;
end

padded = [false, mask, false];
edges = diff(padded);
run_starts = find(edges == 1);
run_ends = find(edges == -1) - 1;
run_lengths = run_ends - run_starts + 1;

for k = 1:numel(run_starts)
    if run_lengths(k) >= min_run
        out_mask(run_starts(k):run_ends(k)) = true;
    end
end
end

function out_mask = bridge_short_gaps(mask, max_gap)
% BRIDGE_SHORT_GAPS Fill false gaps of length <= max_gap between true islands.
out_mask = logical(mask(:))';
if max_gap <= 0 || ~any(out_mask)
    return;
end
true_idx = find(out_mask);
for k = 1:(numel(true_idx) - 1)
    gap = true_idx(k + 1) - true_idx(k) - 1;
    if gap > 0 && gap <= max_gap
        out_mask(true_idx(k):true_idx(k + 1)) = true;
    end
end
end

function [best_start, best_end] = select_dominant_island(mask, frame_energy)
% SELECT_DOMINANT_ISLAND Pick contiguous true island with maximum total energy.
mask = logical(mask(:))';
padded = [false, mask, false];
edges = diff(padded);
run_starts = find(edges == 1);
run_ends = find(edges == -1) - 1;

best_energy = -Inf;
best_start = run_starts(1);
best_end = run_ends(end);
for k = 1:numel(run_starts)
    e_k = sum(frame_energy(run_starts(k):run_ends(k)));
    if e_k > best_energy
        best_energy = e_k;
        best_start = run_starts(k);
        best_end = run_ends(k);
    end
end
end
