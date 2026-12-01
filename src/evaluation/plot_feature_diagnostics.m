function fig_paths = plot_feature_diagnostics(sample_file, cfg, out_dir, varargin)
% PLOT_FEATURE_DIAGNOSTICS Export waveform/VAD and 39-dim MFCC diagnostic plots.
%
% Syntax:
%   fig_paths = plot_feature_diagnostics(sample_file, cfg, out_dir)
%   fig_paths = plot_feature_diagnostics(sample_file, cfg, out_dir, ...
%       'DatasetFeatures', dataset_features, 'FilePrefix', 'feature_diagnostics', 'SampleLabel', '...')
%
% Inputs:
%   sample_file - Path to a representative .wav utterance.
%   cfg         - Project configuration struct from project_config().
%   out_dir     - Output directory for exported figures.
%
% Optional Name-Value Parameters:
%   'DatasetFeatures' - Optional dataset_features struct (to plot frame-length
%                       distribution across the split).
%   'FilePrefix'      - Output stem without extension (default 'feature_diagnostics').
%   'SampleLabel'     - Human-readable label for the sample utterance.
%
% Outputs:
%   fig_paths - Struct with .png and .fig paths written to disk.

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

p = inputParser;
addParameter(p, 'DatasetFeatures', [], @(v) isempty(v) || isstruct(v));
addParameter(p, 'FilePrefix', 'feature_diagnostics', @(v) ischar(v) || isstring(v));
addParameter(p, 'SampleLabel', '', @(v) ischar(v) || isstring(v));
parse(p, varargin{:});

dataset_features = p.Results.DatasetFeatures;
file_prefix = char(p.Results.FilePrefix);
sample_label = char(p.Results.SampleLabel);

if ~isfolder(out_dir)
    mkdir(out_dir);
end

% Condition sample utterance and extract 39-dim MFCCs
[x_std, fs, ~] = load_and_standardize_audio(sample_file, cfg);
[x_trim, fs, prep_info] = preprocess_utterance(sample_file, cfg);
vad_info = prep_info.vad_info;
[feat, feat_info] = extract_mfcc_features(x_trim, fs, cfg);

t_raw = (0:(numel(x_std) - 1)) / fs;
t_start = (vad_info.start_sample - 1) / fs;
t_end = (vad_info.end_sample - 1) / fs;

if isempty(sample_label)
    [~, stem, ext] = fileparts(char(sample_file));
    sample_label = [stem, ext];
end

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 1080, 920]);
cleanupObj = onCleanup(@() close_if_valid(fig));
tl = tiledlayout(fig, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, sprintf('DSP & Acoustic Feature Diagnostics — %s', sample_label), ...
    'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'none');

% Panel 1: Standardized waveform + VAD endpoints
ax1 = nexttile(tl, 1);
plot(ax1, t_raw, x_std, 'Color', [0.20, 0.42, 0.68], 'LineWidth', 0.8);
hold(ax1, 'on');
yl = max(abs(x_std)) * 1.1;
if yl <= 0
    yl = 1;
end
xline(ax1, t_start, '--', 'Color', [0.85, 0.25, 0.15], 'LineWidth', 1.6, ...
    'Label', sprintf('VAD Onset (%.2fs)', t_start), 'LabelVerticalAlignment', 'top');
xline(ax1, t_end, '--', 'Color', [0.85, 0.25, 0.15], 'LineWidth', 1.6, ...
    'Label', sprintf('VAD Offset (%.2fs)', t_end), 'LabelVerticalAlignment', 'top');
hold(ax1, 'off');
ylim(ax1, [-yl, yl]);
xlim(ax1, [0, max(t_raw)]);
grid(ax1, 'on');
ylabel(ax1, 'Amplitude', 'FontSize', 10, 'FontWeight', 'bold');
xlabel(ax1, 'Time (s)', 'FontSize', 10);
title(ax1, sprintf('Standardized 16 kHz Mono Waveform & Energy+ZCR VAD (%.2fs -> %.2fs, Fallback=%d)', ...
    vad_info.orig_duration_sec, vad_info.trimmed_duration_sec, double(vad_info.used_fallback)), ...
    'FontSize', 11);

% Panel 2: 39-dim MFCC + Delta + Delta-Delta CMVN heatmap
ax2 = nexttile(tl, 2);
hop_sec = cfg.features.hop_ms * 1e-3;
t_frames = (0:(feat_info.num_frames - 1)) * hop_sec;
imagesc(ax2, t_frames, 1:size(feat, 1), feat, [-3, 3]);
axis(ax2, 'xy');
colormap(ax2, 'parula');
cb = colorbar(ax2);
cb.Label.String = 'CMVN Value (z-score)';
hold(ax2, 'on');
yline(ax2, 13.5, 'w-', 'LineWidth', 1.5);
yline(ax2, 26.5, 'w-', 'LineWidth', 1.5);
hold(ax2, 'off');
yticks(ax2, [7, 20, 33]);
yticklabels(ax2, {'Static (1-13)', 'Delta (14-26)', 'Delta2 (27-39)'});
ylabel(ax2, 'Feature Block', 'FontSize', 10, 'FontWeight', 'bold');
xlabel(ax2, 'Trimmed Frame Time (s)', 'FontSize', 10);
title(ax2, sprintf('39-Dim MFCC + \\Delta + \\Delta\\Delta (CMVN, T=%d frames, max|mean|=%.1e)', ...
    feat_info.num_frames, feat_info.max_abs_mean), 'FontSize', 11);

% Panel 3: Split frame-length distribution or per-dimension CMVN std check
ax3 = nexttile(tl, 3);
if ~isempty(dataset_features) && isfield(dataset_features, 'num_frames')
    histogram(ax3, dataset_features.num_frames, 30, ...
        'FaceColor', [0.22, 0.55, 0.45], 'EdgeColor', 'w', 'FaceAlpha', 0.85);
    hold(ax3, 'on');
    med_t = median(dataset_features.num_frames);
    xline(ax3, med_t, '--r', 'LineWidth', 1.6, ...
        'Label', sprintf('Median = %.0f frames', med_t), 'LabelOrientation', 'horizontal');
    hold(ax3, 'off');
    grid(ax3, 'on');
    xlabel(ax3, 'Trimmed Frame Count T_i (10 ms hop)', 'FontSize', 10);
    ylabel(ax3, 'Utterance Count', 'FontSize', 10, 'FontWeight', 'bold');
    title(ax3, sprintf('Split Frame Count Distribution (N=%d, min T=%d, max T=%d)', ...
        numel(dataset_features.num_frames), min(dataset_features.num_frames), max(dataset_features.num_frames)), ...
        'FontSize', 11);
else
    dim_std = std(feat, 0, 2);
    bar(ax3, 1:size(feat, 1), dim_std, 'FaceColor', [0.22, 0.55, 0.45]);
    grid(ax3, 'on');
    xlabel(ax3, 'Feature Dimension (1..39)', 'FontSize', 10);
    ylabel(ax3, 'Frame Std Dev', 'FontSize', 10, 'FontWeight', 'bold');
    title(ax3, 'Per-Dimension Standard Deviation After Per-Utterance CMVN', 'FontSize', 11);
end

png_path = fullfile(out_dir, [file_prefix, '.png']);
fig_path = fullfile(out_dir, [file_prefix, '.fig']);
exportgraphics(fig, png_path, 'Resolution', 300);
savefig(fig, fig_path);

fig_paths = struct('png', png_path, 'fig', fig_path);
end

function close_if_valid(h)
if ishghandle(h)
    close(h);
end
end
