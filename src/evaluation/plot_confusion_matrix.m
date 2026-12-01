function fig_paths = plot_confusion_matrix(metrics, out_dir, varargin)
% PLOT_CONFUSION_MATRIX Export a publication-ready confusion matrix figure.
%
% Syntax:
%   fig_paths = plot_confusion_matrix(metrics, out_dir)
%   fig_paths = plot_confusion_matrix(metrics, out_dir, 'FilePrefix', 'confusion_matrix_test', 'Title', '...')
%
% Inputs:
%   metrics   - Struct returned by compute_metrics().
%   out_dir   - Target directory for exported figures (created if missing).
%
% Optional Name-Value Parameters:
%   'FilePrefix' - Output filename stem without extension (default 'confusion_matrix').
%   'Title'      - Plot title (default includes overall accuracy and macro F1).
%
% Outputs:
%   fig_paths - Struct with .png and .fig paths written to disk.

p = inputParser;
addParameter(p, 'FilePrefix', 'confusion_matrix', @(v) ischar(v) || isstring(v));
addParameter(p, 'Title', '', @(v) ischar(v) || isstring(v));
parse(p, varargin{:});

file_prefix = char(p.Results.FilePrefix);
custom_title = char(p.Results.Title);

if ~isfolder(out_dir)
    mkdir(out_dir);
end

cm = metrics.confusion_matrix;
cm_pct = 100 * metrics.confusion_row_norm;
labels = cellstr(metrics.class_labels);
num_classes = numel(labels);

if isempty(custom_title)
    custom_title = sprintf('Confusion Matrix (Accuracy: %.2f%%, Macro F1: %.3f, N=%d)', ...
        metrics.accuracy_pct, metrics.macro_f1, metrics.num_samples);
end

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100, 100, 960, 820]);
cleanupObj = onCleanup(@() close_if_valid(fig));

ax = axes(fig);
imagesc(ax, cm_pct, [0, 100]);
colormap(ax, build_blue_cmap(256));
cb = colorbar(ax);
cb.Label.String = 'Row-Normalized Recall (%)';
cb.Label.FontSize = 11;

axis(ax, 'square');
set(ax, 'XTick', 1:num_classes, 'XTickLabel', labels, ...
    'YTick', 1:num_classes, 'YTickLabel', labels, ...
    'TickLength', [0, 0], 'FontSize', 10);
xtickangle(ax, 30);
xlabel(ax, 'Predicted Digit', 'FontSize', 12, 'FontWeight', 'bold');
ylabel(ax, 'True Digit', 'FontSize', 12, 'FontWeight', 'bold');
title(ax, custom_title, 'FontSize', 13, 'FontWeight', 'bold', 'Interpreter', 'none');

% Annotate every cell with percentage and raw count
hold(ax, 'on');
for r = 1:num_classes
    for c = 1:num_classes
        val_pct = cm_pct(r, c);
        val_cnt = cm(r, c);
        if val_cnt == 0 && r ~= c
            txt = '0';
            txt_color = [0.55, 0.58, 0.62];
        else
            txt = sprintf('%.1f%%\n(%d)', val_pct, round(val_cnt));
            if val_pct >= 52
                txt_color = [1, 1, 1];
            else
                txt_color = [0.1, 0.12, 0.15];
            end
        end
        text(ax, c, r, txt, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', 'Color', txt_color, ...
            'FontSize', 8.5, 'FontWeight', iff_weight(r == c));
    end
end

% Subtle grid lines separating classes
for k = 0.5:1:(num_classes + 0.5)
    plot(ax, [0.5, num_classes + 0.5], [k, k], '-', 'Color', [0.85, 0.88, 0.92], 'LineWidth', 0.6);
    plot(ax, [k, k], [0.5, num_classes + 0.5], '-', 'Color', [0.85, 0.88, 0.92], 'LineWidth', 0.6);
end
hold(ax, 'off');

png_path = fullfile(out_dir, [file_prefix, '.png']);
fig_path = fullfile(out_dir, [file_prefix, '.fig']);
exportgraphics(fig, png_path, 'Resolution', 300);
savefig(fig, fig_path);

fig_paths = struct('png', png_path, 'fig', fig_path);
end

function cmap = build_blue_cmap(n)
% BUILD_BLUE_CMAP Sequential white-to-navy colormap for confusion heatmaps.
anchors = [ ...
    0.98, 0.99, 1.00; ...
    0.78, 0.88, 0.96; ...
    0.36, 0.62, 0.84; ...
    0.08, 0.28, 0.55];
x_src = linspace(0, 1, size(anchors, 1));
x_dst = linspace(0, 1, n);
cmap = interp1(x_src, anchors, x_dst, 'linear');
end

function w = iff_weight(cond)
if cond
    w = 'bold';
else
    w = 'normal';
end
end

function close_if_valid(h)
if ishghandle(h)
    close(h);
end
end
