function fig_paths = plot_training_curves(model_input, out_dir, varargin)
% PLOT_TRAINING_CURVES Export Baum-Welch log-likelihood convergence curves for digits 0..9.
%
% Syntax:
%   fig_paths = plot_training_curves(modelBundle, out_dir)
%   fig_paths = plot_training_curves(models, out_dir, 'FilePrefix', 'training_curves')
%
% Inputs:
%   model_input - Either a modelBundle struct (with .models), trainReport struct
%                 (with .perDigit), or 1xC cell/struct array of trained hmm structs.
%   out_dir     - Target directory for exported figures.
%
% Optional Name-Value Parameters:
%   'FilePrefix' - Output filename stem without extension (default 'training_curves').
%   'Title'      - Overall figure title.
%
% Outputs:
%   fig_paths - Struct with .png and .fig paths written to disk.

p = inputParser;
addParameter(p, 'FilePrefix', 'training_curves', @(v) ischar(v) || isstring(v));
addParameter(p, 'Title', 'Baum-Welch Log-Likelihood Convergence (Digits 0-9)', @(v) ischar(v) || isstring(v));
parse(p, varargin{:});

file_prefix = char(p.Results.FilePrefix);
fig_title = char(p.Results.Title);

if ~isfolder(out_dir)
    mkdir(out_dir);
end

% Normalize input into a 1xC struct array with digit, label, logLikHistory, converged
entries = extract_curve_entries(model_input);
num_classes = numel(entries);

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [80, 80, 1400, 680]);
cleanupObj = onCleanup(@() delete(fig(ishghandle(fig))));

nrows = 2;
ncols = ceil(num_classes / nrows);
tl = tiledlayout(fig, nrows, ncols, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, fig_title, 'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'none');

for c = 1:num_classes
    ax = nexttile(tl, c);
    ll = double(entries(c).logLikHistory(:)');
    ll_scaled = ll / 1e6;
    iters = 1:numel(ll);
    is_mono = (numel(ll) < 2) || all(diff(ll) >= -1e-9);

    plot(ax, iters, ll_scaled, '-o', 'Color', [0.12, 0.38, 0.68], ...
        'LineWidth', 1.6, 'MarkerSize', 4, 'MarkerFaceColor', [0.12, 0.38, 0.68]);
    hold(ax, 'on');
    if ~isempty(ll_scaled)
        plot(ax, iters(end), ll_scaled(end), 'p', 'MarkerSize', 9, ...
            'MarkerFaceColor', [0.15, 0.62, 0.32], 'MarkerEdgeColor', 'k');
    end
    hold(ax, 'off');

    grid(ax, 'on');
    xlim(ax, [1, max(2, numel(ll))]);
    xlabel(ax, 'EM Iteration', 'FontSize', 9);
    if mod(c - 1, ncols) == 0
        ylabel(ax, 'Log-Likelihood (\times 10^6)', 'FontSize', 9);
    end
    status_str = sprintf('conv=%d, mono=%d', double(entries(c).converged), double(is_mono));
    title(ax, sprintf('%s (%s)', entries(c).label, status_str), ...
        'FontSize', 10, 'FontWeight', 'bold', 'Interpreter', 'none');
end

png_path = fullfile(out_dir, [file_prefix, '.png']);
fig_path = fullfile(out_dir, [file_prefix, '.fig']);
exportgraphics(fig, png_path, 'Resolution', 300);
savefig(fig, fig_path);

fig_paths = struct('png', png_path, 'fig', fig_path);
end

function entries = extract_curve_entries(model_input)
if isstruct(model_input) && isfield(model_input, 'models')
    models = model_input.models;
elseif isstruct(model_input) && isfield(model_input, 'perDigit')
    pd = model_input.perDigit;
    entries = repmat(struct('digit', 0, 'label', '', 'logLikHistory', [], 'converged', false), 1, numel(pd));
    for i = 1:numel(pd)
        entries(i).digit = pd(i).digit;
        entries(i).label = char(pd(i).label);
        entries(i).logLikHistory = pd(i).logLikHistory;
        entries(i).converged = logical(pd(i).converged);
    end
    return;
else
    models = model_input;
end

if isstruct(models) && ~iscell(models)
    models = num2cell(models);
end

c_count = numel(models);
entries = repmat(struct('digit', 0, 'label', '', 'logLikHistory', [], 'converged', false), 1, c_count);
for i = 1:c_count
    m = models{i};
    entries(i).digit = m.digit;
    if isfield(m, 'label') && ~isempty(m.label)
        entries(i).label = char(m.label);
    else
        entries(i).label = sprintf('Digit %d', m.digit);
    end
    entries(i).logLikHistory = m.logLikHistory;
    if isfield(m, 'converged')
        entries(i).converged = logical(m.converged);
    else
        entries(i).converged = false;
    end
end
end
