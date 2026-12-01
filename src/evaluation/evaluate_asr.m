function [eval_results, metrics] = evaluate_asr(model_bundle, dataset_features, cfg, varargin)
% EVALUATE_ASR Evaluate trained GMM-HMMs on a dataset split and check Charter targets.
%
% Syntax:
%   [eval_results, metrics] = evaluate_asr(model_bundle, dataset_features, cfg)
%   [eval_results, metrics] = evaluate_asr(..., 'SplitName', 'test', 'SaveResults', true, 'ExportFigures', true)
%
% Inputs:
%   model_bundle     - Trained modelBundle struct (with .models, .classes, .labels)
%                      or 1xC cell array of hmm structs.
%   dataset_features - Struct from extract_dataset_features() with .features,
%                      .labels, .utterance_ids, .speaker_ids.
%   cfg              - Project configuration struct from project_config().
%
% Optional Name-Value Parameters:
%   'SplitName'     - Label for evaluated split (default 'test').
%   'SaveResults'   - Save eval_results.mat + CSV/JSON summaries (default false).
%   'SaveDir'       - Directory for saved evaluation files (default cfg.paths.outputs).
%   'ExportFigures' - Export confusion matrix figure (default false).
%   'FiguresDir'    - Directory for exported figures (default cfg.paths.figures).
%   'FilePrefix'    - Confusion matrix filename prefix (default 'confusion_matrix_<SplitName>').
%   'Verbose'       - Print evaluation report to console (default true).
%
% Outputs:
%   eval_results - Comprehensive evaluation struct (predictions, scores, metrics,
%                  speaker_table, charter_checks, pred_info, paths).
%   metrics      - Classification metrics struct returned by compute_metrics().

if nargin < 3 || isempty(cfg)
    cfg = project_config();
end

p = inputParser;
addParameter(p, 'SplitName', 'test', @(v) ischar(v) || isstring(v));
addParameter(p, 'SaveResults', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'SaveDir', cfg.paths.outputs, @(v) ischar(v) || isstring(v));
addParameter(p, 'ExportFigures', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'FiguresDir', cfg.paths.figures, @(v) ischar(v) || isstring(v));
addParameter(p, 'FilePrefix', '', @(v) ischar(v) || isstring(v));
addParameter(p, 'Verbose', true, @(v) islogical(v) || isnumeric(v));
parse(p, varargin{:});
opts = p.Results;

split_name = char(opts.SplitName);
save_results = logical(opts.SaveResults);
export_figures = logical(opts.ExportFigures);
verbose = logical(opts.Verbose);
file_prefix = char(opts.FilePrefix);
if isempty(file_prefix)
    file_prefix = sprintf('confusion_matrix_%s', split_name);
end

% Verify zero NaN/Inf in input features prior to decoding
feat_nan_inf = sum(cellfun(@(f) any(~isfinite(f(:))), dataset_features.features));
if feat_nan_inf > 0
    error('evaluate_asr:NonFiniteFeatures', ...
        'Input %s features contain NaN/Inf in %d utterances.', split_name, feat_nan_inf);
end

[y_pred, scores_mat, confidence_vec, pred_info] = predict_dataset( ...
    model_bundle, dataset_features.features, cfg.classes, cfg.persian_labels);
y_true = double(dataset_features.labels(:));

metrics = compute_metrics(y_true, y_pred, cfg.classes, cfg.persian_labels);

% Per-speaker accuracy and confidence breakdown
speaker_table = table();
if isfield(dataset_features, 'speaker_ids') && ~isempty(dataset_features.speaker_ids)
    spk_ids = string(dataset_features.speaker_ids(:));
    u_spk = sort(unique(spk_ids));
    n_spk = numel(u_spk);
    spk_utt = zeros(n_spk, 1);
    spk_cor = zeros(n_spk, 1);
    spk_acc = zeros(n_spk, 1);
    spk_conf = zeros(n_spk, 1);
    for s = 1:n_spk
        m = (spk_ids == u_spk(s));
        spk_utt(s) = sum(m);
        spk_cor(s) = sum(y_pred(m) == y_true(m));
        spk_acc(s) = 100 * spk_cor(s) / max(spk_utt(s), 1);
        spk_conf(s) = mean(confidence_vec(m));
    end
    speaker_table = table(u_spk, spk_utt, spk_cor, spk_acc, spk_conf, ...
        'VariableNames', {'SpeakerID', 'NumUtterances', 'NumCorrect', 'AccuracyPct', 'MeanMargin'});
end

% Charter v1.0 quantitative acceptance checks
charter_checks = struct();
charter_checks.accuracy_target_pct = 85.0;
charter_checks.min_f1_target       = 0.75;
charter_checks.accuracy_pass       = (metrics.accuracy_pct >= 85.0);
charter_checks.min_f1_pass         = (metrics.min_f1 >= 0.75);
charter_checks.no_collapsed_pass   = metrics.no_collapsed_classes;
charter_checks.numerical_pass      = (feat_nan_inf == 0) && (pred_info.numNaN == 0) && (pred_info.numInf == 0);
charter_checks.all_eval_pass       = charter_checks.accuracy_pass && charter_checks.min_f1_pass && ...
                                     charter_checks.no_collapsed_pass && charter_checks.numerical_pass;

fig_paths = struct('png', '', 'fig', '');
if export_figures
    fig_title = sprintf('%s Confusion Matrix (Acc: %.2f%%, Min F1: %.3f, N=%d)', ...
        upper(split_name), metrics.accuracy_pct, metrics.min_f1, metrics.num_samples);
    fig_paths = plot_confusion_matrix(metrics, char(opts.FiguresDir), ...
        'FilePrefix', file_prefix, 'Title', fig_title);
end

eval_results = struct();
eval_results.split_name     = split_name;
eval_results.y_true         = y_true;
eval_results.y_pred         = y_pred;
eval_results.scores_mat     = scores_mat;
eval_results.confidence_vec = confidence_vec;
eval_results.pred_info      = pred_info;
eval_results.metrics        = metrics;
eval_results.speaker_table  = speaker_table;
eval_results.charter_checks = charter_checks;
eval_results.fig_paths      = fig_paths;
eval_results.evaluated_at   = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));

if isfield(dataset_features, 'utterance_ids')
    eval_results.utterance_ids = dataset_features.utterance_ids(:);
end
if isfield(dataset_features, 'speaker_ids')
    eval_results.speaker_ids = dataset_features.speaker_ids(:);
end

if save_results
    save_dir = char(opts.SaveDir);
    if ~isfolder(save_dir)
        mkdir(save_dir);
    end

    mat_path = fullfile(save_dir, 'eval_results.mat');
    save(mat_path, 'eval_results', 'metrics');

    writetable(metrics.per_class_table, fullfile(save_dir, 'eval_per_class.csv'));
    if ~isempty(speaker_table)
        writetable(speaker_table, fullfile(save_dir, 'eval_per_speaker.csv'));
    end

    json_summary = struct( ...
        'split_name', split_name, ...
        'num_utterances', metrics.num_samples, ...
        'num_correct', metrics.num_correct, ...
        'accuracy_pct', metrics.accuracy_pct, ...
        'macro_precision', metrics.macro_precision, ...
        'macro_recall', metrics.macro_recall, ...
        'macro_f1', metrics.macro_f1, ...
        'weighted_f1', metrics.weighted_f1, ...
        'min_f1', metrics.min_f1, ...
        'no_collapsed_classes', metrics.no_collapsed_classes, ...
        'num_nan', pred_info.numNaN, ...
        'num_inf', pred_info.numInf, ...
        'mean_confidence_margin', pred_info.meanConfidence, ...
        'charter_checks', charter_checks, ...
        'evaluated_at', eval_results.evaluated_at);
    fid = fopen(fullfile(save_dir, 'eval_summary.json'), 'w');
    if fid ~= -1
        fprintf(fid, '%s\n', jsonencode(json_summary, 'PrettyPrint', true));
        fclose(fid);
    end
end

if verbose
    fprintf('\n=== Evaluation Report [%s] ===\n', upper(split_name));
    fprintf('Accuracy: %.2f%% (%d/%d) | Macro F1: %.4f | Min F1: %.4f | Mean Margin: %.2f | NaN=%d Inf=%d\n', ...
        metrics.accuracy_pct, metrics.num_correct, metrics.num_samples, ...
        metrics.macro_f1, metrics.min_f1, pred_info.meanConfidence, ...
        pred_info.numNaN, pred_info.numInf);
    disp(metrics.per_class_table);
    if ~isempty(speaker_table)
        disp(speaker_table);
    end
    fprintf('Charter Targets -> Acc>=85%%: %d | MinF1>=0.75: %d | NoCollapse: %d | Finite: %d\n', ...
        charter_checks.accuracy_pass, charter_checks.min_f1_pass, ...
        charter_checks.no_collapsed_pass, charter_checks.numerical_pass);
end

end
