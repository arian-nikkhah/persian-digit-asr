function pipeline_results = run_pipeline(varargin)
% RUN_PIPELINE End-to-end reproducible ASR.AI Persian Digit GMM-HMM pipeline.
%
% Executes and verifies all pipeline stages:
%   Stage 1: Configuration, seed initialization, dataset audit & 0%-overlap splits
%   Stage 2: Audio conditioning, spectral subtraction, VAD & 39-dim MFCC+CMVN
%   Stage 3: Log-domain left-to-right GMM-HMM training & convergence verification
%   Stage 4: Validation & held-out unseen-speaker Test evaluation
%   Stage 5: Publication-ready figure export & Charter v1.0 gate verification
%
% Syntax:
%   pipeline_results = run_pipeline()
%   pipeline_results = run_pipeline('ForceRecomputeSplits', false, ...
%       'ForceRecomputeFeatures', false, 'ForceRetrain', false, 'Verbose', true)
%
% Optional Name-Value Parameters:
%   'ForceRecomputeSplits'   - Re-run prepare_dataset() even if splits.mat exists (default false)
%   'ForceRecomputeFeatures' - Re-extract MFCC caches even if features_*.mat exist (default false)
%   'ForceRetrain'           - Re-train all 10 GMM-HMMs even if baseline_gmm_hmm.mat exists (default false)
%   'Verbose'                - Print stage-by-stage verification logs (default true)
%
% Output:
%   pipeline_results - Struct containing cfg, split_summary, feature_summary,
%                      train_report, val_results, test_results, figure_paths,
%                      and charter_gate.

p = inputParser;
addParameter(p, 'ForceRecomputeSplits', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'ForceRecomputeFeatures', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'ForceRetrain', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'Verbose', true, @(v) islogical(v) || isnumeric(v));
parse(p, varargin{:});
opts = p.Results;

force_splits   = logical(opts.ForceRecomputeSplits);
force_features = logical(opts.ForceRecomputeFeatures);
force_retrain  = logical(opts.ForceRetrain);
verbose        = logical(opts.Verbose);

t_pipeline = tic;

% Resolve project paths dynamically and add config/ and src/ to MATLAB path
script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
addpath(genpath(fullfile(project_root, 'config')));
addpath(genpath(fullfile(project_root, 'src')));

cfg = project_config();
set_seed(cfg.seed);
ensure_dir(cfg.paths.processed_data);
ensure_dir(cfg.paths.models_saved);
ensure_dir(cfg.paths.outputs);
ensure_dir(cfg.paths.figures);

if verbose
    fprintf('================================================================\n');
    fprintf(' %s (v%s)\n', cfg.project_name, cfg.version);
    fprintf('================================================================\n');
end

%% Stage 1: Dataset Audit & Speaker-Disjoint Splits
splits_path = fullfile(cfg.paths.processed_data, 'splits.mat');
manifest_path = fullfile(cfg.paths.processed_data, 'dataset_manifest.mat');

if force_splits || ~isfile(splits_path) || ~isfile(manifest_path)
    if verbose
        fprintf('\n[Stage 1] Running dataset audit and speaker-disjoint splitting...\n');
    end
    [manifest, splits_bundle, audit_summary, ~] = prepare_dataset(cfg);
else
    if verbose
        fprintf('\n[Stage 1] Loading cached manifest and speaker-disjoint splits...\n');
    end
    m_loaded = load(manifest_path, 'manifest', 'auditSummary');
    s_loaded = load(splits_path, 'splits');
    manifest = m_loaded.manifest;
    audit_summary = m_loaded.auditSummary;
    splits_bundle = s_loaded.splits;
end

% Hard Invariant Check: 0% speaker overlap across Train / Val / Test
ov_tv = intersect(splits_bundle.trainSpeakers, splits_bundle.valSpeakers);
ov_tt = intersect(splits_bundle.trainSpeakers, splits_bundle.testSpeakers);
ov_vt = intersect(splits_bundle.valSpeakers, splits_bundle.testSpeakers);
zero_speaker_overlap = isempty(ov_tv) && isempty(ov_tt) && isempty(ov_vt);
assert(zero_speaker_overlap, 'run_pipeline:SpeakerOverlap', ...
    'Speaker overlap detected across splits!');
assert(height(manifest) == 3682, 'run_pipeline:DatasetCountMismatch', ...
    'Expected 3,682 utterances in manifest, got %d.', height(manifest));

if verbose
    fprintf('[Stage 1] PASS: total=%d | train=%d (%d spk) | val=%d (%d spk) | test=%d (%d spk) | overlap=0%%\n', ...
        height(manifest), height(splits_bundle.train), numel(splits_bundle.trainSpeakers), ...
        height(splits_bundle.val), numel(splits_bundle.valSpeakers), ...
        height(splits_bundle.test), numel(splits_bundle.testSpeakers));
end

%% Stage 2: Audio Conditioning, Spectral Subtraction, VAD & 39-Dim MFCC+CMVN
train_feat_path = fullfile(cfg.paths.processed_data, 'features_train.mat');
val_feat_path   = fullfile(cfg.paths.processed_data, 'features_val.mat');
test_feat_path  = fullfile(cfg.paths.processed_data, 'features_test.mat');

if force_features || ~isfile(train_feat_path) || ~isfile(val_feat_path) || ~isfile(test_feat_path)
    if verbose
        fprintf('\n[Stage 2] Extracting 39-dim MFCC+Delta+DeltaDelta features...\n');
    end
    [train_features, train_feat_sum] = extract_dataset_features(splits_bundle.train, cfg, ...
        'SaveCache', true, 'CachePath', train_feat_path, 'Verbose', verbose);
    [val_features, val_feat_sum] = extract_dataset_features(splits_bundle.val, cfg, ...
        'SaveCache', true, 'CachePath', val_feat_path, 'Verbose', verbose);
    [test_features, test_feat_sum] = extract_dataset_features(splits_bundle.test, cfg, ...
        'SaveCache', true, 'CachePath', test_feat_path, 'Verbose', verbose);
else
    if verbose
        fprintf('\n[Stage 2] Loading cached 39-dim MFCC features...\n');
    end
    tf = load(train_feat_path, 'dataset_features', 'summary');
    vf = load(val_feat_path, 'dataset_features', 'summary');
    ef = load(test_feat_path, 'dataset_features', 'summary');
    train_features = tf.dataset_features; train_feat_sum = tf.summary;
    val_features   = vf.dataset_features; val_feat_sum   = vf.summary;
    test_features  = ef.dataset_features; test_feat_sum  = ef.summary;
end

% Hard Invariant Check: Zero NaN/Inf and valid feature shapes across all splits
nan_train = sum(cellfun(@(f) any(~isfinite(f(:))), train_features.features));
nan_val   = sum(cellfun(@(f) any(~isfinite(f(:))), val_features.features));
nan_test  = sum(cellfun(@(f) any(~isfinite(f(:))), test_features.features));
zero_feat_nan_inf = (nan_train == 0) && (nan_val == 0) && (nan_test == 0);
assert(zero_feat_nan_inf, 'run_pipeline:NonFiniteFeatures', 'Non-finite values found in cached features!');

if verbose
    fprintf('[Stage 2] PASS: dim=%d | nan_inf=0 | frames: train=[%d..%d], val=[%d..%d], test=[%d..%d]\n', ...
        cfg.features.feat_dim, train_feat_sum.min_frames, train_feat_sum.max_frames, ...
        val_feat_sum.min_frames, val_feat_sum.max_frames, ...
        test_feat_sum.min_frames, test_feat_sum.max_frames);
end

%% Stage 3: Left-to-Right GMM-HMM Training & Convergence Verification
bundle_path = fullfile(cfg.paths.models_saved, 'baseline_gmm_hmm.mat');
if force_retrain || ~isfile(bundle_path)
    if verbose
        fprintf('\n[Stage 3] Training 10 left-to-right GMM-HMMs (S=%d, K=%d, varFloor=%.2f)...\n', ...
            cfg.hmm.numStates, cfg.hmm.numMix, cfg.hmm.varFloor);
    end
    [model_bundle, train_report] = train_all_digit_models(train_features, cfg, ...
        'ValFeatures', val_features, 'SaveCheckpoints', true, ...
        'SaveBundle', true, 'SavePath', bundle_path, 'Verbose', verbose);
else
    if verbose
        fprintf('\n[Stage 3] Loading trained GMM-HMM bundle from %s...\n', bundle_path);
    end
    mb_loaded = load(bundle_path, 'modelBundle', 'trainReport');
    model_bundle = mb_loaded.modelBundle;
    train_report = mb_loaded.trainReport;
end

assert(train_report.allMonotonic, 'run_pipeline:NonMonotonicBW', ...
    'Non-monotonic Baum-Welch log-likelihood detected!');
assert(~train_report.anyNaNInf, 'run_pipeline:NonFiniteModel', ...
    'NaN/Inf detected in trained GMM-HMM parameters!');

if verbose
    fprintf('[Stage 3] PASS: 10 digit models | allMonotonic=%d | anyNaNInf=%d | trainElapsed=%.2fs\n', ...
        double(train_report.allMonotonic), double(train_report.anyNaNInf), train_report.totalElapsedSec);
end

%% Stage 4: Validation & Held-Out Unseen-Speaker Test Evaluation
if verbose
    fprintf('\n[Stage 4] Evaluating Validation and Held-Out Test Splits...\n');
end

[val_results, ~] = evaluate_asr(model_bundle, val_features, cfg, ...
    'SplitName', 'val', 'SaveResults', false, ...
    'ExportFigures', true, 'FiguresDir', cfg.paths.figures, ...
    'FilePrefix', 'confusion_matrix_val', 'Verbose', verbose);

[test_results, ~] = evaluate_asr(model_bundle, test_features, cfg, ...
    'SplitName', 'test', 'SaveResults', true, 'SaveDir', cfg.paths.outputs, ...
    'ExportFigures', true, 'FiguresDir', cfg.paths.figures, ...
    'FilePrefix', 'confusion_matrix_test', 'Verbose', verbose);

%% Stage 5: Training Convergence & Feature Diagnostic Figures
if verbose
    fprintf('\n[Stage 5] Exporting training & feature diagnostic figures to %s...\n', cfg.paths.figures);
end

train_fig_paths = plot_training_curves(model_bundle, cfg.paths.figures, ...
    'FilePrefix', 'training_curves');

% Pick a representative test utterance for DSP/feature diagnostics
sample_idx = find(test_features.labels == 6, 1, 'first');
if isempty(sample_idx)
    sample_idx = 1;
end
sample_rel = char(test_features.file_paths(sample_idx));
sample_abs = fullfile(cfg.paths.project_root, sample_rel);
sample_lbl = sprintf('%s (%s)', char(test_features.utterance_ids(sample_idx)), ...
    cfg.persian_labels{test_features.labels(sample_idx) + 1});

feat_fig_paths = plot_feature_diagnostics(sample_abs, cfg, cfg.paths.figures, ...
    'DatasetFeatures', test_features, 'FilePrefix', 'feature_diagnostics', ...
    'SampleLabel', sample_lbl);

figure_paths = struct( ...
    'confusion_matrix_test', test_results.fig_paths, ...
    'confusion_matrix_val',  val_results.fig_paths, ...
    'training_curves',       train_fig_paths, ...
    'feature_diagnostics',   feat_fig_paths);

%% Stage 6: Charter v1.0 Acceptance Gate Summary
charter_gate = struct();
charter_gate.zero_speaker_overlap = zero_speaker_overlap;
charter_gate.zero_nan_inf         = zero_feat_nan_inf && test_results.charter_checks.numerical_pass && ~train_report.anyNaNInf;
charter_gate.monotonic_bw         = train_report.allMonotonic;
charter_gate.no_collapsed_classes = test_results.metrics.no_collapsed_classes;
charter_gate.test_accuracy_pct    = test_results.metrics.accuracy_pct;
charter_gate.test_min_f1          = test_results.metrics.min_f1;
charter_gate.accuracy_pass        = test_results.charter_checks.accuracy_pass;
charter_gate.min_f1_pass          = test_results.charter_checks.min_f1_pass;
charter_gate.all_passed           = charter_gate.zero_speaker_overlap && ...
                                    charter_gate.zero_nan_inf && ...
                                    charter_gate.monotonic_bw && ...
                                    charter_gate.no_collapsed_classes && ...
                                    charter_gate.accuracy_pass && ...
                                    charter_gate.min_f1_pass;

total_elapsed = toc(t_pipeline);

if verbose
    fprintf('\n================================================================\n');
    fprintf(' CHARTER v1.0 FINAL VERIFICATION GATE (Elapsed: %.2fs)\n', total_elapsed);
    fprintf('----------------------------------------------------------------\n');
    fprintf(' 0%% Speaker Overlap      : %s\n', pass_str(charter_gate.zero_speaker_overlap));
    fprintf(' Zero NaN / Inf          : %s\n', pass_str(charter_gate.zero_nan_inf));
    fprintf(' Monotonic Baum-Welch    : %s\n', pass_str(charter_gate.monotonic_bw));
    fprintf(' No Collapsed Classes    : %s\n', pass_str(charter_gate.no_collapsed_classes));
    fprintf(' Test Accuracy >= 85.0%%  : %s (%.2f%%)\n', pass_str(charter_gate.accuracy_pass), charter_gate.test_accuracy_pct);
    fprintf(' Min Digit F1 >= 0.75    : %s (%.4f)\n', pass_str(charter_gate.min_f1_pass), charter_gate.test_min_f1);
    fprintf(' OVERALL CHARTER GATE    : %s\n', pass_str(charter_gate.all_passed));
    fprintf('================================================================\n');
end

pipeline_results = struct( ...
    'cfg',             cfg, ...
    'audit_summary',   audit_summary, ...
    'split_summary',   splits_bundle.summary, ...
    'feature_summary', struct('train', train_feat_sum, 'val', val_feat_sum, 'test', test_feat_sum), ...
    'train_report',    train_report, ...
    'val_results',     val_results, ...
    'test_results',    test_results, ...
    'figure_paths',    figure_paths, ...
    'charter_gate',    charter_gate, ...
    'total_elapsed_sec', total_elapsed);

end

function s = pass_str(flag)
if flag
    s = 'PASS';
else
    s = 'FAIL';
end
end
