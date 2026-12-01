function [dataset_features, summary] = extract_dataset_features(split_table, cfg, varargin)
% EXTRACT_DATASET_FEATURES Batch-extract [39, T] MFCC features for a dataset split.
%
% Syntax:
%   [dataset_features, summary] = extract_dataset_features(split_table, cfg)
%   [dataset_features, summary] = extract_dataset_features(split_table, cfg, ...
%       'SaveCache', true, 'CachePath', path_to_mat, 'Verbose', true)
%
% Inputs:
%   split_table - MATLAB table with at least columns 'file_path' and 'digit_label'
%                 (and optional 'utterance_id', 'speaker_id').
%   cfg         - Configuration struct from project_config() (optional).
%
% Optional Name-Value Parameters:
%   'SaveCache' - Logical flag to save extracted bundle to .mat (default false).
%   'CachePath' - Target .mat path when SaveCache is true.
%   'Verbose'   - Logical flag to print progress updates (default true).
%
% Outputs:
%   dataset_features - Struct containing:
%       .features             : N x 1 cell array of double [39, T_i] matrices
%       .labels               : N x 1 double vector of digit labels (0..9)
%       .utterance_ids        : N x 1 string array
%       .speaker_ids          : N x 1 string array
%       .file_paths           : N x 1 string array
%       .num_frames           : N x 1 double vector of frame counts T_i
%       .durations_orig_sec   : N x 1 double vector
%       .durations_trimmed_sec: N x 1 double vector
%       .used_vad_fallback    : N x 1 logical vector
%   summary          - Struct with verification metrics (num_utterances, feat_dim,
%                      min/median/max frames & trimmed durations, num_nan_or_inf,
%                      num_vad_fallbacks, elapsed_sec).

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

p = inputParser;
addParameter(p, 'SaveCache', false, @(v) islogical(v) || isnumeric(v));
addParameter(p, 'CachePath', '', @(v) ischar(v) || isstring(v));
addParameter(p, 'Verbose', true, @(v) islogical(v) || isnumeric(v));
parse(p, varargin{:});

save_cache = logical(p.Results.SaveCache);
cache_path = char(p.Results.CachePath);
verbose = logical(p.Results.Verbose);

if ~istable(split_table)
    error('ASR:InvalidInput', 'split_table must be a MATLAB table.');
end
if ~all(ismember({'file_path', 'digit_label'}, split_table.Properties.VariableNames))
    error('ASR:MissingColumns', 'split_table must contain file_path and digit_label.');
end

t_start = tic;
n_utt = height(split_table);

features = cell(n_utt, 1);
labels = double(split_table.digit_label);
file_paths = string(split_table.file_path);

if ismember('utterance_id', split_table.Properties.VariableNames)
    utterance_ids = string(split_table.utterance_id);
else
    utterance_ids = strings(n_utt, 1);
    for i = 1:n_utt
        [~, fname] = fileparts(char(file_paths(i)));
        utterance_ids(i) = string(fname);
    end
end

if ismember('speaker_id', split_table.Properties.VariableNames)
    speaker_ids = string(split_table.speaker_id);
else
    speaker_ids = strings(n_utt, 1);
end

num_frames = zeros(n_utt, 1, 'double');
durations_orig_sec = zeros(n_utt, 1, 'double');
durations_trimmed_sec = zeros(n_utt, 1, 'double');
used_vad_fallback = false(n_utt, 1);
num_nan_or_inf = 0;

for i = 1:n_utt
    [x_proc, fs, prep_info] = preprocess_utterance(file_paths(i), cfg);
    [feat_i, feat_info] = extract_mfcc_features(x_proc, fs, cfg);

    if any(~isfinite(feat_i), 'all')
        num_nan_or_inf = num_nan_or_inf + 1;
    end

    features{i} = feat_i;
    num_frames(i) = feat_info.num_frames;
    durations_orig_sec(i) = prep_info.load_info.orig_duration_sec;
    durations_trimmed_sec(i) = prep_info.final_duration_sec;
    used_vad_fallback(i) = prep_info.vad_info.used_fallback;

    if verbose && (mod(i, 500) == 0 || i == n_utt)
        fprintf('[extract_dataset_features] Processed %d/%d utterances...\n', i, n_utt);
    end
end

elapsed_sec = toc(t_start);

dataset_features = struct( ...
    'features', {features}, ...
    'labels', labels, ...
    'utterance_ids', utterance_ids, ...
    'speaker_ids', speaker_ids, ...
    'file_paths', file_paths, ...
    'num_frames', num_frames, ...
    'durations_orig_sec', durations_orig_sec, ...
    'durations_trimmed_sec', durations_trimmed_sec, ...
    'used_vad_fallback', used_vad_fallback ...
);

summary = struct( ...
    'num_utterances', double(n_utt), ...
    'feat_dim', double(cfg.features.feat_dim), ...
    'min_frames', double(min(num_frames)), ...
    'median_frames', double(median(num_frames)), ...
    'max_frames', double(max(num_frames)), ...
    'min_trimmed_sec', double(min(durations_trimmed_sec)), ...
    'median_trimmed_sec', double(median(durations_trimmed_sec)), ...
    'max_trimmed_sec', double(max(durations_trimmed_sec)), ...
    'num_nan_or_inf', double(num_nan_or_inf), ...
    'num_vad_fallbacks', double(sum(used_vad_fallback)), ...
    'elapsed_sec', double(elapsed_sec) ...
);

if save_cache
    if isempty(cache_path)
        cache_path = fullfile(cfg.paths.processed_data, 'features_dataset.mat');
    end
    cache_dir = fileparts(cache_path);
    if ~isempty(cache_dir) && ~isfolder(cache_dir)
        mkdir(cache_dir);
    end
    cfg_audio = cfg.audio; %#ok<NASGU>
    cfg_features = cfg.features; %#ok<NASGU>
    save(cache_path, 'dataset_features', 'summary', 'cfg_audio', 'cfg_features', '-v7.3');
    if verbose
        fprintf('[extract_dataset_features] Saved feature cache to %s\n', cache_path);
    end
end

end
