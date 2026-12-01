function [manifest, auditSummary] = audit_dataset(cfg)
% AUDIT_DATASET Scan and validate all raw .wav recordings in cfg.paths.raw_data.
%
% Syntax:
%   [manifest, auditSummary] = audit_dataset()
%   [manifest, auditSummary] = audit_dataset(cfg)
%
% Input:
%   cfg - Project configuration struct returned by project_config().
%         If omitted or empty, project_config() is called automatically.
%
% Outputs:
%   manifest     - Table with one row per valid .wav utterance (sorted by
%                  utt_index ascending) and columns:
%                  utterance_id, file_path, digit_label, persian_label,
%                  utt_index, fs, num_channels, bits_per_sample,
%                  num_samples, duration_sec, peak_abs, rms,
%                  is_clipped, is_near_silent, has_nonfinite.
%   auditSummary - Struct summarizing file counts, audio formats, duration
%                  statistics, amplitude extremes, and flagged anomalies.
%
% Example:
%   cfg = project_config();
%   [manifest, summary] = audit_dataset(cfg);

if nargin < 1 || isempty(cfg)
    cfg = project_config();
end

rawRoot = cfg.paths.raw_data;
if ~isfolder(rawRoot)
    error('ASR_AI:MissingRawDir', 'Raw data directory not found: %s', rawRoot);
end

clipThresh = 0.999;
nearSilentPeakThresh = 1e-3;
nearSilentRmsThresh = 1e-4;

% Pre-scan file count for preallocation
digitDirs = cfg.classes(:)';
fileLists = cell(numel(digitDirs), 1);
totalFiles = 0;
for i = 1:numel(digitDirs)
    d = digitDirs(i);
    dFolder = fullfile(rawRoot, num2str(d));
    if ~isfolder(dFolder)
        error('ASR_AI:MissingDigitDir', 'Expected digit directory missing: %s', dFolder);
    end
    files = dir(fullfile(dFolder, '*.wav'));
    fileLists{i} = files;
    totalFiles = totalFiles + numel(files);
end

if totalFiles == 0
    error('ASR_AI:EmptyDataset', 'No .wav files found under %s', rawRoot);
end

utterance_id    = strings(totalFiles, 1);
file_path       = strings(totalFiles, 1);
digit_label     = zeros(totalFiles, 1);
persian_label   = strings(totalFiles, 1);
utt_index       = zeros(totalFiles, 1);
fs              = zeros(totalFiles, 1);
num_channels    = zeros(totalFiles, 1);
bits_per_sample = zeros(totalFiles, 1);
num_samples     = zeros(totalFiles, 1);
duration_sec    = zeros(totalFiles, 1);
peak_abs        = zeros(totalFiles, 1);
rms_val         = zeros(totalFiles, 1);
is_clipped      = false(totalFiles, 1);
is_near_silent  = false(totalFiles, 1);
has_nonfinite   = false(totalFiles, 1);

digitCounts = zeros(1, numel(digitDirs));
projRootWithSep = [cfg.paths.project_root, filesep];

rowIdx = 0;
for i = 1:numel(digitDirs)
    d = digitDirs(i);
    files = fileLists{i};
    digitCounts(i) = numel(files);
    pLabel = string(cfg.persian_labels{i});

    for k = 1:numel(files)
        rowIdx = rowIdx + 1;
        fname = files(k).name;
        absPath = fullfile(files(k).folder, fname);

        tok = regexp(fname, '^(\d+)_(\d+)\.wav$', 'tokens', 'once');
        if isempty(tok)
            error('ASR_AI:InvalidFilename', ...
                'Unexpected .wav filename format (expected <digit>_<utt_index>.wav): %s', absPath);
        end
        fileDigit = str2double(tok{1});
        if fileDigit ~= d
            error('ASR_AI:DigitMismatch', ...
                'File %s is inside folder %d but filename prefix is %d.', absPath, d, fileDigit);
        end
        idxVal = str2double(tok{2});

        info = audioinfo(absPath);
        [x, readFs] = audioread(absPath);
        x = double(x);

        if readFs ~= info.SampleRate
            error('ASR_AI:SampleRateMismatch', ...
                'Sample rate mismatch between audioinfo (%g) and audioread (%g) in %s.', ...
                info.SampleRate, readFs, absPath);
        end

        nSamp = size(x, 1);
        nCh   = size(x, 2);
        xm    = mean(x, 2);
        pk    = max(abs(x(:)));
        rm    = sqrt(mean(xm .^ 2));
        nonFin = any(~isfinite(x(:)));

        % Store OS-portable relative path from project_root when possible
        if startsWith(absPath, projRootWithSep, 'IgnoreCase', ispc)
            relPath = absPath(numel(projRootWithSep) + 1:end);
        else
            relPath = absPath;
        end
        relPath = strrep(relPath, '\', '/');

        [~, stem, ~] = fileparts(fname);
        utterance_id(rowIdx)    = string(stem);
        file_path(rowIdx)       = string(relPath);
        digit_label(rowIdx)     = d;
        persian_label(rowIdx)   = pLabel;
        utt_index(rowIdx)       = idxVal;
        fs(rowIdx)              = double(info.SampleRate);
        num_channels(rowIdx)    = double(nCh);
        bits_per_sample(rowIdx) = double(info.BitsPerSample);
        num_samples(rowIdx)     = double(nSamp);
        duration_sec(rowIdx)    = double(nSamp) / double(info.SampleRate);
        peak_abs(rowIdx)        = pk;
        rms_val(rowIdx)         = rm;
        is_clipped(rowIdx)      = (pk >= clipThresh);
        is_near_silent(rowIdx)  = (pk < nearSilentPeakThresh) || (rm < nearSilentRmsThresh);
        has_nonfinite(rowIdx)   = nonFin;
    end
end

manifest = table( ...
    utterance_id, file_path, digit_label, persian_label, utt_index, ...
    fs, num_channels, bits_per_sample, num_samples, duration_sec, ...
    peak_abs, rms_val, is_clipped, is_near_silent, has_nonfinite, ...
    'VariableNames', { ...
        'utterance_id', 'file_path', 'digit_label', 'persian_label', 'utt_index', ...
        'fs', 'num_channels', 'bits_per_sample', 'num_samples', 'duration_sec', ...
        'peak_abs', 'rms', 'is_clipped', 'is_near_silent', 'has_nonfinite'});

manifest = sortrows(manifest, {'utt_index', 'digit_label'});

% Build structured audit summary
[uCh, ~, chGrp] = unique(manifest.num_channels);
chCounts = accumarray(chGrp, 1);

auditSummary = struct();
auditSummary.total_files            = height(manifest);
auditSummary.classes                = digitDirs;
auditSummary.digit_counts           = digitCounts;
auditSummary.sample_rates           = unique(manifest.fs)';
auditSummary.channel_counts         = uCh';
auditSummary.channel_file_counts    = chCounts';
auditSummary.bits_per_sample        = unique(manifest.bits_per_sample)';
auditSummary.duration_min           = min(manifest.duration_sec);
auditSummary.duration_median        = median(manifest.duration_sec);
auditSummary.duration_max           = max(manifest.duration_sec);
auditSummary.peak_min               = min(manifest.peak_abs);
auditSummary.peak_max               = max(manifest.peak_abs);
auditSummary.rms_min                = min(manifest.rms);
auditSummary.rms_median             = median(manifest.rms);
auditSummary.rms_max                = max(manifest.rms);
auditSummary.clip_threshold         = clipThresh;
auditSummary.near_silent_peak_thresh = nearSilentPeakThresh;
auditSummary.near_silent_rms_thresh  = nearSilentRmsThresh;
auditSummary.num_clipped            = sum(manifest.is_clipped);
auditSummary.num_near_silent        = sum(manifest.is_near_silent);
auditSummary.near_silent_utterances = manifest.utterance_id(manifest.is_near_silent);
auditSummary.num_nonfinite          = sum(manifest.has_nonfinite);
auditSummary.utt_index_min          = min(manifest.utt_index);
auditSummary.utt_index_max          = max(manifest.utt_index);
auditSummary.utt_index_unique_count = numel(unique(manifest.utt_index));

end
