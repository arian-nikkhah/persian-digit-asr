function [manifest, speakerSummary] = infer_speaker_groups(manifest)
% INFER_SPEAKER_GROUPS Infer speaker/session IDs from utt_index and digit cycles.
%
% Syntax:
%   [manifest, speakerSummary] = infer_speaker_groups(manifest)
%
% Input:
%   manifest - Utterance table produced by audit_dataset(), containing at least:
%              utt_index, digit_label, fs, num_channels, bits_per_sample,
%              duration_sec, rms.
%
% Outputs:
%   manifest       - Input table sorted by utt_index with column speaker_id
%                    (string, e.g., "SPK01" .. "SPK21") added/updated.
%   speakerSummary - Table with one row per inferred speaker_id summarizing
%                    utterance count, utt_index span, digit coverage, audio
%                    format consistency, and median duration/RMS.
%
% Rationale (Decision D002):
%   Raw recordings are numbered sequentially by utt_index across recording
%   sessions. Within each session, utterances iterate monotonically over
%   digits 0..9 (e.g., 0_1..0_7, 1_8..1_14, ..., 9_64..9_70). A backward jump
%   in digit_label (digit(i) < digit(i-1)), an utt_index gap (> 1), or a
%   change in native audio format (fs, num_channels, bits_per_sample) marks
%   a new recording session / speaker boundary.

requiredCols = {'utt_index', 'digit_label', 'fs', 'num_channels', 'bits_per_sample', 'duration_sec', 'rms'};
for i = 1:numel(requiredCols)
    if ~ismember(requiredCols{i}, manifest.Properties.VariableNames)
        error('ASR_AI:MissingColumn', 'manifest is missing required column: %s', requiredCols{i});
    end
end

manifest = sortrows(manifest, {'utt_index', 'digit_label'});
n = height(manifest);
if n == 0
    error('ASR_AI:EmptyManifest', 'manifest must contain at least one utterance.');
end

groupNum = zeros(n, 1);
currentGroup = 1;
groupNum(1) = currentGroup;

for i = 2:n
    digitWrapped = manifest.digit_label(i) < manifest.digit_label(i - 1);
    indexGap     = (manifest.utt_index(i) - manifest.utt_index(i - 1)) > 1;
    formatChange = (manifest.fs(i) ~= manifest.fs(i - 1)) || ...
                   (manifest.num_channels(i) ~= manifest.num_channels(i - 1)) || ...
                   (manifest.bits_per_sample(i) ~= manifest.bits_per_sample(i - 1));

    if digitWrapped || indexGap || formatChange
        currentGroup = currentGroup + 1;
    end
    groupNum(i) = currentGroup;
end

numSpeakers = currentGroup;
padWidth = max(2, ceil(log10(numSpeakers + 1)));
fmtSpec = sprintf('SPK%%0%dd', padWidth);

speaker_id = strings(n, 1);
for i = 1:n
    speaker_id(i) = string(sprintf(fmtSpec, groupNum(i)));
end
manifest.speaker_id = speaker_id;

% Build per-speaker summary and verify format homogeneity within each group
spkIds          = strings(numSpeakers, 1);
numUtterances   = zeros(numSpeakers, 1);
uttIndexStart   = zeros(numSpeakers, 1);
uttIndexEnd     = zeros(numSpeakers, 1);
minDigit        = zeros(numSpeakers, 1);
maxDigit        = zeros(numSpeakers, 1);
numUniqueDigits = zeros(numSpeakers, 1);
spkFs           = zeros(numSpeakers, 1);
spkChannels     = zeros(numSpeakers, 1);
spkBits         = zeros(numSpeakers, 1);
medianDurSec    = zeros(numSpeakers, 1);
medianRms       = zeros(numSpeakers, 1);

for s = 1:numSpeakers
    mask = (groupNum == s);
    sub = manifest(mask, :);

    uFs = unique(sub.fs);
    uCh = unique(sub.num_channels);
    uBt = unique(sub.bits_per_sample);
    if numel(uFs) > 1 || numel(uCh) > 1 || numel(uBt) > 1
        error('ASR_AI:InconsistentSpeakerFormat', ...
            'Speaker group %d exhibits non-uniform audio format.', s);
    end

    spkIds(s)          = sub.speaker_id(1);
    numUtterances(s)   = height(sub);
    uttIndexStart(s)   = min(sub.utt_index);
    uttIndexEnd(s)     = max(sub.utt_index);
    minDigit(s)        = min(sub.digit_label);
    maxDigit(s)        = max(sub.digit_label);
    numUniqueDigits(s) = numel(unique(sub.digit_label));
    spkFs(s)           = uFs(1);
    spkChannels(s)     = uCh(1);
    spkBits(s)         = uBt(1);
    medianDurSec(s)    = median(sub.duration_sec);
    medianRms(s)       = median(sub.rms);
end

speakerSummary = table( ...
    spkIds, numUtterances, uttIndexStart, uttIndexEnd, ...
    minDigit, maxDigit, numUniqueDigits, spkFs, spkChannels, spkBits, ...
    medianDurSec, medianRms, ...
    'VariableNames', { ...
        'speaker_id', 'num_utterances', 'utt_index_start', 'utt_index_end', ...
        'min_digit', 'max_digit', 'num_unique_digits', 'fs', 'num_channels', ...
        'bits_per_sample', 'median_duration_sec', 'median_rms'});

end
