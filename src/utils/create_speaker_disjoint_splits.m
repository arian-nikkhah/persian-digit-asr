function [manifest, splits] = create_speaker_disjoint_splits(manifest, cfg)
% CREATE_SPEAKER_DISJOINT_SPLITS Partition utterances into Train/Val/Test with 0% speaker overlap.
%
% Syntax:
%   [manifest, splits] = create_speaker_disjoint_splits(manifest)
%   [manifest, splits] = create_speaker_disjoint_splits(manifest, cfg)
%
% Inputs:
%   manifest - Utterance table containing speaker_id and digit_label.
%   cfg      - Project configuration struct from project_config() (optional).
%              Uses cfg.seed, cfg.classes, cfg.splits.train_ratio,
%              cfg.splits.val_ratio, cfg.splits.test_ratio, and
%              cfg.splits.require_zero_speaker_overlap.
%
% Outputs:
%   manifest - Input table with string column 'split' ("train"|"val"|"test").
%   splits   - Struct containing:
%              .train, .val, .test (tables)
%              .trainSpeakers, .valSpeakers, .testSpeakers (string [K,1])
%              .summary (struct with ratios, digit balance [3x10], and
%                        overlap verification flags)
%
% Method:
%   Uses a seeded deterministic search followed by local single-speaker move
%   refinement to assign entire speaker_id groups to Train/Val/Test so that:
%     1. Zero speaker_id overlap exists across any pair of splits.
%     2. Every split contains multiple speakers (when speaker count allows)
%        and covers all digit classes 0..9.
%     3. Utterance counts and per-digit class distributions closely match
%        cfg.splits ratios (default 70% / 15% / 15%).

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

if ~ismember('speaker_id', manifest.Properties.VariableNames) || ...
   ~ismember('digit_label', manifest.Properties.VariableNames)
    error('ASR_AI:MissingColumn', 'manifest must contain speaker_id and digit_label columns.');
end

set_seed(cfg.seed);

classes = cfg.classes(:)';
numClasses = numel(classes);
ratios = [cfg.splits.train_ratio, cfg.splits.val_ratio, cfg.splits.test_ratio];
if abs(sum(ratios) - 1.0) > 1e-6 || any(ratios <= 0)
    error('ASR_AI:InvalidSplitRatios', 'Split ratios must be positive and sum to 1.0.');
end

[uniqueSpeakers, ~, spkIdx] = unique(manifest.speaker_id, 'stable');
numSpeakers = numel(uniqueSpeakers);
if numSpeakers < 3
    error('ASR_AI:InsufficientSpeakers', ...
        'At least 3 speaker groups are required for disjoint Train/Val/Test splits (found %d).', ...
        numSpeakers);
end

% Map digit labels to 1..numClasses
[~, clsIdx] = ismember(manifest.digit_label, classes);
if any(clsIdx == 0)
    error('ASR_AI:UnknownDigitLabel', 'manifest contains digit_label outside cfg.classes.');
end

% Speaker x Digit count matrix [numSpeakers, numClasses]
spkDigitMat = accumarray([spkIdx, clsIdx], 1, [numSpeakers, numClasses]);
spkTotals = sum(spkDigitMat, 2);
totalUtt = sum(spkTotals);
globalDigitCounts = sum(spkDigitMat, 1);

targetSplitTotals = totalUtt * ratios;                          % [1, 3]
targetDigitMat    = ratios' * globalDigitCounts;                % [3, numClasses]

% Require multiple speakers per split when enough speakers exist
minSpkPerSplit = [max(1, floor(numSpeakers * 0.35)), min(4, floor(numSpeakers / 4)), min(4, floor(numSpeakers / 4))];
if sum(minSpkPerSplit) > numSpeakers
    minSpkPerSplit = [1, 1, 1];
end

% Deterministic multi-start search + local 1-speaker move optimization
numTrials = 15000;
bestAssign = [];
bestCost = inf;

% Cumulative probabilities for sampling speaker assignments proportional to ratios
cumRatios = cumsum(ratios);

for t = 1:numTrials
    u = rand(numSpeakers, 1);
    assign = ones(numSpeakers, 1);
    assign(u > cumRatios(1)) = 2;
    assign(u > cumRatios(2)) = 3;

    c = eval_partition_cost(assign, spkDigitMat, spkTotals, targetSplitTotals, targetDigitMat, minSpkPerSplit);
    if c < bestCost
        bestCost = c;
        bestAssign = assign;
    end
end

% Fallback deterministic greedy assignment if random trials missed hard constraints
if isinf(bestCost)
    [~, order] = sort(spkTotals, 'descend');
    bestAssign = ones(numSpeakers, 1);
    curCounts = zeros(1, 3);
    for idx = order'
        deficits = (targetSplitTotals - curCounts) ./ targetSplitTotals;
        [~, sChoice] = max(deficits);
        bestAssign(idx) = sChoice;
        curCounts(sChoice) = curCounts(sChoice) + spkTotals(idx);
    end
    bestCost = eval_partition_cost(bestAssign, spkDigitMat, spkTotals, targetSplitTotals, targetDigitMat, [1, 1, 1]);
end

% Greedy local refinement (single-speaker moves and pairwise swaps)
improved = true;
while improved
    improved = false;
    for i = 1:numSpeakers
        origS = bestAssign(i);
        for newS = 1:3
            if newS == origS
                continue;
            end
            cand = bestAssign;
            cand(i) = newS;
            c = eval_partition_cost(cand, spkDigitMat, spkTotals, targetSplitTotals, targetDigitMat, minSpkPerSplit);
            if c < bestCost - 1e-12
                bestCost = c;
                bestAssign = cand;
                improved = true;
                break;
            end
        end
    end
    for i = 1:(numSpeakers - 1)
        for j = (i + 1):numSpeakers
            if bestAssign(i) == bestAssign(j)
                continue;
            end
            cand = bestAssign;
            cand([i, j]) = cand([j, i]);
            c = eval_partition_cost(cand, spkDigitMat, spkTotals, targetSplitTotals, targetDigitMat, minSpkPerSplit);
            if c < bestCost - 1e-12
                bestCost = c;
                bestAssign = cand;
                improved = true;
            end
        end
    end
end

if isinf(bestCost)
    error('ASR_AI:SplitFailed', 'Could not find a valid speaker-disjoint Train/Val/Test partition.');
end

splitNames = ["train", "val", "test"];
uttSplit = splitNames(bestAssign(spkIdx))';
manifest.split = uttSplit;

trainMask = (manifest.split == "train");
valMask   = (manifest.split == "val");
testMask  = (manifest.split == "test");

trainTable = manifest(trainMask, :);
valTable   = manifest(valMask, :);
testTable  = manifest(testMask, :);

trainSpeakers = sort(unique(trainTable.speaker_id));
valSpeakers   = sort(unique(valTable.speaker_id));
testSpeakers  = sort(unique(testTable.speaker_id));

% Strict 0% speaker overlap verification
ovTrainTest = intersect(trainSpeakers, testSpeakers);
ovTrainVal  = intersect(trainSpeakers, valSpeakers);
ovValTest   = intersect(valSpeakers, testSpeakers);

if cfg.splits.require_zero_speaker_overlap
    if ~isempty(ovTrainTest) || ~isempty(ovTrainVal) || ~isempty(ovValTest)
        error('ASR_AI:SpeakerOverlap', ...
            'Speaker overlap detected! Train-Test=%d, Train-Val=%d, Val-Test=%d.', ...
            numel(ovTrainTest), numel(ovTrainVal), numel(ovValTest));
    end
end

if (height(trainTable) + height(valTable) + height(testTable)) ~= height(manifest)
    error('ASR_AI:SplitCountMismatch', 'Split row counts do not sum to total manifest rows.');
end

% Compute summary statistics
digitCountMatrix = zeros(3, numClasses);
for s = 1:3
    maskS = (bestAssign == s);
    digitCountMatrix(s, :) = sum(spkDigitMat(maskS, :), 1);
end
splitCounts = sum(digitCountMatrix, 2)';

summary = struct();
summary.total_utterances        = height(manifest);
summary.total_speakers          = numSpeakers;
summary.classes                 = classes;
summary.split_names             = splitNames;
summary.utterance_counts        = splitCounts;
summary.utterance_ratios        = splitCounts / height(manifest);
summary.speaker_counts          = [numel(trainSpeakers), numel(valSpeakers), numel(testSpeakers)];
summary.digit_counts_by_split   = digitCountMatrix;
summary.zero_speaker_overlap    = isempty(ovTrainTest) && isempty(ovTrainVal) && isempty(ovValTest);
summary.objective_cost          = bestCost;

splits = struct();
splits.train         = trainTable;
splits.val           = valTable;
splits.test          = testTable;
splits.trainSpeakers = trainSpeakers;
splits.valSpeakers   = valSpeakers;
splits.testSpeakers  = testSpeakers;
splits.summary       = summary;

end

function cost = eval_partition_cost(assign, spkDigitMat, spkTotals, targetTotals, targetDigitMat, minSpkPerSplit)
% EVAL_PARTITION_COST Score a speaker-to-split assignment for ratio & digit balance.
cost = inf;

splitDigitCounts = zeros(3, size(spkDigitMat, 2));
splitTotals = zeros(1, 3);
spkCounts = zeros(1, 3);

for s = 1:3
    m = (assign == s);
    spkCounts(s) = sum(m);
    if spkCounts(s) < minSpkPerSplit(s)
        return;
    end
    splitTotals(s) = sum(spkTotals(m));
    splitDigitCounts(s, :) = sum(spkDigitMat(m, :), 1);
end

% Require every digit 0..9 to appear in every split
if any(splitDigitCounts(:) == 0)
    return;
end

% Normalized utterance total deviation
ratioErr = sum(((splitTotals - targetTotals) ./ targetTotals) .^ 2);

% Normalized per-digit balance error across all splits
digitErr = mean(((splitDigitCounts - targetDigitMat) ./ max(targetDigitMat, 1)) .^ 2, 'all');

% Mild preference for evenly spread speakers across val and test
spkSpreadPenalty = 0.01 * abs(spkCounts(2) - spkCounts(3));

cost = 3.0 * ratioErr + 2.0 * digitErr + spkSpreadPenalty;
end
