function [predDigit, scores, confidence, info] = classify_utterance(models, X, classes, labels)
% CLASSIFY_UTTERANCE Classify one utterance across all digit GMM-HMM models.
%
% Syntax:
%   [predDigit, scores, confidence, info] = classify_utterance(models, X)
%   [predDigit, scores, confidence, info] = classify_utterance(models, X, classes, labels)
%
% Inputs:
%   models  - 1xC cell array of trained GMM-HMM structs (or bundle struct
%             containing .models), one per digit class (typically C = 10).
%   X       - [D, T] double acoustic feature matrix for one utterance.
%   classes - Optional 1xC numeric vector of class IDs (default: extracted
%             from models{c}.digit, or 0:(C-1)).
%   labels  - Optional 1xC cell array of class labels (default: extracted
%             from models{c}.label).
%
% Outputs:
%   predDigit  - Scalar double predicted digit class (e.g., 0..9).
%   scores     - [1, C] double vector of log-likelihoods log P(X | hmm_c).
%   confidence - Scalar double log-likelihood margin (top1 - top2) >= 0.
%   info       - Struct with auxiliary decoding diagnostics:
%                  .predIndex      1-based winning model index
%                  .predLabel      char label of winning class
%                  .avgScores      [1, C] frame-normalized log-likelihoods
%                  .normMargin     confidence / T (per-frame margin)
%                  .posteriorProbs [1, C] softmax posterior under uniform prior

if isstruct(models) && isfield(models, 'models')
    modelBundle = models;
    models = modelBundle.models;
    if (nargin < 3 || isempty(classes)) && isfield(modelBundle, 'classes')
        classes = modelBundle.classes;
    end
    if (nargin < 4 || isempty(labels)) && isfield(modelBundle, 'labels')
        labels = modelBundle.labels;
    end
end

if isstruct(models) && ~iscell(models)
    models = num2cell(models);
end

C = numel(models);
if nargin < 3 || isempty(classes)
    classes = zeros(1, C);
    for c = 1:C
        if isfield(models{c}, 'digit')
            classes(c) = models{c}.digit;
        else
            classes(c) = c - 1;
        end
    end
end

if nargin < 4 || isempty(labels)
    labels = cell(1, C);
    for c = 1:C
        if isfield(models{c}, 'label')
            labels{c} = char(models{c}.label);
        else
            labels{c} = num2str(classes(c));
        end
    end
end

T = size(X, 2);
scores = zeros(1, C);
avgScores = zeros(1, C);

for c = 1:C
    [scores(c), avgScores(c)] = score_gmm_hmm(models{c}, X);
end

if any(~isfinite(scores))
    error('classify_utterance:NonFiniteScores', ...
        'Non-finite log-likelihood score encountered during decoding.');
end

[sortedScores, order] = sort(scores, 'descend');
bestIdx = order(1);
predDigit = double(classes(bestIdx));

if C >= 2
    confidence = sortedScores(1) - sortedScores(2);
else
    confidence = Inf;
end

% Posterior under uniform class prior using log-sum-exp normalization
logZ = logsumexp_dim(scores, 2);
posteriorProbs = exp(scores - logZ);

info = struct();
info.predIndex      = bestIdx;
info.predLabel      = char(labels{bestIdx});
info.avgScores      = avgScores;
info.normMargin     = confidence / max(T, 1);
info.posteriorProbs = posteriorProbs;

end
