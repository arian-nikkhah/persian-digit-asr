function [yPred, scoresMat, confidenceVec, predInfo] = predict_dataset(models, XCell, classes, labels)
% PREDICT_DATASET Decode a dataset split of utterances using trained GMM-HMMs.
%
% Syntax:
%   [yPred, scoresMat, confidenceVec, predInfo] = predict_dataset(models, XCell)
%   [yPred, scoresMat, confidenceVec, predInfo] = predict_dataset(models, XCell, classes, labels)
%
% Inputs:
%   models  - 1xC cell array of trained GMM-HMM structs (or bundle struct
%             containing .models).
%   XCell   - Cell array {N x 1} or {1 x N} of [D, T_n] double feature matrices.
%   classes - Optional 1xC numeric vector of digit classes (default: 0..9 / from models).
%   labels  - Optional 1xC cell array of class labels.
%
% Outputs:
%   yPred         - [N, 1] double vector of predicted digit classes.
%   scoresMat     - [N, C] double matrix of sequence log-likelihoods.
%   confidenceVec - [N, 1] double vector of top1-top2 log-likelihood margins.
%   predInfo      - Struct with summary diagnostics:
%                     .numUtterances   N
%                     .numClasses      C
%                     .numNaN          count of NaN entries in scoresMat
%                     .numInf          count of Inf/-Inf entries in scoresMat
%                     .meanConfidence  mean margin across utterances
%                     .normMargins     [N, 1] per-frame margins
%                     .posteriorProbs  [N, C] uniform-prior class posteriors
%                     .elapsedSec      decoding wall-clock seconds

tStart = tic;

if nargin < 3
    classes = [];
end
if nargin < 4
    labels = [];
end

if isstruct(models) && isfield(models, 'models')
    modelBundle = models;
    models = modelBundle.models;
    if isempty(classes) && isfield(modelBundle, 'classes')
        classes = modelBundle.classes;
    end
    if isempty(labels) && isfield(modelBundle, 'labels')
        labels = modelBundle.labels;
    end
end
if isstruct(models) && ~iscell(models)
    models = num2cell(models);
end

N = numel(XCell);
C = numel(models);

yPred         = zeros(N, 1);
scoresMat     = zeros(N, C);
confidenceVec = zeros(N, 1);
normMargins   = zeros(N, 1);
postProbs     = zeros(N, C);

for n = 1:N
    [predDigit, scores, conf, info] = classify_utterance(models, XCell{n}, classes, labels);
    yPred(n)           = predDigit;
    scoresMat(n, :)    = scores;
    confidenceVec(n)   = conf;
    normMargins(n)     = info.normMargin;
    postProbs(n, :)    = info.posteriorProbs;
end

predInfo = struct();
predInfo.numUtterances  = N;
predInfo.numClasses     = C;
predInfo.numNaN         = sum(isnan(scoresMat(:)));
predInfo.numInf         = sum(~isfinite(scoresMat(:)));
predInfo.meanConfidence = mean(confidenceVec);
predInfo.normMargins    = normMargins;
predInfo.posteriorProbs = postProbs;
predInfo.elapsedSec     = toc(tStart);

end
