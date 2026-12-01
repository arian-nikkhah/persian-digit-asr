function [modelBundle, trainReport] = train_all_digit_models(trainFeatures, cfg, varargin)
% TRAIN_ALL_DIGIT_MODELS Train left-to-right GMM-HMMs for all digits (0..9).
%
% Syntax:
%   [modelBundle, trainReport] = train_all_digit_models(trainFeatures)
%   [modelBundle, trainReport] = train_all_digit_models(trainFeatures, cfg, Name, Value, ...)
%
% Inputs:
%   trainFeatures - Either:
%                     (a) dataset_features struct (.features {N x 1}, .labels [N x 1])
%                     (b) char/string path to a cached features_*.mat file
%                     (c) split table (calls extract_dataset_features)
%   cfg           - Project configuration struct from project_config().
%
% Name-Value Options:
%   'ValFeatures'     - Optional validation dataset_features struct (default: []).
%   'SaveCheckpoints' - Logical, save per-digit checkpoints (default: true).
%   'SaveBundle'      - Logical, save final modelBundle .mat (default: true).
%   'SavePath'        - Output .mat path (default: models_saved/baseline_gmm_hmm.mat).
%   'Verbose'         - Logical, print per-digit training summary (default: true).
%
% Outputs:
%   modelBundle - Struct containing:
%                   .models      {1 x 10} cell array of trained digit GMM-HMMs
%                   .classes     [1 x 10] double (0..9)
%                   .labels      {1 x 10} cell array of Persian labels
%                   .cfg         config snapshot used for training
%                   .trainReport summary diagnostics struct
%                   .createdAt   timestamp char
%   trainReport - Detailed per-digit and overall training/validation report.

if nargin < 2 || isempty(cfg)
    cfg = project_config();
end

p = inputParser();
addParameter(p, 'ValFeatures', [], @(x) isempty(x) || isstruct(x) || ischar(x) || isstring(x));
addParameter(p, 'SaveCheckpoints', true, @islogical);
addParameter(p, 'SaveBundle', true, @islogical);
addParameter(p, 'SavePath', fullfile(cfg.paths.models_saved, 'baseline_gmm_hmm.mat'), @(x) ischar(x) || isstring(x));
addParameter(p, 'Verbose', true, @islogical);
parse(p, varargin{:});
opts = p.Results;

% Resolve trainFeatures input
if ischar(trainFeatures) || isstring(trainFeatures)
    loaded = load(char(trainFeatures), 'dataset_features');
    trainFeatures = loaded.dataset_features;
elseif istable(trainFeatures)
    trainFeatures = extract_dataset_features(trainFeatures, cfg, 'SaveCache', false, 'Verbose', opts.Verbose);
end

% Resolve ValFeatures input if provided as path
valFeatures = opts.ValFeatures;
if ischar(valFeatures) || isstring(valFeatures)
    loadedVal = load(char(valFeatures), 'dataset_features');
    valFeatures = loadedVal.dataset_features;
end

if exist('set_seed', 'file') == 2
    set_seed(cfg.seed);
else
    rng(cfg.seed, 'twister');
end

if exist('ensure_dir', 'file') == 2
    ensure_dir(cfg.paths.models_saved);
elseif ~isfolder(cfg.paths.models_saved)
    mkdir(cfg.paths.models_saved);
end

ckptDir = fullfile(cfg.paths.models_saved, 'checkpoints');
if opts.SaveCheckpoints
    if exist('ensure_dir', 'file') == 2
        ensure_dir(ckptDir);
    elseif ~isfolder(ckptDir)
        mkdir(ckptDir);
    end
end

C = cfg.num_classes;
models = cell(1, C);

perDigit = repmat(struct( ...
    'digit', 0, ...
    'label', '', ...
    'numUtterances', 0, ...
    'numFrames', 0, ...
    'numIterRun', 0, ...
    'converged', false, ...
    'initLogLik', 0, ...
    'finalLogLik', 0, ...
    'logLikHistory', [], ...
    'isMonotonic', true, ...
    'hasNaNInf', false, ...
    'elapsedSec', 0), 1, C);

tAll = tic;
for c = 1:C
    d = cfg.classes(c);
    label = cfg.persian_labels{c};
    idx = (trainFeatures.labels == d);
    XList = trainFeatures.features(idx);

    if isempty(XList)
        error('train_all_digit_models:NoTrainingData', ...
            'No training utterances found for digit %d (%s).', d, label);
    end

    tDigit = tic;
    hmmInit = init_gmm_hmm(XList, d, label, cfg);
    [hmm, bwInfo] = train_gmm_hmm_bw(hmmInit, XList, cfg);
    elapsedDigit = toc(tDigit);

    isMono = true;
    if numel(bwInfo.logLikHistory) >= 2
        isMono = all(diff(bwInfo.logLikHistory) >= -1e-9);
    end
    hasBad = check_model_nonfinite(hmm, bwInfo.logLikHistory);

    if hasBad
        error('train_all_digit_models:NonFiniteModel', ...
            'NaN or invalid Inf detected in trained model for digit %d.', d);
    end

    models{c} = hmm;

    nFrames = sum(cellfun(@(x) size(x, 2), XList));
    perDigit(c).digit         = d;
    perDigit(c).label         = label;
    perDigit(c).numUtterances = numel(XList);
    perDigit(c).numFrames     = nFrames;
    perDigit(c).numIterRun    = bwInfo.numIterRun;
    perDigit(c).converged     = bwInfo.converged;
    perDigit(c).initLogLik    = bwInfo.logLikHistory(1);
    perDigit(c).finalLogLik   = bwInfo.logLikHistory(end);
    perDigit(c).logLikHistory = bwInfo.logLikHistory;
    perDigit(c).isMonotonic   = isMono;
    perDigit(c).hasNaNInf     = hasBad;
    perDigit(c).elapsedSec    = elapsedDigit;

    if opts.SaveCheckpoints
        ckptPath = fullfile(ckptDir, sprintf('hmm_digit_%d.mat', d));
        save(ckptPath, 'hmm', 'bwInfo', 'cfg');
    end

    if opts.Verbose
        fprintf('Trained digit %d (%-10s) | utts=%3d frames=%5d | iters=%2d conv=%d | ll: %.1f -> %.1f | mono=%d (%.2fs)\n', ...
            d, label, numel(XList), nFrames, bwInfo.numIterRun, bwInfo.converged, ...
            bwInfo.logLikHistory(1), bwInfo.logLikHistory(end), isMono, elapsedDigit);
    end
end

trainReport = struct();
trainReport.perDigit     = perDigit;
trainReport.allMonotonic = all([perDigit.isMonotonic]);
trainReport.anyNaNInf    = any([perDigit.hasNaNInf]);
trainReport.totalElapsedSec = toc(tAll);

% Optional validation evaluation
if ~isempty(valFeatures)
    [yValPred, ~, valConf, valPredInfo] = predict_dataset(models, valFeatures.features, cfg.classes, cfg.persian_labels);
    yValTrue = valFeatures.labels(:);
    valAcc = mean(yValPred == yValTrue);

    confMat = zeros(C, C);
    for i = 1:C
        ci = cfg.classes(i);
        for j = 1:C
            cj = cfg.classes(j);
            confMat(i, j) = sum((yValTrue == ci) & (yValPred == cj));
        end
    end

    f1PerClass = zeros(1, C);
    for i = 1:C
        tp = confMat(i, i);
        fp = sum(confMat(:, i)) - tp;
        fn = sum(confMat(i, :)) - tp;
        if (2 * tp + fp + fn) > 0
            f1PerClass(i) = (2 * tp) / (2 * tp + fp + fn);
        end
    end

    trainReport.valAccuracy     = valAcc;
    trainReport.valMinF1        = min(f1PerClass);
    trainReport.valF1PerClass   = f1PerClass;
    trainReport.valConfusionMat = confMat;
    trainReport.valMeanConf     = valPredInfo.meanConfidence;
    trainReport.valNumNaN       = valPredInfo.numNaN;
    trainReport.valNumInf       = valPredInfo.numInf;
    trainReport.valPred         = yValPred;
    trainReport.valConfVec      = valConf;

    if opts.Verbose
        fprintf('Validation Summary: Accuracy = %.2f%% | Min F1 = %.4f | NaN=%d Inf=%d\n', ...
            100 * valAcc, min(f1PerClass), valPredInfo.numNaN, valPredInfo.numInf);
    end
end

modelBundle = struct();
modelBundle.models      = models;
modelBundle.classes     = cfg.classes;
modelBundle.labels      = cfg.persian_labels;
modelBundle.cfg         = cfg;
modelBundle.trainReport = trainReport;
modelBundle.createdAt   = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));

if opts.SaveBundle
    savePath = char(opts.SavePath);
    saveDir = fileparts(savePath);
    if ~isempty(saveDir) && ~isfolder(saveDir)
        mkdir(saveDir);
    end
    save(savePath, 'modelBundle', 'models', 'cfg', 'trainReport');
    if opts.Verbose
        fprintf('Saved model bundle to %s\n', savePath);
    end
end

end

%% ------------------------------------------------------------------------
function hasBad = check_model_nonfinite(hmm, logLikHistory)
hasBad = any(~isfinite(logLikHistory)) || any(isnan(hmm.logPi)) || any(isnan(hmm.logA(:)));
if hasBad
    return;
end
for s = 1:hmm.numStates
    g = hmm.gmm(s);
    if any(~isfinite(g.weights)) || any(~isfinite(g.logWeights)) || ...
       any(~isfinite(g.means(:))) || any(~isfinite(g.vars(:))) || any(g.vars(:) <= 0)
        hasBad = true;
        return;
    end
end
end
