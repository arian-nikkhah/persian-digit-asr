function hmm = init_gmm_hmm(XList, digit, label, cfg)
% INIT_GMM_HMM Initialize one left-to-right diagonal GMM-HMM for a digit.
%
% Syntax:
%   hmm = init_gmm_hmm(XList, digit, label, cfg)
%
% Inputs:
%   XList - Cell array {N x 1} or {1 x N} of [D, T_n] double feature matrices.
%   digit - Scalar integer digit class (0..9).
%   label - Char/string human-readable class label (e.g., 'Sefr (0)').
%   cfg   - Project config struct (with .hmm and optionally .seed) or flat
%           hmmCfg struct.
%
% Output:
%   hmm   - Initialized left-to-right GMM-HMM struct matching data dictionary:
%             .digit, .label, .numStates, .numMix, .featDim,
%             .pi, .logPi, .A, .logA, .gmm (1xS struct),
%             .varFloor, .minWeight, .logLikHistory, .converged

if nargin < 4 || isempty(cfg)
    cfg = struct();
end

if isfield(cfg, 'hmm') && isstruct(cfg.hmm)
    hmmCfg = cfg.hmm;
else
    hmmCfg = cfg;
end

S             = get_field_or(hmmCfg, 'numStates', 6);
K             = get_field_or(hmmCfg, 'numMix', 8);
varFloor      = get_field_or(hmmCfg, 'varFloor', 1e-2);
minWeight     = get_field_or(hmmCfg, 'minWeight', 1e-3);
selfTransInit = get_field_or(hmmCfg, 'selfTransInit', 0.70);
allowSkip     = get_field_or(hmmCfg, 'allowSkip', false);
segIters      = get_field_or(hmmCfg, 'initViterbiIters', 2);

if isfield(cfg, 'seed') && ~isempty(cfg.seed)
    rng(cfg.seed + double(digit), 'twister');
elseif isfield(hmmCfg, 'seed') && ~isempty(hmmCfg.seed)
    rng(hmmCfg.seed + double(digit), 'twister');
end

if isempty(XList)
    error('init_gmm_hmm:EmptyData', 'XList for digit %d is empty.', digit);
end

D = size(XList{1}, 1);

% Left-to-right Bakis initial distribution: always start in state 1
piVec = zeros(S, 1);
piVec(1) = 1.0;

% Left-to-right transition matrix
A = zeros(S, S);
for i = 1:(S - 1)
    if allowSkip && i <= (S - 2)
        A(i, i)     = selfTransInit;
        A(i, i + 1) = 0.85 * (1 - selfTransInit);
        A(i, i + 2) = 0.15 * (1 - selfTransInit);
    else
        A(i, i)     = selfTransInit;
        A(i, i + 1) = 1 - selfTransInit;
    end
end
A(S, S) = 1.0;
allowedMask = (A > 0);

% Step 1: Uniform time-axis segmentation across states 1..S
stateFrames = collect_uniform_segments(XList, S);
gmm = repmat(struct('weights', [], 'logWeights', [], 'means', [], 'vars', []), 1, S);
for s = 1:S
    gmm(s) = kmeans_diag(stateFrames{s}, K, varFloor, minWeight);
end

hmm = struct();
hmm.digit         = double(digit);
hmm.label         = char(label);
hmm.numStates     = S;
hmm.numMix        = K;
hmm.featDim       = D;
hmm.pi            = piVec;
hmm.logPi         = log_prob_safe(piVec);
hmm.A             = A;
hmm.logA          = log_prob_safe(A);
hmm.gmm           = gmm;
hmm.varFloor      = varFloor;
hmm.minWeight     = minWeight;
hmm.logLikHistory = [];
hmm.converged     = false;

% Step 2: Segmental Viterbi k-means refinement
for r = 1:segIters
    pooledChunks = cell(S, numel(XList));
    transCounts = zeros(S, S);
    for n = 1:numel(XList)
        Xn = XList{n};
        path = viterbi_align_log(hmm, Xn);
        for s = 1:S
            idx = (path == s);
            if any(idx)
                pooledChunks{s, n} = Xn(:, idx);
            end
        end
        for t = 1:(numel(path) - 1)
            transCounts(path(t), path(t + 1)) = transCounts(path(t), path(t + 1)) + 1;
        end
    end
    pooled = cell(1, S);
    for s = 1:S
        pooled{s} = [pooledChunks{s, :}];
    end

    % Re-estimate A from Viterbi transitions within allowed topology
    for i = 1:S
        row = transCounts(i, :) .* allowedMask(i, :);
        if sum(row) > 0
            row(allowedMask(i, :)) = max(row(allowedMask(i, :)), 1e-2);
            hmm.A(i, :) = row / sum(row);
        end
    end
    hmm.logA = log_prob_safe(hmm.A);

    % Re-estimate GMMs (fallback to previous uniform pool if any state starved)
    for s = 1:S
        if size(pooled{s}, 2) >= max(K, 2)
            hmm.gmm(s) = kmeans_diag(pooled{s}, K, varFloor, minWeight);
        end
    end
end

end

%% ------------------------------------------------------------------------
function stateFrames = collect_uniform_segments(XList, S)
N = numel(XList);
chunks = cell(S, N);
for n = 1:N
    Xn = XList{n};
    T = size(Xn, 2);
    if T == 0
        continue;
    end
    edges = round(linspace(1, T + 1, S + 1));
    for s = 1:S
        i1 = edges(s);
        i2 = edges(s + 1) - 1;
        if i2 < i1
            % Utterance shorter than S: map proportionally
            idx = min(max(round((s - 0.5) / S * T), 1), T);
            chunks{s, n} = Xn(:, idx);
        else
            chunks{s, n} = Xn(:, i1:i2);
        end
    end
end
stateFrames = cell(1, S);
for s = 1:S
    stateFrames{s} = [chunks{s, :}];
end
% Fallback if any state is somehow empty
allFrames = [stateFrames{:}];
for s = 1:S
    if isempty(stateFrames{s})
        stateFrames{s} = allFrames;
    end
end
end

%% ------------------------------------------------------------------------
function path = viterbi_align_log(hmm, X)
S = hmm.numStates;
T = size(X, 2);

logB = zeros(S, T);
for s = 1:S
    logB(s, :) = gmm_logpdf(X, hmm.gmm(s));
end

dp = -Inf(S, T);
backPtr = zeros(S, T);
dp(:, 1) = hmm.logPi(:) + logB(:, 1);

for t = 2:T
    scores = dp(:, t - 1) + hmm.logA;  % [S, S]
    [bestVal, bestPrev] = max(scores, [], 1);
    dp(:, t) = bestVal(:) + logB(:, t);
    backPtr(:, t) = bestPrev(:);
end

path = zeros(1, T);
[~, path(T)] = max(dp(:, T));
for t = (T - 1):-1:1
    path(t) = backPtr(path(t + 1), t + 1);
end
end

%% ------------------------------------------------------------------------
function lp = log_prob_safe(p)
lp = -Inf(size(p));
pos = p > 0;
lp(pos) = log(p(pos));
end

%% ------------------------------------------------------------------------
function val = get_field_or(s, name, defaultVal)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    val = s.(name);
else
    val = defaultVal;
end
end
