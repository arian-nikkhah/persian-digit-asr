function [hmm, trainInfo] = train_gmm_hmm_bw(hmmInit, XList, cfg)
% TRAIN_GMM_HMM_BW Train one left-to-right GMM-HMM via log-domain Baum-Welch EM.
%
% Syntax:
%   [hmm, trainInfo] = train_gmm_hmm_bw(hmmInit, XList)
%   [hmm, trainInfo] = train_gmm_hmm_bw(hmmInit, XList, cfg)
%
% Inputs:
%   hmmInit - Initialized GMM-HMM struct from init_gmm_hmm.
%   XList   - Cell array {N x 1} or {1 x N} of [D, T_n] double feature matrices.
%   cfg     - Optional config struct (uses .hmm fields if present, else defaults).
%
% Outputs:
%   hmm       - Trained GMM-HMM struct with updated A, logA, gmm, logLikHistory,
%               and converged flag.
%   trainInfo - Struct with fields:
%                 .logLikHistory [1, nIter] total training log-likelihood per EM step
%                 .numIterRun    scalar integer EM iterations executed
%                 .converged     logical scalar
%                 .deltaRel      final relative log-likelihood change

if nargin < 3 || isempty(cfg)
    hmmCfg = struct();
elseif isfield(cfg, 'hmm') && isstruct(cfg.hmm)
    hmmCfg = cfg.hmm;
else
    hmmCfg = cfg;
end

maxIter    = get_field_or(hmmCfg, 'numIter', 25);
tol        = get_field_or(hmmCfg, 'tol', 1e-4);
varFloor   = get_field_or(hmmCfg, 'varFloor', hmmInit.varFloor);
minWeight  = get_field_or(hmmCfg, 'minWeight', get_field_or(hmmInit, 'minWeight', 1e-3));
transFloor = get_field_or(hmmCfg, 'transFloor', 1e-8);
verbose    = get_field_or(hmmCfg, 'verbose', false);

hmm = hmmInit;
hmm.varFloor = varFloor;
hmm.minWeight = minWeight;

S = hmm.numStates;
K = hmm.numMix;
N = numel(XList);
allowedMask = (hmm.A > 0);

% Pre-pack all utterance frames into a single [D, Ttotal] matrix for fast
% vectorized gmm_logpdf and M-step sufficient statistics.
lengths = zeros(1, N);
for n = 1:N
    lengths(n) = size(XList{n}, 2);
end
validIdx = find(lengths > 0);
Ttotal = sum(lengths);
XAll = [XList{validIdx}];
XAllSq = XAll .^ 2;

startIdx = zeros(1, numel(validIdx));
endIdx   = zeros(1, numel(validIdx));
pos = 1;
for idxPos = 1:numel(validIdx)
    Tn = lengths(validIdx(idxPos));
    startIdx(idxPos) = pos;
    endIdx(idxPos) = pos + Tn - 1;
    pos = pos + Tn;
end

logLikHistory = zeros(1, maxIter);
converged = false;
prevLogLik = -Inf;
bestHmm = hmm;
bestLogLik = -Inf;
iterDone = 0;

logBAll = zeros(S, Ttotal);
logCompAll = zeros(K, Ttotal, S);
gammaAll = zeros(S, Ttotal);

for iter = 1:maxIter
    % Batch emission log-likelihoods across all frames of this digit
    for s = 1:S
        [logBAll(s, :), logCompAll(:, :, s)] = gmm_logpdf(XAll, hmm.gmm(s));
    end

    aNumAcc = zeros(S, S);
    aDenAcc = zeros(S, 1);
    totalLogLik = 0;

    % Utterance-level Forward-Backward recursion
    for idxPos = 1:numel(validIdx)
        t1 = startIdx(idxPos);
        t2 = endIdx(idxPos);
        Tn = t2 - t1 + 1;

        [ll, ~, ~, gamma, xiSum] = fb_logb(hmm.logPi, hmm.logA, logBAll(:, t1:t2), true);
        if ~isfinite(ll) || any(~isfinite(gamma(:)))
            error('train_gmm_hmm_bw:NonFinitePosterior', ...
                'Non-finite log-likelihood or posterior encountered for digit %d (utt %d, iter %d).', ...
                hmm.digit, validIdx(idxPos), iter);
        end

        totalLogLik = totalLogLik + ll;
        gammaAll(:, t1:t2) = gamma;

        if Tn > 1
            aNumAcc = aNumAcc + xiSum;
            aDenAcc = aDenAcc + sum(gamma(:, 1:(Tn - 1)), 2);
        end
    end

    % Guard against tiny numerical drop caused by variance/weight flooring late in EM
    if iter > 1 && totalLogLik < prevLogLik - 1e-9
        hmm = bestHmm;
        iterDone = iter - 1;
        converged = true;
        break;
    end

    iterDone = iter;
    logLikHistory(iter) = totalLogLik;
    if totalLogLik >= bestLogLik
        bestLogLik = totalLogLik;
        bestHmm = hmm;
    end

    if verbose
        fprintf('  [Digit %d] EM Iter %2d/%2d | logLik = %.4f\n', hmm.digit, iter, maxIter, totalLogLik);
    end

    if iter > 1
        relChange = (totalLogLik - prevLogLik) / max(abs(prevLogLik), 1.0);
        if relChange >= 0 && relChange < tol
            converged = true;
            break;
        end
    end
    prevLogLik = totalLogLik;

    % M-step: update transition matrix A (preserving left-to-right zero mask)
    newA = hmm.A;
    for i = 1:S
        if aDenAcc(i) > 1e-12
            row = (aNumAcc(i, :) / aDenAcc(i)) .* allowedMask(i, :);
            rowSum = sum(row);
            if rowSum > 0
                row(allowedMask(i, :)) = max(row(allowedMask(i, :)), transFloor);
                newA(i, :) = row / sum(row);
            end
        end
    end
    hmm.A = newA;
    hmm.logA = -Inf(S, S);
    hmm.logA(newA > 0) = log(newA(newA > 0));

    % M-step: vectorized per-state GMM sufficient statistics across all frames
    for s = 1:S
        logComp_s = logCompAll(:, :, s);  % [K, Ttotal]
        mC = max(logComp_s, [], 1);
        mCSafe = mC;
        mCSafe(~isfinite(mCSafe)) = 0;
        logNorm_s = mC + log(sum(exp(logComp_s - mCSafe), 1));
        resp_s = exp(logComp_s - logNorm_s) .* gammaAll(s, :);  % [K, Ttotal]

        occ_s = sum(resp_s, 2).';         % [1, K]
        stateOcc = sum(occ_s);
        if stateOcc <= 1e-10
            continue;
        end

        w = occ_s / stateOcc;
        w = max(w, minWeight);
        w = w / sum(w);

        sumX_s  = XAll * resp_s.';        % [D, K]
        sumX2_s = XAllSq * resp_s.';      % [D, K]

        means = hmm.gmm(s).means;
        vars  = hmm.gmm(s).vars;

        for k = 1:K
            occ_sk = occ_s(k);
            if occ_sk > 1e-6
                mu_k = sumX_s(:, k) / occ_sk;
                var_k = (sumX2_s(:, k) / occ_sk) - (mu_k .^ 2);
                means(:, k) = mu_k;
                vars(:, k)  = max(var_k, varFloor);
            else
                vars(:, k) = max(vars(:, k), varFloor);
            end
        end

        hmm.gmm(s).weights    = w;
        hmm.gmm(s).logWeights = log(w);
        hmm.gmm(s).means      = means;
        hmm.gmm(s).vars       = vars;
    end
end

if ~converged && iterDone == maxIter
    for s = 1:S
        logBAll(s, :) = gmm_logpdf(XAll, hmm.gmm(s));
    end
    finalLogLik = 0;
    for idxPos = 1:numel(validIdx)
        t1 = startIdx(idxPos);
        t2 = endIdx(idxPos);
        finalLogLik = finalLogLik + fb_logb(hmm.logPi, hmm.logA, logBAll(:, t1:t2), true);
    end
    if finalLogLik < prevLogLik - 1e-9
        hmm = bestHmm;
        logLikHistory = logLikHistory(1:iterDone);
    else
        logLikHistory = [logLikHistory(1:iterDone), finalLogLik];
        relChange = (finalLogLik - prevLogLik) / max(abs(prevLogLik), 1.0);
        if relChange >= 0 && relChange < tol
            converged = true;
        end
    end
else
    logLikHistory = logLikHistory(1:iterDone);
end

hmm.logLikHistory = logLikHistory;
hmm.converged = converged;

trainInfo = struct();
trainInfo.logLikHistory = logLikHistory;
trainInfo.numIterRun = iterDone;
trainInfo.converged = converged;
if numel(logLikHistory) >= 2
    trainInfo.deltaRel = (logLikHistory(end) - logLikHistory(end - 1)) / max(abs(logLikHistory(end - 1)), 1.0);
else
    trainInfo.deltaRel = 0;
end

end

%% ------------------------------------------------------------------------
function val = get_field_or(s, name, defaultVal)
if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
    val = s.(name);
else
    val = defaultVal;
end
end
