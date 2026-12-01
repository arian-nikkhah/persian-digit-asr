function [logLik, logAlpha, logB, logComp] = forward_log(hmm, X)
% FORWARD_LOG Pure log-domain HMM forward pass (log-sum-exp scaled).
%
% Syntax:
%   [logLik, logAlpha, logB, logComp] = forward_log(hmm, X)
%
% Inputs:
%   hmm - Left-to-right GMM-HMM struct with fields:
%           .numStates (S), .numMix (K), .logPi [S, 1], .logA [S, S], .gmm (1xS)
%   X   - [D, T] double feature matrix (T >= 1 frames).
%
% Outputs:
%   logLik   - Scalar double log-likelihood log P(X | hmm).
%   logAlpha - [S, T] double forward log-probabilities.
%   logB     - [S, T] double state log-emission likelihoods.
%   logComp  - [K, T, S] double component log-joint likelihoods per state.

S = hmm.numStates;
K = hmm.numMix;
T = size(X, 2);

if T < 1
    error('forward_log:EmptySequence', 'Feature matrix X must have at least 1 frame.');
end

logB = zeros(S, T);
if nargout >= 4
    logComp = zeros(K, T, S);
    for s = 1:S
        [logB(s, :), logComp(:, :, s)] = gmm_logpdf(X, hmm.gmm(s));
    end
else
    for s = 1:S
        logB(s, :) = gmm_logpdf(X, hmm.gmm(s));
    end
end

logPi = hmm.logPi(:);
logA = hmm.logA;

logAlpha = -Inf(S, T);
logAlpha(:, 1) = logPi + logB(:, 1);

for t = 2:T
    scores = logAlpha(:, t - 1) + logA;  % [S, S]
    m = max(scores, [], 1);
    mSafe = m;
    if ~all(isfinite(mSafe))
        mSafe(~isfinite(mSafe)) = 0;
    end
    logAlpha(:, t) = (m + log(sum(exp(scores - mSafe), 1))).' + logB(:, t);
end

mEnd = max(logAlpha(:, T));
if isfinite(mEnd)
    logLik = mEnd + log(sum(exp(logAlpha(:, T) - mEnd)));
else
    logLik = -Inf;
end

end
