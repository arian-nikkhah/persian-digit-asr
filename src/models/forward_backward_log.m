function [logLik, logAlpha, logBeta, gamma, xi, logComp] = forward_backward_log(hmm, X)
% FORWARD_BACKWARD_LOG Numerically stable log-domain Forward-Backward algorithm.
%
% Syntax:
%   [logLik, logAlpha, logBeta, gamma, xi, logComp] = forward_backward_log(hmm, X)
%
% Inputs:
%   hmm - GMM-HMM struct (see init_gmm_hmm and data dictionary).
%   X   - [D, T] double acoustic feature matrix.
%
% Outputs:
%   logLik   - Scalar double sequence log-likelihood log P(X | hmm).
%   logAlpha - [S, T] double forward log-probabilities log alpha_t(i).
%   logBeta  - [S, T] double backward log-probabilities log beta_t(i).
%   gamma    - [S, T] double state occupation posteriors P(q_t = i | X, hmm),
%              normalized per frame so sum(gamma, 1) == 1.
%   xi       - [S, S, T-1] double pairwise transition posteriors
%              P(q_t = i, q_{t+1} = j | X, hmm) for t = 1..T-1.
%   logComp  - [K, T, S] double component log-joint likelihoods.

S = hmm.numStates;
K = hmm.numMix;
T = size(X, 2);

if T < 1
    error('forward_backward_log:EmptySequence', 'Feature matrix X must have at least 1 frame.');
end

logB = zeros(S, T);
if nargout >= 6
    logComp = zeros(K, T, S);
    for s = 1:S
        [logB(s, :), logComp(:, :, s)] = gmm_logpdf(X, hmm.gmm(s));
    end
else
    for s = 1:S
        logB(s, :) = gmm_logpdf(X, hmm.gmm(s));
    end
end

[logLik, logAlpha, logBeta, gamma, xi] = fb_logb(hmm.logPi, hmm.logA, logB, false);

end
