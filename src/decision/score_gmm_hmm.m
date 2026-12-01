function [logLik, avgLogLik] = score_gmm_hmm(hmm, X)
% SCORE_GMM_HMM Compute sequence log-likelihood under a trained GMM-HMM.
%
% Syntax:
%   [logLik, avgLogLik] = score_gmm_hmm(hmm, X)
%
% Inputs:
%   hmm - Trained GMM-HMM struct (must contain numStates, numMix, logPi, logA, gmm).
%   X   - [D, T] double acoustic feature matrix (T >= 1 frames).
%
% Outputs:
%   logLik    - Scalar double total sequence log-likelihood log P(X | hmm).
%   avgLogLik - Scalar double frame-normalized log-likelihood (logLik / T).

T = size(X, 2);
if T < 1
    error('score_gmm_hmm:EmptyFeatures', 'Input feature matrix X has zero frames.');
end

logLik = forward_log(hmm, X);
avgLogLik = logLik / T;

end
