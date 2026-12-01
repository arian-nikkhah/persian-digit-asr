function [logEmission, logComp] = gmm_logpdf(X, gmmState)
% GMM_LOGPDF Evaluate diagonal-covariance Gaussian Mixture Model log-density.
%
% Syntax:
%   [logEmission, logComp] = gmm_logpdf(X, gmmState)
%
% Inputs:
%   X        - [D, T] double matrix of acoustic feature vectors (frames in columns).
%   gmmState - Struct for a single HMM state's GMM with fields:
%                .weights    [1, K] mixture weights (positive, sum to 1)
%                .logWeights [1, K] optional precomputed log(weights)
%                .means      [D, K] component mean vectors
%                .vars       [D, K] diagonal component variances (> 0)
%
% Outputs:
%   logEmission - [1, T] double row vector of total log-likelihoods
%                 log p(x_t | state) for each frame t = 1..T.
%   logComp     - [K, T] double matrix of component joint log-likelihoods
%                 log(w_k) + log N(x_t; mu_k, diag(var_k)).

[D, ~] = size(X);
means = gmmState.means;
vars = max(gmmState.vars, realmin);

if isfield(gmmState, 'logWeights') && ~isempty(gmmState.logWeights)
    logWeights = gmmState.logWeights(:);
else
    logWeights = log(max(gmmState.weights(:), realmin));
end

% Center both X and means around the batch mean so (Xc - mc)^2 equals
% (X - means)^2 while preventing floating-point cancellation on large offsets.
xCenter = mean(X, 2);
Xc = X - xCenter;
mc = means - xCenter;

invVar = 1 ./ vars;                                           % [D, K]
constTerm = -0.5 * (D * log(2 * pi) + sum(log(vars), 1));     % [1, K]

% Vectorized Mahalanobis distance squared via BLAS matrix multiplication.
quad = (invVar') * (Xc .^ 2) ...
     - 2 * ((mc .* invVar)') * Xc ...
     + sum((mc .^ 2) .* invVar, 1)';                          % [K, T]
quad = max(quad, 0);

logComp = logWeights + constTerm(:) - 0.5 * quad;             % [K, T]

% Inline log-sum-exp along dim 1 (safe against -Inf)
m = max(logComp, [], 1);
mSafe = m;
mSafe(~isfinite(mSafe)) = 0;
logEmission = m + log(sum(exp(logComp - mSafe), 1));          % [1, T]

end
