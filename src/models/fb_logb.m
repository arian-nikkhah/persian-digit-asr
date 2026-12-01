function [logLik, logAlpha, logBeta, gamma, xiOut] = fb_logb(logPi, logA, logB, returnXiSum)
% FB_LOGB Pure log-domain Forward-Backward recursion from precomputed logB.
%
% Uses log-sum-exp for both forward and backward recursions so extreme
% emission likelihood differences across states never underflow to zero.
%
% Syntax:
%   [logLik, logAlpha, logBeta, gamma, xiOut] = fb_logb(logPi, logA, logB)
%   [logLik, logAlpha, logBeta, gamma, xiOut] = fb_logb(logPi, logA, logB, returnXiSum)

if nargin < 4
    returnXiSum = false;
end

[S, T] = size(logB);
logPi = logPi(:);

% Pure log-domain Forward pass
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

% Pure log-domain Backward pass
logBeta = -Inf(S, T);
logBeta(:, T) = 0;

for t = (T - 1):-1:1
    nextTerm = (logB(:, t + 1) + logBeta(:, t + 1)).';
    scores = logA + nextTerm;  % [S, S]
    m = max(scores, [], 2);
    mSafe = m;
    if ~all(isfinite(mSafe))
        mSafe(~isfinite(mSafe)) = 0;
    end
    logBeta(:, t) = m + log(sum(exp(scores - mSafe), 2));
end

% State posteriors gamma(s, t)
logGamma = logAlpha + logBeta;
mG = max(logGamma, [], 1);
mGSafe = mG;
if ~all(isfinite(mGSafe))
    mGSafe(~isfinite(mGSafe)) = 0;
end
logGammaNorm = mG + log(sum(exp(logGamma - mGSafe), 1));
gamma = exp(logGamma - logGammaNorm);
gamma = gamma ./ max(sum(gamma, 1), realmin);

% Transition posteriors
if nargout >= 5
    if returnXiSum
        if T > 1 && isfinite(logLik)
            Aprob = exp(logA);
            logBNext = logB(:, 2:T) + logBeta(:, 2:T);     % [S, T-1]
            c = max(logAlpha(:, 1:(T - 1)), [], 1);         % [1, T-1]
            d = max(logBNext, [], 1);                       % [1, T-1]
            cSafe = c; cSafe(~isfinite(cSafe)) = 0;
            dSafe = d; dSafe(~isfinite(dSafe)) = 0;
            alphaScaled = exp(logAlpha(:, 1:(T - 1)) - cSafe);
            betaBScaled = exp(logBNext - dSafe);
            w = exp(c + d - logLik);                        % [1, T-1]
            xiOut = Aprob .* ((alphaScaled .* w) * betaBScaled.');
        else
            xiOut = zeros(S, S);
        end
    else
        if T > 1
            xiOut = zeros(S, S, T - 1);
            if isfinite(logLik)
                for t = 1:(T - 1)
                    nextTerm = (logB(:, t + 1) + logBeta(:, t + 1)).';
                    logXi_t = logAlpha(:, t) + logA + nextTerm;
                    mX = max(logXi_t(:));
                    if isfinite(mX)
                        logXiNorm = mX + log(sum(exp(logXi_t(:) - mX)));
                        xiOut(:, :, t) = exp(logXi_t - logXiNorm);
                    end
                end
            end
        else
            xiOut = zeros(S, S, 0);
        end
    end
end

end
