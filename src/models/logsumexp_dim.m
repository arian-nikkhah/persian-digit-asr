function out = logsumexp_dim(A, dim)
% LOGSUMEXP_DIM Numerically stable log-sum-exp along a specified dimension.
%
% Syntax:
%   out = logsumexp_dim(A)
%   out = logsumexp_dim(A, dim)
%
% Inputs:
%   A   - Numeric double array of arbitrary size (may contain -Inf entries).
%   dim - Dimension along which to reduce (default: first non-singleton dim).
%
% Output:
%   out - Double array equal to log(sum(exp(A), dim)) computed without
%         overflow or NaN when all elements along dim are -Inf.

if nargin < 2 || isempty(dim)
    dim = find(size(A) ~= 1, 1, 'first');
    if isempty(dim)
        dim = 1;
    end
end

if isempty(A)
    out = -Inf(size(A), 'like', A);
    return;
end

m = max(A, [], dim);
% Replace non-finite maxima (all -Inf slices) with 0 before subtraction so
% (-Inf) - (-Inf) never produces NaN; exp(-Inf - 0) = 0 cleanly gives -Inf.
mSafe = m;
mSafe(~isfinite(mSafe)) = 0;

out = m + log(sum(exp(A - mSafe), dim));

end
