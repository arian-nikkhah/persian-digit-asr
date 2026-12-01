function gmmState = kmeans_diag(X, K, varFloor, minWeight, maxKmeansIter)
% KMEANS_DIAG Fit a diagonal-covariance GMM via deterministic k-means++.
%
% Syntax:
%   gmmState = kmeans_diag(X, K, varFloor, minWeight)
%   gmmState = kmeans_diag(X, K, varFloor, minWeight, maxKmeansIter)
%
% Inputs:
%   X             - [D, N] double matrix of pooled frames for one HMM state.
%   K             - Scalar integer number of Gaussian mixture components.
%   varFloor      - Scalar double minimum diagonal variance floor.
%   minWeight     - Scalar double minimum mixture weight floor.
%   maxKmeansIter - Maximum Lloyd iterations (default: 25).
%
% Output:
%   gmmState - Struct with fields:
%                .weights    [1, K] double
%                .logWeights [1, K] double
%                .means      [D, K] double
%                .vars       [D, K] double

if nargin < 5 || isempty(maxKmeansIter)
    maxKmeansIter = 25;
end

[D, N] = size(X);
if N == 0
    error('kmeans_diag:EmptyData', 'Cannot initialize GMM from zero frames.');
end

globalMean = mean(X, 2);
globalVar = max(var(X, 1, 2), varFloor);

if K == 1 || N < 2
    gmmState.weights = ones(1, K) / K;
    gmmState.logWeights = log(gmmState.weights);
    gmmState.means = repmat(globalMean, 1, K);
    gmmState.vars = repmat(globalVar, 1, K);
    return;
end

% Deterministic k-means++ seeding using current RNG stream
centers = zeros(D, K);
firstIdx = randi(N);
centers(:, 1) = X(:, firstIdx);
minDistSq = sum((X - centers(:, 1)) .^ 2, 1);

for k = 2:K
    totalDist = sum(minDistSq);
    if totalDist <= eps
        idx = randi(N);
    else
        probs = minDistSq / totalDist;
        cdf = cumsum(probs);
        r = rand();
        idx = find(cdf >= r, 1, 'first');
        if isempty(idx)
            idx = N;
        end
    end
    centers(:, k) = X(:, idx);
    distSq = sum((X - centers(:, k)) .^ 2, 1);
    minDistSq = min(minDistSq, distSq);
end

% Lloyd assignment & update loop
assign = ones(1, N);
xNormSq = sum(X .^ 2, 1);  % [1, N]

for it = 1:maxKmeansIter
    cNormSq = sum(centers .^ 2, 1)';  % [K, 1]
    distMat = max(cNormSq + xNormSq - 2 * (centers' * X), 0);  % [K, N]
    [~, newAssign] = min(distMat, [], 1);

    if it > 1 && isequal(newAssign, assign)
        break;
    end
    assign = newAssign;

    for k = 1:K
        members = (assign == k);
        if any(members)
            centers(:, k) = mean(X(:, members), 2);
        else
            % Split the most populated cluster with small jitter
            counts = accumarray(assign(:), 1, [K, 1]);
            [~, bigK] = max(counts);
            bigMembers = find(assign == bigK);
            pick = bigMembers(randi(numel(bigMembers)));
            centers(:, k) = X(:, pick) + 1e-4 * sqrt(globalVar) .* randn(D, 1);
        end
    end
end

% Estimate weights, means, and diagonal variances
weights = zeros(1, K);
means = centers;
vars = zeros(D, K);

for k = 1:K
    members = (assign == k);
    nk = sum(members);
    weights(k) = nk / N;
    if nk >= 2
        Xk = X(:, members);
        means(:, k) = mean(Xk, 2);
        vars(:, k) = max(var(Xk, 1, 2), varFloor);
    elseif nk == 1
        means(:, k) = X(:, members);
        vars(:, k) = globalVar;
    else
        vars(:, k) = globalVar;
    end
end

weights = max(weights, minWeight);
weights = weights / sum(weights);

gmmState.weights = weights;
gmmState.logWeights = log(weights);
gmmState.means = means;
gmmState.vars = max(vars, varFloor);

end
