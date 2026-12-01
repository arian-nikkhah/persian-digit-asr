function y = apply_preemphasis(x, alpha)
% APPLY_PREEMPHASIS Apply first-order high-pass pre-emphasis filter to speech.
%
% Implements y[n] = x[n] - alpha * x[n-1] (with y[1] = x[1]) to flatten
% spectral tilt and boost high-frequency formants and unvoiced fricatives.
%
% Syntax:
%   y = apply_preemphasis(x, alpha)
%
% Inputs:
%   x     - Mono audio waveform, double [N, 1].
%   alpha - Pre-emphasis coefficient in [0, 1), default 0.97.
%
% Output:
%   y     - Pre-emphasized waveform, finite double [N, 1].

if nargin < 2 || isempty(alpha)
    alpha = 0.97;
end

validateattributes(alpha, {'numeric'}, {'scalar', 'real', 'finite', '>=', 0, '<', 1}, mfilename, 'alpha');

x = double(x(:));
if isempty(x)
    y = zeros(0, 1, 'double');
    return;
end

y = filter([1, -double(alpha)], 1, x);
y(~isfinite(y)) = 0;

end
