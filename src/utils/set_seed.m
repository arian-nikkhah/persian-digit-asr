function rngState = set_seed(seed)
% SET_SEED Configure MATLAB's random number generator deterministically.
%
% Syntax:
%   rngState = set_seed()
%   rngState = set_seed(seed)
%
% Input:
%   seed - Non-negative integer scalar seed for Mersenne Twister (default: 42).
%
% Output:
%   rngState - Struct returned by rng() describing the active generator state.
%
% Example:
%   rngState = set_seed(cfg.seed);

if nargin < 1 || isempty(seed)
    seed = 42;
end

if ~isnumeric(seed) || ~isscalar(seed) || ~isfinite(seed) || seed < 0 || floor(seed) ~= seed
    error('ASR_AI:InvalidSeed', 'seed must be a finite non-negative integer scalar.');
end

rng(double(seed), 'twister');
rngState = rng();

end
