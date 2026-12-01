function dirPath = ensure_dir(dirPath)
% ENSURE_DIR Create a directory (including parent directories) if it does not exist.
%
% Syntax:
%   dirPath = ensure_dir(dirPath)
%
% Input:
%   dirPath - Directory path to verify or create (char | string scalar).
%
% Output:
%   dirPath - Normalized char path of the existing or newly created directory.
%
% Example:
%   outDir = ensure_dir(cfg.paths.processed_data);

if nargin < 1 || isempty(dirPath)
    error('ASR_AI:InvalidInput', 'ensure_dir requires a non-empty directory path.');
end

if isstring(dirPath)
    if ~isscalar(dirPath)
        error('ASR_AI:InvalidInput', 'dirPath must be a scalar string or char vector.');
    end
    dirPath = char(dirPath);
elseif ~ischar(dirPath)
    error('ASR_AI:InvalidInput', 'dirPath must be a char vector or string scalar.');
end

dirPath = strtrim(dirPath);
if isempty(dirPath)
    error('ASR_AI:InvalidInput', 'dirPath must not be whitespace-only.');
end

if ~isfolder(dirPath)
    [ok, msg, msgId] = mkdir(dirPath);
    if ~ok
        error('ASR_AI:MkdirFailed', 'Failed to create directory "%s" (%s: %s).', ...
            dirPath, msgId, msg);
    end
end

end
