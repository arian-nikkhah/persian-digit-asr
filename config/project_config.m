function cfg = project_config()
% PROJECT_CONFIG Central configuration for the ASR.AI Persian Digit GMM-HMM pipeline.
%
% Syntax:
%   cfg = project_config()
%
% Output:
%   cfg - Struct containing repository paths, class metadata, audio/VAD
%         preprocessing settings, feature extraction config, and HMM/GMM
%         hyperparameters.
%
% Ownership & Handoff:
%   - Section 1 & Section 2 skeleton: @repo-architect (Milestone 1)
%   - Section 2 VAD tuning & Section 3 features: @dsp-feature-engineer (Milestone 3)
%   - Section 4 HMM/GMM hyperparameters: @hmm-architect (Milestone 4)

%% ========================================================================
%  SECTION 1: DYNAMIC PATHS, DATASET LABELS & REPRODUCIBILITY
%  ========================================================================
config_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(config_dir);

cfg.project_name = 'ASR.AI - Persian Isolated Digit Recognition (GMM-HMM)';
cfg.version = '1.0.0';
cfg.seed = 42;

% Directory paths (dynamically resolved relative to repository root)
cfg.paths.project_root   = project_root;
candidate_data_raw       = fullfile(project_root, 'data', 'raw');
candidate_root_raw       = fullfile(project_root, 'raw');
if isfolder(candidate_data_raw)
    cfg.paths.raw_data = candidate_data_raw;
else
    cfg.paths.raw_data = candidate_root_raw;
end

cfg.paths.processed_data = fullfile(project_root, 'data', 'processed');
cfg.paths.models_saved   = fullfile(project_root, 'models_saved');
cfg.paths.outputs        = fullfile(project_root, 'outputs');
cfg.paths.figures        = fullfile(project_root, 'outputs', 'figures');
cfg.paths.docs           = fullfile(project_root, 'docs');
cfg.paths.scripts        = fullfile(project_root, 'scripts');
cfg.paths.src            = fullfile(project_root, 'src');

% Target digit classes (0..9)
cfg.classes        = 0:9;
cfg.num_classes    = numel(cfg.classes);
cfg.class_names    = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
cfg.persian_labels = { ...
    'Sefr (0)', 'Yek (1)', 'Do (2)', 'Se (3)', 'Chahar (4)', ...
    'Panj (5)', 'Shesh (6)', 'Haft (7)', 'Hasht (8)', 'Noh (9)'};

% Speaker-disjoint split policy (enforced in Milestone 2)
cfg.splits.train_ratio = 0.70;
cfg.splits.val_ratio   = 0.15;
cfg.splits.test_ratio  = 0.15;
cfg.splits.require_zero_speaker_overlap = true;

%% ========================================================================
%  SECTION 2: AUDIO CONDITIONING & VOICE ACTIVITY DETECTION (VAD)
%  ========================================================================
cfg.audio.target_fs         = 16000;   % Target sample rate [Hz]
cfg.audio.mono              = true;    % Downmix multi-channel audio to mono
cfg.audio.remove_dc         = true;    % Subtract signal mean (DC offset)
cfg.audio.preemphasis_coeff = 0.97;    % High-pass pre-emphasis alpha (1 - alpha*z^-1)
cfg.audio.normalize_peak    = true;    % Peak-normalize conditioned signal to [-1, 1]
cfg.audio.peak_eps          = 1e-8;    % Guard against division by zero on silent files

% Pre-VAD STFT spectral subtraction (attenuates stationary room/mic noise)
cfg.audio.specsub.enabled        = true;   % Enable pre-VAD spectral subtraction
cfg.audio.specsub.frame_ms       = 25;     % STFT frame length [ms]
cfg.audio.specsub.hop_ms         = 10;     % STFT hop length [ms]
cfg.audio.specsub.nfft           = 512;    % FFT size
cfg.audio.specsub.noise_quantile = 0.20;   % Quietest 20% frames used for noise PSD
cfg.audio.specsub.oversub        = 1.5;    % Spectral oversubtraction factor alpha
cfg.audio.specsub.spectral_floor = 0.05;   % Minimum residual power ratio beta
cfg.audio.specsub.fmin_hz        = 120;    % Lower band limit for noise-frame ranking [Hz]
cfg.audio.specsub.fmax_hz        = 7200;   % Upper band limit for noise-frame ranking [Hz]

% VAD / Endpointing configuration (energy + ZCR with dominant-island selection)
% Designed to preserve weak unvoiced Persian consonants (/s/, /sh/, /f/, /h/)
% while trimming leading/trailing noise and ignoring isolated edge clicks.
cfg.audio.vad.enabled                 = true;
cfg.audio.vad.frame_ms                = 25;    % VAD analysis frame length [ms]
cfg.audio.vad.hop_ms                  = 10;    % VAD frame hop [ms]
cfg.audio.vad.energy_thresh_db        = -38;   % Base RMS threshold relative to peak frame [dB]
cfg.audio.vad.noise_percentile        = 15;    % Lower percentile for adaptive noise-floor estimate
cfg.audio.vad.snr_margin_db           = 10;    % Adaptive margin above estimated noise floor [dB]
cfg.audio.vad.max_energy_thresh_db    = -10;   % Upper cap on adaptive energy threshold [dB]
cfg.audio.vad.min_active_frames       = 3;     % Minimum contiguous active frames to ignore clicks
cfg.audio.vad.gap_bridge_frames       = 12;    % Bridge short silence gaps (<=120 ms) inside words
cfg.audio.vad.dominant_island_only    = true;  % Select highest-energy island to drop edge clicks
cfg.audio.vad.zcr_thresh              = 0.18;  % ZCR threshold [0..1] for unvoiced fricative extension
cfg.audio.vad.unvoiced_energy_thresh_db = -50; % Minimum relative energy [dB] for ZCR extension
cfg.audio.vad.zcr_max_extend_frames   = 15;    % Max frames (~150 ms) to expand endpoints via ZCR
cfg.audio.vad.hangover_frames         = 6;     % Symmetric onset/offset hangover margin [frames]
cfg.audio.vad.min_speech_sec          = 0.12;  % Safety fallback threshold: minimum trimmed speech [s]

%% ========================================================================
%  SECTION 3: ACOUSTIC FEATURE EXTRACTION (MFCC + Delta + Delta-Delta + CMVN)
%  ========================================================================
cfg.features.frame_ms         = 25;       % Analysis frame length [ms] (400 samples @ 16 kHz)
cfg.features.hop_ms           = 10;       % Frame hop [ms] (160 samples @ 16 kHz)
cfg.features.window_type      = 'hamming';% Analysis window ('hamming')
cfg.features.nfft             = 512;      % FFT size (next power of 2 >= frame length)
cfg.features.num_mel_filters  = 26;       % Number of triangular Mel filterbank channels
cfg.features.fmin_hz          = 120;      % Lower Mel filterbank cutoff [Hz]
cfg.features.fmax_hz          = 7200;     % Upper Mel filterbank cutoff [Hz] (capped at fs/2)
cfg.features.num_ceps         = 13;       % Static MFCC count (c0..c12, decorrelated via DCT)
cfg.features.log_energy_floor = 1e-12;    % Numerical floor before natural log compression
cfg.features.delta_window     = 2;        % Half-width N for Delta/Delta-Delta regression (2N+1=5)
cfg.features.feat_dim         = 39;       % Total acoustic dimension (13 static + 13 D + 13 DD)
cfg.features.cmvn_enabled     = true;     % Apply per-utterance Cepstral Mean & Variance Norm
cfg.features.cmvn_var_norm    = true;     % Scale each feature dim to unit temporal std
cfg.features.cmvn_eps         = 1e-8;     % Variance floor guard during CMVN division

%% ========================================================================
%  SECTION 4: GMM-HMM MODELING & DECODING (@hmm-architect, Milestone 4)
%  ========================================================================
% Left-to-right Bakis HMM topology with single-skip transitions (i -> i, i+1, i+2)
% and diagonal-covariance GMM emissions tuned strictly on train_split + val_split.
cfg.hmm.numStates        = 7;      % Emitting left-to-right states per digit model
cfg.hmm.numMix           = 8;      % Diagonal Gaussian mixture components per state
cfg.hmm.numIter          = 22;     % Maximum Baum-Welch EM iterations per digit
cfg.hmm.tol              = 1e-4;   % Relative log-likelihood convergence tolerance
cfg.hmm.varFloor         = 0.20;   % Minimum diagonal variance floor (prevents collapse)
cfg.hmm.minWeight        = 1e-3;   % Minimum mixture weight floor per component
cfg.hmm.transFloor       = 1e-8;   % Minimum probability on allowed transitions
cfg.hmm.selfTransInit    = 0.70;   % Initial self-transition probability A(i, i)
cfg.hmm.allowSkip        = true;   % Allow 1-state skip transition A(i, i+2)
cfg.hmm.initViterbiIters = 0;      % Uniform segmentation + k-means++ init before EM
cfg.hmm.verbose          = false;  % Per-iteration EM logging flag

end
