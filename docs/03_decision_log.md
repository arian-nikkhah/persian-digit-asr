# Architectural Decision Log: ASR.AI

This log records key engineering and modeling decisions, their rationale, and their consequences across the project lifecycle.

---

## D001 — Dataset Scope & Classical GMM-HMM Baseline
- **Date:** 2026-11-29 (Milestone 1)
- **Owner:** `@repo-architect`
- **Decision:** Target isolated spoken Persian digits (`0`–`9`) on the local 3,682-utterance dataset (`raw/0..9`) using a MATLAB R2024a **left-to-right diagonal-covariance GMM-HMM** architecture (one model per digit) rather than deep neural networks.
- **Rationale:**
  - Provides full mathematical transparency and interpretability for educational documentation (`docs/persian_guide/`).
  - Performs reliably on ~370 utterances per class without requiring GPUs or massive training corpora.
  - Naturally models variable-length temporal speech trajectories via HMM states and acoustic feature distributions via diagonal GMMs.
- **Consequences:** All acoustic modeling (`src/models/`) and decoding (`src/decision/`) must operate cleanly in the log domain to avoid numerical underflow on sequence likelihoods.

---

## D002 — Speaker-ID Inference for Strict 0% Speaker Overlap
- **Date:** 2026-11-29 (Milestone 1)
- **Owner:** `@repo-architect` (implemented in Milestone 2 by `@data-auditor`)
- **Decision:** Infer `speaker_id` / recording-session groupings by analyzing `utt_index` structure across digits `0..9` (and acoustic/channel consistency where needed) in `<digit>_<utt_index>.wav`, and enforce **strictly 0% speaker overlap** across Train, Validation, and Test splits.
- **Rationale:**
  - Raw files follow `<digit>_<utt_index>.wav` without explicit speaker directory hierarchy.
  - Naive random utterance splitting leaks speaker timbre, microphone characteristics, and background acoustics between Train and Test, causing overly optimistic accuracy that fails on unseen speakers.
- **Consequences:**
  - `src/utils/infer_speaker_groups.m` and `create_speaker_disjoint_splits.m` must verify `intersect(TrainSpeakers, TestSpeakers) == empty` and `intersect(TrainSpeakers, ValSpeakers) == empty` programmatically.
  - All Charter v1.0 accuracy targets (`>= 85.0%`) apply strictly to unseen-speaker held-out `test_split`.

---

## D003 — Dynamic Paths & Cross-Platform Label Conventions
- **Date:** 2026-11-29 (Milestone 1)
- **Owner:** `@repo-architect`
- **Decision:**
  1. Resolve all repository paths dynamically in `config/project_config.m` relative to `fileparts(fileparts(mfilename('fullpath')))`—never hardcode absolute user paths in MATLAB scripts.
  2. Resolve `cfg.paths.raw_data` to `fullfile(project_root, 'data', 'raw')` if that directory exists, falling back to `fullfile(project_root, 'raw')`.
  3. Represent digit targets via integer `cfg.classes = 0:9`, string names `cfg.class_names = {'0',...,'9'}`, and ASCII-safe Romanized Persian labels `cfg.persian_labels = {'Sefr (0)', ..., 'Noh (9)'}`.
- **Rationale:**
  - Guarantees portability across Windows/Linux/macOS checkouts and accommodates both `raw/` (current layout) and `data/raw/` conventions.
  - Avoids RTL/font rendering glitches in MATLAB `confusionchart`, legends, and exported figure titles while keeping all code in professional English.
- **Consequences:** Every pipeline function must accept `cfg` from `project_config()` rather than constructing relative `../raw` paths ad hoc.

---

## D004 — Standardized Audio Conditioning & 39-Dim MFCC Pipeline
- **Date:** 2026-11-29 (Milestone 1)
- **Owner:** `@repo-architect` (finalized in Milestone 3 by `@dsp-feature-engineer`)
- **Decision:** Standardize every utterance to a finite `double` `[N, 1]` mono signal at `16000` Hz with DC removal, first-order pre-emphasis (`alpha = 0.97`), peak normalization, and energy + ZCR VAD with hangover margins; extract `[39, T]` features (`13` static MFCC + `13` $\Delta$ + `13` $\Delta\Delta$) with per-utterance CMVN.
- **Rationale:**
  - Downmixing stereo to mono and unifying sample rate eliminates channel/rate mismatches discovered across raw recordings.
  - Pre-emphasis flattens spectral tilt and boosts higher-frequency formants and fricative energy.
  - Energy + ZCR VAD with hangover margins prevents clipping weak unvoiced Persian consonants (`/s/`, `/sh/`, `/f/`, `/h/`).
  - DCT-decorrelated MFCCs satisfy the diagonal-covariance assumption of diagonal GMM-HMMs, while $\Delta$ and $\Delta\Delta$ capture coarticulation dynamics and CMVN reduces channel/speaker offset variance.
- **Consequences:** `cfg.audio` and `cfg.features` serve as the single source of truth for preprocessing and feature extraction.

---

## D005 — Contiguous Session Speaker-ID Inference (`SPK01`..`SPK21`) & Near-Silent Retention
- **Date:** 2026-11-29 (Milestone 2)
- **Owner:** `@data-auditor` (verified by `@eval-verifier`)
- **Challenge:** The `3,682` raw recordings (`raw/0..9`) lack explicit speaker directories, mix `70` mono (`1..70`) and `3,612` stereo (`71..3682`) files, and include `4` near-silent files (`1_694`, `3_707`, `4_722`, `8_1185`; `peak = 6.10e-05`, `rms ~ 1.9e-05`).
- **Action / Decision:** Inferred speaker/session boundaries in `src/utils/infer_speaker_groups.m` from `digit(i) < digit(i-1)` wrap-arounds, `utt_index` gaps, and native format changes; partitioned whole speaker groups deterministically (`seed=42`) in `create_speaker_disjoint_splits.m`; retained near-silent files with `is_near_silent = true` for full dataset accounting and explicit VAD fallback verification.
- **Measured Result:** Identified `21` contiguous speaker groups (`SPK01`..`SPK21`) and created balanced splits with **0% speaker overlap**: `train` (`2,576` utts, `13` speakers), `val` (`550` utts, `4` speakers), and `test` (`556` utts, `4` speakers), covering all 10 digits `0..9` in every split.

---

## D006 — Pre-VAD STFT Spectral Subtraction & Dominant-Island VAD for Noisy Speakers and Edge Clicks
- **Date:** 2026-11-29 (Milestones 3–4 iteration)
- **Owner:** `@dsp-feature-engineer` & `@hmm-architect` (verified by `@eval-verifier`)
- **Challenge:** Initial validation accuracy (`S=6, K=8, varFloor=0.01`) stalled at `76.00%`, driven by `SPK07` (`160` val utterances, `40.00%` accuracy vs `91.8%` on `SPK04/14/17`). Diagnostics revealed a `-23.0 dB` stationary `0–500 Hz` noise floor on `SPK07` (`8–13 dB` SNR vs `18–31 dB` on clean speakers), causing `cfg.audio.vad.max_energy_thresh_db = -20` to retain untrimmed noisy frames (`SPK07` `mean T = 183.6`), while `first_idx..last_idx` endpoint spanning trapped up to `1.5s` of noise between isolated edge clicks (`0_1199`, `1_1223`, `0_1206`).
- **Action / Decision:** Added Pre-VAD STFT power spectral subtraction (`src/preprocessing/apply_spectral_subtraction.m`: `25 ms` frame, `10 ms` hop, `512`-pt FFT, quietest `20%` frames in `120–7200 Hz`, `oversub = 1.5`, `spectral_floor = 0.05`) inside `preprocess_utterance.m`; raised `cfg.audio.vad.max_energy_thresh_db` from `-20` to `-10 dB`; added `gap_bridge_frames = 12` (`120 ms`) and `dominant_island_only = true` in `trim_silence_vad.m` prior to ZCR fricative extension and `6`-frame hangover; and aligned Mel filterbank limits to `120–7200 Hz` (`cfg.features`).
- **Measured Result:** `SPK07` mean trimmed frames dropped from `183.6` to `102.8` (`93.5` median), `SPK07` validation accuracy jumped from `40.00%` to `57.50%` (`56.88%` in final model), lifting overall `val_split` accuracy from `76.00%` to `83.27%` (`S=6, K=8, vf=0.15`) and `83.82%` (`S=7, K=8, vf=0.20`).

---

## D007 — Feature Ablations: Retaining Full 39-Dim MFCC (`c0..c12`) & Per-Utterance Variance CMVN
- **Date:** 2026-11-29 (Milestones 3–4 iteration)
- **Owner:** `@hmm-architect` & `@dsp-feature-engineer`
- **Challenge:** Even after spectral subtraction, `SPK07` exhibited a high-frequency spectral tilt (`centroid = 4142.2 Hz` vs `2684–3793 Hz` on `SPK04/14/17`) and lower SNR, prompting tests of alternative feature normalization and cepstral stream selection.
- **Action / Decision:** Evaluated five ablations strictly on `train_split -> val_split`: (1) mean-only CMN (`cmvn_var_norm=false`), (2) `-25 dB` dynamic Mel energy floor, (3) `200–6000 Hz` Wiener-SpecSub + `CMN + Global Train Std (GVN)`, (4) dropping `c0` (`[2:39]`), and (5) down-weighting static coefficients (`static*0.6 + D/DD`). Retained all `39` dimensions (`c0..c12 + Delta + Delta-Delta`) with `cmvn_var_norm=true`.
- **Measured Result:** Every alternative underperformed full 39-dim per-utterance CMVN (`83.27%` under `S=6, K=8`): `cmvn_var_norm=false` scored `74.36%`, `-25 dB` dynamic Mel floor scored `73.45%`, `CMN+GVN` scored `77.27%` (`MinF1=0.6963`), dropping `c0` scored `79.27%`, and `static*0.6` scored `82.00%`. Per-utterance mean and variance normalization proved critical for cross-speaker generalization.

---

## D008 — Pure Log-Domain Log-Sum-Exp Forward-Backward & Vectorized Baum-Welch
- **Date:** 2026-11-29 (Milestone 4)
- **Owner:** `@hmm-architect` (verified by `@eval-verifier`)
- **Challenge:** Initial `init_gmm_hmm.m` used $O(N^2)$ frame concatenation and unvectorized Forward-Backward loops (`~87.8s` for Digit `0` on multi-condition data). Subsequently, an experimental Rabiner per-frame max-shift scaling inside `fb_logb.m` triggered `-Inf` underflow in Variant 2 (`task-671`) when unreachable states had higher emission `logB` than active states.
- **Action / Decision:** Refactored `init_gmm_hmm.m` to $O(N)$ cell preallocation, packed utterance frames into `XAll` (`[D, Ttotal]`) for mean-centered BLAS `dgemm` evaluation in `gmm_logpdf.m`, and restored pure log-domain `logsumexp_dim` arithmetic in `fb_logb.m` and `forward_log.m` with a `bestHmm` rollback guard in `train_gmm_hmm_bw.m`.
- **Measured Result:** Vectorized `fb_logb.m` matched the reference within `1.49e-12` with **0 `NaN`/`Inf`** across all training and decoding runs; all 10 digit models trained on `2,576` utterances in `118.02s` with strictly monotonic `logLikHistory` (`diff >= -1e-9`).

---

## D009 — Regularized Left-to-Right Bakis Topology (`S=7, K=8, varFloor=0.20, allowSkip=true`) Over Multi-Condition Augmentation
- **Date:** 2026-11-29 (Milestone 4)
- **Owner:** `@hmm-architect`
- **Challenge:** Clean-vs-noisy speaker mismatch (`SPK07`) raised the question of whether 2x multi-condition noise augmentation on `train_split` (`5,152` utterances with `8–16 dB` pink/white noise) or higher GMM complexity (`K=12`) would outperform clean regularized models.
- **Action / Decision:** Benchmarked 2x multi-condition training and swept `numStates \in {5..9}`, `numMix \in {4,6,8,10,12}`, `varFloor \in {0.10..0.30}`, and `allowSkip \in {false, true}` strictly on `train_split -> val_split` (leaving `test_split` untouched). Locked `S=7`, `K=8`, `numIter=22`, `varFloor=0.20`, `minWeight=1e-3`, `allowSkip=true`, `initViterbiIters=0` in `config/project_config.m` Section 4.
- **Measured Result:** Multi-condition augmentation scored `79.64%` (`MinF1=0.7563`), `K=12` overfit clean speakers (`81.27%`, `SPK07=51.25%`), and `K=4` underfit (`80.91%`). The regularized `S=7, K=8, varFloor=0.20, allowSkip=true` configuration achieved the best `val_split` accuracy (`83.82%`, `461/550`, `Others=94.87%`, `SPK07=56.88%`, `Val MinF1=0.7597`).

---

## D010 — Held-Out Unseen-Speaker Test Verification & Charter v1.0 Gate
- **Date:** 2026-11-29 (Milestone 5)
- **Owner:** `@eval-verifier`
- **Challenge:** Verify end-to-end reproducibility via `scripts/run_pipeline.m` and confirm all Charter v1.0 criteria on the previously untouched unseen-speaker `test_split` (`556` utterances across `SPK01, SPK02, SPK12, SPK16`).
- **Action / Decision:** Implemented `src/evaluation/` (`compute_metrics.m`, `plot_confusion_matrix.m`, `plot_training_curves.m`, `plot_feature_diagnostics.m`, `evaluate_asr.m`) and `scripts/run_pipeline.m`; executed end-to-end verification in MATLAB R2024a and exported `outputs/eval_results.mat`, CSV/JSON summaries, and publication-grade figures to `outputs/figures/`.
- **Measured Result:** Held-out unseen-speaker `test_split` achieved **`92.63%` overall accuracy (`515/556`)**, **`0.9254` Macro F1**, and **`0.8381` minimum per-digit F1** (all 10 digits `0.8381–0.9825`), passing all Charter v1.0 targets (`>=85.0%` accuracy, `>=0.75` min F1, `0%` speaker overlap, `0` NaN/Inf, monotonic Baum-Welch, no collapsed classes).
