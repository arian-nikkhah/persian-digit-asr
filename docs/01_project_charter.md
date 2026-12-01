# Project Charter: ASR.AI — Isolated Persian Digit Recognition (v1.0)

**Version:** 1.0  
**Status:** Active (Baseline Architecture)  
**Target Runtime:** MATLAB R2024a (Windows x64)  
**Repository Root:** `ASR.AI/`

---

## 1. Mission Statement

Build a reproducible, modular, numerically stable Automatic Speech Recognition (ASR) baseline in **MATLAB R2024a** for **isolated Persian spoken digits (`0`–`9`)** using a classical **left-to-right Gaussian Mixture Model – Hidden Markov Model (GMM-HMM)** pipeline with 39-dimensional MFCC acoustic features.

---

## 2. Scope (v1.0)

### In Scope
- **Dataset:** Local Persian Digits Audio Dataset stored in `raw/0` through `raw/9` (3,682 `.wav` utterances).
- **Data Auditing & Speaker-Disjoint Splitting:** Full waveform audit, speaker/session group inference from `<digit>_<utt_index>.wav`, and deterministic Train / Validation / Test splits with **0% speaker overlap**.
- **Signal Conditioning & VAD:** Mono downmix, resampling to 16 kHz, DC removal, pre-emphasis (`0.97`), peak normalization, and energy + zero-crossing rate (ZCR) Voice Activity Detection (VAD) with hangover margins to preserve weak unvoiced Persian consonants (`/s/`, `/sh/`, `/f/`, `/h/`).
- **Acoustic Feature Extraction:** 25 ms Hamming window, 10 ms hop, 13 static MFCCs + 13 Delta ($\Delta$) + 13 Delta-Delta ($\Delta\Delta$) = 39-dimensional `[39, T]` feature matrices with per-utterance Cepstral Mean and Variance Normalization (CMVN).
- **Acoustic Modeling & Decoding:** One left-to-right diagonal-covariance GMM-HMM per digit (`0`–`9`), trained via numerically stable log-domain Baum-Welch EM with variance flooring and minimum mixture weight flooring, evaluated via maximum-likelihood scoring across all 10 models.
- **Evaluation & Documentation:** Unseen-speaker held-out evaluation, confusion matrix & diagnostic plots, reproducible `scripts/run_pipeline.m`, English engineering docs, and a complete Persian educational handbook in `docs/persian_guide/`.

### Out of Scope (v1.0)
- Continuous/connected digit strings or multi-word Persian ASR.
- Deep learning / neural acoustic models (CNN, RNN, Transformer, Wav2Vec2).
- Real-time microphone streaming UI (offline batch evaluation first).
- Modifying, renaming, or moving files inside `raw/`.

---

## 3. Quantitative Success Criteria

| Metric / Invariant | Target Threshold (v1.0) | Verification Stage |
| :--- | :--- | :--- |
| **Unseen-Speaker Test Accuracy** | **$\ge 85.0\%$** | Milestone 5 (`test_split`) |
| **Minimum Per-Digit F1-Score (`0`–`9`)** | **$\ge 0.75$** for every digit | Milestone 5 (`test_split`) |
| **Speaker Overlap (Train/Val/Test)** | **Strictly $0\%$** (`intersect == empty`) | Milestone 2 & 5 |
| **Numerical Stability** | **$0$ `NaN` / `Inf`** in audio, features, posteriors, and models | Milestones 3, 4, 5 |
| **Baum-Welch Convergence** | Monotonic non-decreasing `logLikHistory` (within numerical tolerance) | Milestone 4 & 5 |
| **No Collapsed Classes** | All 10 digit classes predicted with non-trivial recall | Milestone 5 |

---

## 4. Milestone Roadmap & Ownership

| Milestone | Deliverable | Lead Role |
| :--- | :--- | :--- |
| **M1: Repository Scaffold** | Directory tree, `.gitignore`, `LICENSE`, `requirements.txt`, Charter, Data Dictionary, Decision Log, `config/project_config.m` | `@repo-architect` |
| **M2: Data Audit & Splits** | `src/utils/*.m`, full 3,682-file audit, `speaker_id` inference, 0%-overlap splits in `data/processed/` | `@data-auditor` |
| **M3: DSP & Feature Pipeline** | `src/preprocessing/*.m`, `src/features/*.m`, VAD & `[39, T]` MFCC+CMVN verified in `project_config.m` | `@dsp-feature-engineer` |
| **M4: GMM-HMM Modeling** | `src/models/*.m`, `src/decision/*.m`, validation tuning, `models_saved/baseline_gmm_hmm.mat` | `@hmm-architect` |
| **M5: Evaluation & Pipeline** | `src/evaluation/*.m`, `scripts/run_pipeline.m`, held-out test metrics & figures in `outputs/` | `@eval-verifier` |
| **M6: Technical & Persian Docs** | `docs/04_experiment_report.md`, final `README.md`, complete `docs/persian_guide/*.md` | `@eval-verifier` & `@persian-educator` |

---

## 5. Key Risks & Mitigations

1. **Data Leakage Across Splits:** Splitting utterances randomly would leak the same speaker's voice across Train and Test, inflating accuracy artificially.  
   *Mitigation:* Infer speaker/session groups from `utt_index` structure across `0..9` (Decision D002) and programmatically assert empty speaker intersections before saving splits.
2. **Clipping Unvoiced Consonants in VAD:** Digits like *Sefr* (`0`), *Se* (`3`), *Shesh* (`6`), *Haft* (`7`), and *Hasht* (`8`) begin or end with low-energy fricatives/aspirates.  
   *Mitigation:* Combine energy with ZCR and apply onset/offset hangover margins plus minimum-duration safety fallbacks.
3. **Log-Domain Underflow & Covariance Collapse:** Multiplying small Gaussian likelihoods across long frame sequences underflows IEEE-754 double precision, and sparse mixture components can collapse to zero variance.  
   *Mitigation:* Perform all Forward-Backward calculations in the log-sum-exp domain and enforce diagonal variance floors and minimum mixture weights.
