# Experiment Report: ASR.AI — Isolated Persian Digit Recognition (v1.0)

**Runtime:** MATLAB R2024a (Windows x64)  
**Architecture:** Pre-VAD STFT Spectral Subtraction + Energy/ZCR Dominant-Island VAD + 39-Dim MFCC/$\Delta$/$\Delta\Delta$ (CMVN) + 10 Left-to-Right Diagonal GMM-HMMs (`S = 7`, `K = 8`, 1-state skip)  
**Model Bundle:** `models_saved/baseline_gmm_hmm.mat`  
**Evaluation Artifacts:** `outputs/eval_results.mat`, `outputs/eval_per_class.csv`, `outputs/eval_per_speaker.csv`, `outputs/eval_summary.json`

---

## 1. Executive Summary & Charter v1.0 Gate

All Project Charter v1.0 quantitative and numerical-stability targets were verified end-to-end in MATLAB R2024a via [`scripts/run_pipeline.m`](../scripts/run_pipeline.m) on the held-out, unseen-speaker `test_split` (`556` utterances across `4` speakers never seen during training or hyperparameter tuning):

| Charter v1.0 Criterion | Target | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Unseen-Speaker Test Accuracy** | $\ge 85.0\%$ | **`92.63%`** (`515 / 556`) | **PASS** |
| **Minimum Per-Digit F1-Score (`0`–`9`)** | $\ge 0.75$ | **`0.8381`** (Digit `0` *Sefr*; range `0.8381–0.9825`) | **PASS** |
| **Speaker Overlap (Train / Val / Test)** | Strictly $0\%$ | **`0%`** (`13 / 4 / 4` disjoint speakers) | **PASS** |
| **Numerical Stability (`NaN` / `Inf`)** | $0$ | **`0` `NaN`, `0` `Inf`** across audio, features, models, scores | **PASS** |
| **Baum-Welch Convergence** | Monotonic non-decreasing | **`10 / 10` monotonic** (`diff(logLik) >= -1e-9`) | **PASS** |
| **No Collapsed Classes** | All 10 digits active | **`10 / 10` predicted** (per-digit recall `80.70%–98.18%`) | **PASS** |

---

## 2. Dataset Audit & Speaker-Disjoint Split Summary

- **Raw Corpus (`raw/0..9`):** `3,682` `.wav` files (`16,000 Hz`, `16-bit` PCM; `70` mono `SPK01`, `3,612` stereo `SPK02..SPK21`; duration `0.6735–6.0135 s`, median `1.6227 s`; `0` clipped, `0` non-finite, `4` near-silent flagged files `1_694`, `3_707`, `4_722`, `8_1185`).
- **Speaker-Disjoint Partitioning (`seed = 42`):**

| Split | Speakers | Speaker IDs | Utterances | Share | Trimmed Frames `[min..max]` (med) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Train** | `13` | `SPK03, SPK05, SPK06, SPK08, SPK09, SPK10, SPK11, SPK13, SPK15, SPK18, SPK19, SPK20, SPK21` | `2,576` | `69.96%` | `19..265` (`90.0`) |
| **Validation** | `4` | `SPK04, SPK07, SPK14, SPK17` | `550` | `14.94%` | `27..252` (`91.0`) |
| **Test (Held-Out)** | `4` | `SPK01, SPK02, SPK12, SPK16` | `556` | `15.10%` | `14..272` (`100.5`) |
| **Total** | **`21`** | `SPK01`..`SPK21` | **`3,682`** | `100.0%` | `0` `NaN`/`Inf`, `0` VAD fallbacks |

---

## 3. Iterative Validation Tuning & Feature Ablations (`val_split`)

All DSP and HMM tuning was performed strictly on `train_split -> val_split` while keeping `test_split` isolated:

| Experiment / Stage | Key Configuration | `ValAcc` | `Val Min F1` | `Others (SPK04/14/17)` | `SPK07` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Initial Baseline | `S=6, K=8, vf=0.01`, no SpecSub, `max_db=-20` | `76.00%` | `0.5976` | `91.8%` | `40.00%` | `SPK07` `-23 dB` noise kept (`mean T=183.6`) |
| Mean-Only CMN | `max_db=-12`, `cmvn_var_norm=false` | `74.36%` | — | `88.46%` | `40.00%` | Confirms variance CMVN is essential |
| Dynamic Mel Floor | `-25 dB` relative Mel floor | `73.45%` | — | `84.62%` | `46.25%` | Degrades clean speakers |
| Wiener + CMN+GVN | `200-6000 Hz`, global train std | `77.27%` | `0.6963` | `91.03%` | `43.75%` | Underperforms per-utterance CMVN |
| 2x Multi-Condition | `clean + 8..16 dB noise` (`5,152` utts) | `79.64%` | `0.7563` | — | — | Worse than clean + SpecSub |
| Stream Ablations | Drop `c0` (`[2:39]`) / `static*0.6 + D/DD` | `79.27%` / `82.00%` | `0.7717` / — | `91.79%` / — | `48.75%` / `55.62%` | Full 39-dim `c0..c12` performs best |
| SpecSub + Dominant VAD | `PreVAD-SpecSub`, `max_db=-10`, `S=6, K=8, vf=0.15` | `83.27%` | `0.8099` | `93.85%` | `57.50%` | `SPK07` `mean T` reduced `183.6 -> 102.8` |
| High Complexity (`K=12`) | `S=6, K=12, vf=0.12, allowSkip=true` | `81.27%` | `0.8070` | `93.59%` | `51.25%` | Overfits clean speakers |
| **Final Tuned Model** | **`S=7, K=8, numIter=22, vf=0.20, allowSkip=true`** | **`83.82%`** | **`0.7597`** | **`94.87%`** | **`56.88%`** | Selected for held-out test evaluation |

*Note on validation `Min F1`:* On `val_split`, `evaluate_asr` computed `461/550` (`83.82%`), `Macro F1 = 0.8400`, and `Min F1 = 0.7597` (`Digit 0`, Precision `0.6622`, Recall `0.8909`), with `SPK04 = 91.11%`, `SPK07 = 56.88%`, `SPK14 = 100.00%`, and `SPK17 = 95.20%`.

---

## 4. Final Held-Out Unseen-Speaker Test Results (`test_split`)

### 4.1 Overall Test Summary
- **Utterances Evaluated:** `556` (`4` unseen speakers: `SPK01, SPK02, SPK12, SPK16`)
- **Overall Accuracy:** **`92.63%`** (`515 / 556` correct)
- **Macro Precision:** `0.9273` | **Macro Recall:** `0.9262` | **Macro F1:** **`0.9254`** | **Weighted F1:** `0.9267`
- **Minimum Per-Digit F1:** **`0.8381`** (`Sefr (0)`)
- **Mean Log-Likelihood Margin (Top1 − Top2):** `143.18`
- **Numerical Integrity:** `0 NaN`, `0 Inf`

### 4.2 Per-Digit Test Performance

| Digit | Label | Support | Predicted | Correct | Precision | Recall | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `Sefr (0)` | `48` | `57` | `44` | `0.7719` | `0.9167` | **`0.8381`** |
| `1` | `Yek (1)` | `58` | `56` | `56` | `1.0000` | `0.9655` | **`0.9825`** |
| `2` | `Do (2)` | `57` | `59` | `54` | `0.9153` | `0.9474` | `0.9310` |
| `3` | `Se (3)` | `57` | `49` | `46` | `0.9388` | `0.8070` | `0.8679` |
| `4` | `Chahar (4)` | `57` | `55` | `53` | `0.9636` | `0.9298` | `0.9464` |
| `5` | `Panj (5)` | `57` | `54` | `54` | `1.0000` | `0.9474` | `0.9730` |
| `6` | `Shesh (6)` | `56` | `60` | `53` | `0.8833` | `0.9464` | `0.9138` |
| `7` | `Haft (7)` | `55` | `56` | `52` | `0.9286` | `0.9455` | `0.9369` |
| `8` | `Hasht (8)` | `55` | `56` | `54` | `0.9643` | `0.9818` | `0.9730` |
| `9` | `Noh (9)` | `56` | `54` | `49` | `0.9074` | `0.8750` | `0.8909` |

### 4.3 Per-Speaker Unseen Test Breakdown

| Speaker ID | Channel Type | Utterances | Correct | Accuracy (%) | Mean Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SPK01` | Mono (`1 ch`) | `70` | `69` | **`98.57%`** | `150.62` |
| `SPK02` | Stereo (`2 ch`) | `240` | `235` | **`97.92%`** | `166.53` |
| `SPK12` | Stereo (`2 ch`) | `110` | `82` | `74.55%` | `89.42` |
| `SPK16` | Stereo (`2 ch`) | `136` | `129` | **`94.85%`** | `141.63` |

### 4.4 Primary Error Modes
1. **Unvoiced Fricative Pair (`Se (3)` -> `Sefr (0)`):** `9` of `57` `Se (3)` utterances (`15.8%`) were decoded as `Sefr (0)`, accounting for the lowest per-digit recall (`80.70%` on `Se`) and precision (`77.19%` on `Sefr`), because both share a voiceless alveolar fricative `/s/` onset followed by short front/mid vowel energy.
2. **Short Open Vowel / Nasal Pairs (`Noh (9)` -> `Do (2)`):** `4` of `56` `Noh (9)` utterances (`7.1%`) were confused with `Do (2)`, driven by overlapping `/o/` vowel formants in shorter utterances.
3. **Speaker Acoustic Variance (`SPK12`):** Three of the four unseen test speakers achieved `94.85%–98.57%` accuracy, while `SPK12` (`74.55%`, mean margin `89.42`) accounted for `28` of the `41` total test errors.

---

## 5. Generated Diagnostic Figures (`outputs/figures/`)

- `outputs/figures/confusion_matrix_test.png` (`.fig`): Row-normalized & count-annotated 10x10 confusion matrix on held-out `test_split`.
- `outputs/figures/confusion_matrix_val.png` (`.fig`): Validation split confusion matrix (`val_split`).
- `outputs/figures/training_curves.png` (`.fig`): Baum-Welch EM log-likelihood convergence curves across all 10 digits (`9/10` converged within tolerance in `16–21` iterations; Digit `2` reached `22` iterations monotonically; `10/10` strictly non-decreasing).
- `outputs/figures/feature_diagnostics.png` (`.fig`): Standardized waveform with Energy+ZCR VAD onset/offset boundaries, 39-dimensional MFCC+$\Delta$+$\Delta\Delta$ CMVN heatmap, and split frame-count histogram (`N=556`, median `100` frames).

---

## 6. Reproducibility

Run the full verified pipeline from MATLAB R2024a at the repository root:

```matlab
addpath('scripts');
results = run_pipeline();
```

Optional Name-Value flags (`'ForceRecomputeSplits'`, `'ForceRecomputeFeatures'`, `'ForceRetrain'`, `'Verbose'`) allow recomputing any cached stage from scratch.
