# ASR.AI — Isolated Persian Digit Recognition (GMM-HMM)

A modular, reproducible **MATLAB R2024a** Automatic Speech Recognition (ASR) system for **isolated Persian spoken digits (`0`–`9`)** using **39-dimensional MFCC features** and **left-to-right diagonal-covariance GMM-HMMs**.

> **Status:** Complete & Verified in MATLAB R2024a — Held-out unseen-speaker test accuracy **`92.63%`** (`515/556`), Macro F1 **`0.9254`**, Minimum per-digit F1 **`0.8381`**, **0% speaker overlap**, and **0 `NaN`/`Inf`**.
>
> **Live Interactive Web Simulator (FA / EN):** [Launch Online Simulator on GitHub Pages](https://arian-nikkhah.github.io/persian-digit-asr/) — Upload or record a Persian digit (`0`–`9`), scrub through all 5 real DSP + GMM-HMM stages at 60 FPS, and inspect live filters, spectral subtraction, VAD, 39-dim MFCCs, and Bakis HMM state decoding directly in your browser.

---

## Charter v1.0 Results Summary

| Criterion | Target | Verified Result | Status |
| :--- | :---: | :---: | :---: |
| **Held-Out Unseen-Speaker Test Accuracy** | $\ge 85.0\%$ | **`92.63%`** (`515 / 556`) | **PASS** |
| **Minimum Per-Digit F1-Score (`0`–`9`)** | $\ge 0.75$ | **`0.8381`** (range `0.8381–0.9825`) | **PASS** |
| **Speaker Overlap (Train / Val / Test)** | Strictly $0\%$ | **`0%`** (`13 / 4 / 4` speakers across `21` groups) | **PASS** |
| **Numerical Stability (`NaN` / `Inf`)** | $0$ | **`0` `NaN`, `0` `Inf`** | **PASS** |
| **Baum-Welch Convergence** | Monotonic | **`10 / 10` monotonic** (`S=7`, `K=8`, `allowSkip=true`) | **PASS** |

---

## Repository Structure

```text
ASR.AI/
├── config/
│   └── project_config.m          # Central dynamic paths, labels, audio, feature & HMM config
├── data/
│   └── processed/                # Generated dataset manifests & speaker-disjoint splits (gitignored)
├── docs/
│   ├── 01_project_charter.md     # Project scope, KPIs, milestones & risk mitigations
│   ├── 02_data_dictionary.md     # Raw schema, processed tables & MATLAB tensor/struct contracts
│   ├── 03_decision_log.md        # Architectural & DSP/ML design decisions (D001–D010)
│   ├── 04_experiment_report.md   # Verified experimental results, ablations & error analysis
│   └── persian_guide/            # Persian educational handbook (00..07, assets, Word & PDF guides)
├── Interactive Simulation/       # Zero-dependency 60 FPS HTML5 Canvas web simulator (FA / EN)
├── models_saved/                 # Saved GMM-HMM checkpoints (.mat files gitignored)
├── outputs/
│   └── figures/                  # Confusion matrices, training & feature diagnostics (.png tracked)
├── raw/                          # Read-only raw Persian Digits dataset: 0/ .. 9/ (gitignored)
├── scripts/                      # End-to-end pipeline entrypoints (e.g., run_pipeline.m)
├── src/
│   ├── utils/                    # Dataset audit, speaker-group inference, disjoint splits, seeds
│   ├── preprocessing/            # Conditioning (mono, 16 kHz, DC, pre-emphasis), STFT spectral subtraction & VAD
│   ├── features/                 # 39-dim MFCC + Delta + Delta-Delta extraction & CMVN
│   ├── models/                   # Log-domain GMM-HMM init, Forward-Backward & Baum-Welch EM
│   ├── decision/                 # Utterance & dataset maximum-likelihood GMM-HMM decoding
│   └── evaluation/               # Metrics, confusion matrix & diagnostic visualization
├── .gitignore
├── LICENSE                       # MIT License
├── requirements.txt              # MATLAB R2024a toolboxes + optional Python utilities
└── README.md
```

---

## Requirements

- **MATLAB R2024a** (tested on Windows x64)
- **Audio Toolbox**
- **Signal Processing Toolbox**
- **Statistics and Machine Learning Toolbox**

See [`requirements.txt`](requirements.txt) for details and optional Python inspection packages.

---

## Quick Start

1. **Place the raw dataset** under `raw/0` .. `raw/9` (or `data/raw/0` .. `data/raw/9`). `config/project_config.m` resolves the path automatically.
2. **Verify configuration** in MATLAB R2024a:
   ```matlab
   addpath(genpath('config'));
   cfg = project_config();
   disp(cfg.paths);
   ```
3. **Run the end-to-end pipeline** in MATLAB R2024a:
   ```matlab
   addpath('scripts');
   results = run_pipeline();
   ```
   Or execute in batch mode from a terminal:
   ```powershell
   matlab -batch "addpath('scripts'); res = run_pipeline();"
   ```
   Pass `'ForceRecomputeSplits', true`, `'ForceRecomputeFeatures', true`, or `'ForceRetrain', true` to recompute any cached stage from scratch.

---

## Documentation

- **Engineering Docs (English):**
  - [Project Charter](docs/01_project_charter.md)
  - [Data Dictionary](docs/02_data_dictionary.md)
  - [Decision Log](docs/03_decision_log.md)
  - [Experiment Report](docs/04_experiment_report.md)
- **Persian Educational Handbook & Presentation Guides:**
  - [Persian Guide Overview & Index](docs/persian_guide/00_README_FA.md)
  - [Class Presentation Guide (Persian Markdown)](docs/persian_guide/07_presentation_guide_FA.md)

---

## Visual Results

### Unseen-Speaker Test Confusion Matrix (`92.63%` Accuracy, `N = 556`)

![Test Confusion Matrix](outputs/figures/confusion_matrix_test.png)

### Baum-Welch Log-Likelihood Convergence (`10 / 10` Digit Models)

![Baum-Welch Training Curves](outputs/figures/training_curves.png)

### Preprocessing & Feature Diagnostics (`SPK07` Spectral Subtraction + VAD + 39-dim MFCC)

![Feature Diagnostics](outputs/figures/feature_diagnostics.png)

### Validation Confusion Matrix (`83.82%` Accuracy, `N = 550`)

![Validation Confusion Matrix](outputs/figures/confusion_matrix_val.png)

---

## License

Released under the [MIT License](LICENSE).
