# Interactive Persian Digit ASR Simulator (GMM-HMM)

A lightweight, zero-dependency **60 FPS HTML5 Canvas** web application for interactively exploring how an isolated Persian spoken digit (`0`–`9`) passes through real DSP filtering, endpointing, MFCC feature extraction, and left-to-right **Bakis GMM-HMM** decoding in the browser.

> **Live Online Demo (GitHub Pages):** [https://arian-nikkhah.github.io/persian-digit-asr/](https://arian-nikkhah.github.io/persian-digit-asr/)  
> Supports live **Persian (`FA` / RTL)** and **English (`EN` / LTR)** language switching across all UI controls, formulas, and 60 FPS canvases.

---

## Quick Start (Local)

### Windows (One-Click)
Double-click `start_simulator.bat` to start the local static HTTP server and automatically open the simulator in your browser:

```text
start_simulator.bat
```

### Command Line (Windows / macOS / Linux)
```bash
python run_simulator.py
```

Optional CLI flags:
- `--port 8765` — Specify a preferred port (automatically selects the next free port if busy).
- `--no-browser` — Start the HTTP server without auto-launching a browser tab.

---

## Five Interactive Pipeline Stages

1. **Audio Input & Standardization:** Choose from 11 real dataset utterances (`0`–`9` plus a noisy `SPK07` sample), upload a `.wav`/`.mp3` file (drag & drop supported), or record directly via microphone; stereo is downmixed to mono at `16,000 Hz` with DC-offset removal and peak normalization.
2. **Pre-Emphasis & Spectral Subtraction:** Inspect the live analytic pre-emphasis frequency response $|H(e^{j\omega})|$ as you adjust `α`, and compare before/after STFT power spectra alongside the estimated noise floor while tuning oversubtraction and spectral floor sliders.
3. **Voice Activity Detection (VAD):** Visualize the short-time energy envelope (dB), adaptive threshold, zero-crossing rate (ZCR) unvoiced-consonant markers, and sliding dominant-island speech bracket in real time.
4. **Mel Filterbank & 39-Dim MFCCs:** Scrub a 25 ms Hamming window across the trimmed waveform at 60 FPS to see the 26 triangular Mel filters (`120–7200 Hz`) activate on the live FFT spectrum above the normalized `39 × T` (`MFCC + Δ + ΔΔ`, CMVN) heatmap.
5. **7-State Bakis GMM-HMM & Digit Classification:** Watch the active Viterbi state trajectory animate across the left-to-right 7-state HMM (`S1`–`S7`), inspect each state's 8-component diagonal Gaussian mixture (`K = 8`), and follow the live 10-digit log-likelihood race (`0`–`9`).

---

## Requirements & Parity

- **Browser:** Any modern browser (Chrome, Edge, or Firefox) — all DSP and GMM-HMM inference run 100% client-side in pure ES modules with zero build tools or external CDNs.
- **Local Server (Optional):** Python 3 (`run_simulator.py`).
- **MATLAB Parity:** Uses the exact trained weights exported from `models_saved/baseline_gmm_hmm.mat` (`assets/models/baseline_gmm_hmm.json`), verified at `11/11` prediction and VAD-bound parity against MATLAB R2024a (`max |ΔlogLik| = 0.000289`).
