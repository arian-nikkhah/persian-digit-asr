"""
export_web_assets.py
--------------------
Exports the trained ASR.AI 10-digit Bakis GMM-HMM model, 11 real Persian digit
.wav samples (10 clean test_split digits + 1 noisy SPK07 val_split utterance),
and MATLAB R2024a ground-truth reference outputs for the Interactive Web Simulator.

All source files outside `Interactive Simulation/` are accessed strictly READ-ONLY.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
from scipy.io import wavfile

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_ROOT = SCRIPT_DIR.parent
REPO_ROOT = SIM_ROOT.parent

MODEL_MAT_PATH = REPO_ROOT / "models_saved" / "baseline_gmm_hmm.mat"
TEST_CSV_PATH = REPO_ROOT / "data" / "processed" / "test_split.csv"
VAL_CSV_PATH = REPO_ROOT / "data" / "processed" / "val_split.csv"

ASSETS_DIR = SIM_ROOT / "assets"
MODELS_OUT_DIR = ASSETS_DIR / "models"
SAMPLES_OUT_DIR = ASSETS_DIR / "samples"
REF_OUT_DIR = ASSETS_DIR / "reference"

MODEL_JSON_PATH = MODELS_OUT_DIR / "baseline_gmm_hmm.json"
MANIFEST_JSON_PATH = SAMPLES_OUT_DIR / "samples_manifest.json"
REF_JSON_PATH = REF_OUT_DIR / "matlab_reference.json"

MATLAB_EXE = Path(r"C:\Program Files\MATLAB\R2024a\bin\matlab.exe")

PERSIAN_WORDS = [
    "صفر",
    "یک",
    "دو",
    "سه",
    "چهار",
    "پنج",
    "شش",
    "هفت",
    "هشت",
    "نه",
]
PERSIAN_DIGITS = ["۰", "۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸", "۹"]

FLOAT_DECIMALS = 6


def round_scalar(val: Any, decimals: int = FLOAT_DECIMALS) -> Any:
    """Convert numpy/python scalar to strict JSON-safe value (-Inf/NaN -> None)."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    f = float(val)
    if not math.isfinite(f):
        return None
    r = round(f, decimals)
    if r == 0.0:
        return 0.0
    return r


def to_rounded_list(arr: Any, decimals: int = FLOAT_DECIMALS) -> Any:
    """Recursively convert numpy array or nested sequence to strict JSON-safe lists."""
    arr_np = np.asarray(arr)
    if arr_np.ndim == 0:
        return round_scalar(arr_np.item(), decimals)
    if arr_np.ndim == 1:
        return [round_scalar(x, decimals) for x in arr_np.tolist()]
    return [to_rounded_list(sub, decimals) for sub in arr_np]


def normalize_cfg_audio(raw_audio: dict[str, Any]) -> dict[str, Any]:
    specsub = raw_audio["specsub"]
    vad = raw_audio["vad"]
    return {
        "target_fs": int(raw_audio["target_fs"]),
        "mono": bool(raw_audio["mono"]),
        "remove_dc": bool(raw_audio["remove_dc"]),
        "preemphasis_coeff": round_scalar(raw_audio["preemphasis_coeff"]),
        "normalize_peak": bool(raw_audio["normalize_peak"]),
        "peak_eps": float(raw_audio["peak_eps"]),
        "specsub": {
            "enabled": bool(specsub["enabled"]),
            "frame_ms": int(specsub["frame_ms"]),
            "hop_ms": int(specsub["hop_ms"]),
            "nfft": int(specsub["nfft"]),
            "noise_quantile": round_scalar(specsub["noise_quantile"]),
            "oversub": round_scalar(specsub["oversub"]),
            "spectral_floor": round_scalar(specsub["spectral_floor"]),
            "fmin_hz": int(specsub["fmin_hz"]),
            "fmax_hz": int(specsub["fmax_hz"]),
        },
        "vad": {
            "enabled": bool(vad["enabled"]),
            "frame_ms": int(vad["frame_ms"]),
            "hop_ms": int(vad["hop_ms"]),
            "energy_thresh_db": round_scalar(vad["energy_thresh_db"]),
            "noise_percentile": round_scalar(vad["noise_percentile"]),
            "snr_margin_db": round_scalar(vad["snr_margin_db"]),
            "max_energy_thresh_db": round_scalar(vad["max_energy_thresh_db"]),
            "min_active_frames": int(vad["min_active_frames"]),
            "gap_bridge_frames": int(vad["gap_bridge_frames"]),
            "dominant_island_only": bool(vad["dominant_island_only"]),
            "zcr_thresh": round_scalar(vad["zcr_thresh"]),
            "unvoiced_energy_thresh_db": round_scalar(vad["unvoiced_energy_thresh_db"]),
            "zcr_max_extend_frames": int(vad["zcr_max_extend_frames"]),
            "hangover_frames": int(vad["hangover_frames"]),
            "min_speech_sec": round_scalar(vad["min_speech_sec"]),
        },
    }


def normalize_cfg_features(raw_feat: dict[str, Any]) -> dict[str, Any]:
    return {
        "frame_ms": int(raw_feat["frame_ms"]),
        "hop_ms": int(raw_feat["hop_ms"]),
        "window_type": str(raw_feat["window_type"]),
        "nfft": int(raw_feat["nfft"]),
        "num_mel_filters": int(raw_feat["num_mel_filters"]),
        "fmin_hz": int(raw_feat["fmin_hz"]),
        "fmax_hz": int(raw_feat["fmax_hz"]),
        "num_ceps": int(raw_feat["num_ceps"]),
        "log_energy_floor": float(raw_feat["log_energy_floor"]),
        "delta_window": int(raw_feat["delta_window"]),
        "feat_dim": int(raw_feat["feat_dim"]),
        "cmvn_enabled": bool(raw_feat["cmvn_enabled"]),
        "cmvn_var_norm": bool(raw_feat["cmvn_var_norm"]),
        "cmvn_eps": float(raw_feat["cmvn_eps"]),
    }


def normalize_cfg_hmm(raw_hmm: dict[str, Any]) -> dict[str, Any]:
    return {
        "numStates": int(raw_hmm["numStates"]),
        "numMix": int(raw_hmm["numMix"]),
        "numIter": int(raw_hmm["numIter"]),
        "tol": float(raw_hmm["tol"]),
        "varFloor": round_scalar(raw_hmm["varFloor"]),
        "minWeight": round_scalar(raw_hmm["minWeight"]),
        "transFloor": float(raw_hmm["transFloor"]),
        "selfTransInit": round_scalar(raw_hmm["selfTransInit"]),
        "allowSkip": bool(raw_hmm["allowSkip"]),
        "initViterbiIters": int(raw_hmm["initViterbiIters"]),
    }


def export_model_json() -> dict[str, Any]:
    """Export baseline_gmm_hmm.mat to compact, strict JSON."""
    print(f"[1/4] Reading trained model from {MODEL_MAT_PATH} ...")
    mat = sio.loadmat(str(MODEL_MAT_PATH), simplify_cells=True)
    cfg = mat["cfg"]
    raw_models = mat["models"]

    assert len(raw_models) == 10, f"Expected 10 digit models, got {len(raw_models)}"

    exported_models = []
    for idx, m in enumerate(raw_models):
        digit = int(m["digit"])
        assert digit == idx, f"Expected digit {idx}, got {digit}"
        num_states = int(m["numStates"])
        num_mix = int(m["numMix"])
        feat_dim = int(m["featDim"])
        assert (num_states, num_mix, feat_dim) == (7, 8, 39), (
            f"Unexpected HMM dimensions: {(num_states, num_mix, feat_dim)}"
        )

        gmm_list = []
        for s_idx, g in enumerate(m["gmm"]):
            weights = np.asarray(g["weights"], dtype=np.float64).reshape(num_mix)
            log_weights = np.asarray(g["logWeights"], dtype=np.float64).reshape(num_mix)
            means = np.asarray(g["means"], dtype=np.float64).reshape(feat_dim, num_mix)
            vars_ = np.asarray(g["vars"], dtype=np.float64).reshape(feat_dim, num_mix)
            assert np.all(np.isfinite(weights)) and np.all(np.isfinite(log_weights))
            assert np.all(np.isfinite(means)) and np.all(np.isfinite(vars_))
            assert np.all(vars_ > 0.0), f"Non-positive variance in digit {digit} state {s_idx}"
            gmm_list.append(
                {
                    "weights": to_rounded_list(weights),
                    "logWeights": to_rounded_list(log_weights),
                    "means": to_rounded_list(means),
                    "vars": to_rounded_list(vars_),
                }
            )

        pi_arr = np.asarray(m["pi"], dtype=np.float64).reshape(num_states)
        log_pi_arr = np.asarray(m["logPi"], dtype=np.float64).reshape(num_states)
        a_arr = np.asarray(m["A"], dtype=np.float64).reshape(num_states, num_states)
        log_a_arr = np.asarray(m["logA"], dtype=np.float64).reshape(num_states, num_states)
        ll_hist = np.asarray(m["logLikHistory"], dtype=np.float64).ravel()

        exported_models.append(
            {
                "digit": digit,
                "label": str(m["label"]),
                "persianLabel": PERSIAN_WORDS[digit],
                "persianDigit": PERSIAN_DIGITS[digit],
                "numStates": num_states,
                "numMix": num_mix,
                "featDim": feat_dim,
                "pi": to_rounded_list(pi_arr),
                "logPi": to_rounded_list(log_pi_arr),
                "A": to_rounded_list(a_arr),
                "logA": to_rounded_list(log_a_arr),
                "gmm": gmm_list,
                "varFloor": round_scalar(m["varFloor"]),
                "minWeight": round_scalar(m["minWeight"]),
                "converged": bool(m["converged"]),
                "logLikHistory": to_rounded_list(ll_hist),
            }
        )

    payload = {
        "schemaVersion": "1.0.0",
        "modelType": "bakis_gmm_hmm",
        "numClasses": 10,
        "classes": list(range(10)),
        "persianLabels": PERSIAN_WORDS,
        "persianDigits": PERSIAN_DIGITS,
        "negInfEncoding": "null",
        "floatPrecisionDecimals": FLOAT_DECIMALS,
        "config": {
            "audio": normalize_cfg_audio(cfg["audio"]),
            "features": normalize_cfg_features(cfg["features"]),
            "hmm": normalize_cfg_hmm(cfg["hmm"]),
        },
        "models": exported_models,
    }

    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    size_kb = MODEL_JSON_PATH.stat().st_size / 1024.0
    print(f"      Wrote {MODEL_JSON_PATH} ({size_kb:.1f} KB)")
    return payload


def run_matlab_selection_and_reference() -> dict[str, Any]:
    """
    Use MATLAB R2024a to:
      1. Select 10 clean, high-confidence unseen test_split utterances (digits 0..9)
         and 1 genuinely noisy SPK07 val_split utterance recognized after specsub+VAD.
      2. Copy those 11 real .wav files into assets/samples/.
      3. Run the exact real MATLAB pipeline on the copied 11 .wav files and return
         ground-truth reference outputs (including feature matrices for rounding parity check).
    """
    SAMPLES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_OUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="asr_sim_export_") as tmpdir:
        tmp_path = Path(tmpdir)
        m_script = tmp_path / "select_and_eval_samples.m"
        out_json = tmp_path / "matlab_raw_ref.json"
        out_feats = tmp_path / "matlab_ref_feats.mat"

        matlab_code = f"""
function select_and_eval_samples()
    repoRoot = '{str(REPO_ROOT).replace("'", "''")}';
    samplesDir = '{str(SAMPLES_OUT_DIR).replace("'", "''")}';
    outJsonPath = '{str(out_json).replace("'", "''")}';
    outFeatsPath = '{str(out_feats).replace("'", "''")}';

    addpath(genpath(fullfile(repoRoot, 'config')));
    addpath(genpath(fullfile(repoRoot, 'src')));

    cfg = project_config();
    S = load(fullfile(cfg.paths.models_saved, 'baseline_gmm_hmm.mat'));
    models = S.models;

    % Config variant without spectral subtraction (for selecting an illustrative noisy SPK07 clip)
    cfgNoSS = cfg;
    cfgNoSS.audio.specsub.enabled = false;

    testTbl = readtable(fullfile(cfg.paths.processed_data, 'test_split.csv'), 'TextType', 'string');
    valTbl  = readtable(fullfile(cfg.paths.processed_data, 'val_split.csv'), 'TextType', 'string');

    % ---- 1. Select 10 clear, correctly classified unseen test_split utterances (0..9) ----
    % Prefer diverse speakers, non-clipped, duration 1.1..2.2s, no VAD fallback, clean SNR, strong margin.
    preferredSpks = ["SPK01", "SPK02", "SPK16", "SPK12"];
    selected = struct('id', {{}}, 'filename', {{}}, 'sourceRelPath', {{}}, ...
                      'trueDigit', {{}}, 'speakerType', {{}}, 'speakerId', {{}});

    for d = 0:9
        rows = testTbl(testTbl.digit_label == d & testTbl.is_clipped == 0 & ...
                       testTbl.is_near_silent == 0 & testTbl.has_nonfinite == 0 & ...
                       testTbl.duration_sec >= 1.05 & testTbl.duration_sec <= 2.35, :);
        if height(rows) == 0
            rows = testTbl(testTbl.digit_label == d & testTbl.is_near_silent == 0, :);
        end

        % Rotate preferred speaker across digits so samples feel varied and natural
        prefSpk = preferredSpks(mod(d, numel(preferredSpks)) + 1);
        % Evaluate up to 25 evenly spaced candidates for this digit
        nCand = min(25, height(rows));
        idxPref = find(rows.speaker_id == prefSpk);
        idxOther = find(rows.speaker_id ~= prefSpk);
        pickIdx = [idxPref(1:min(12, numel(idxPref))); idxOther(1:min(13, numel(idxOther)))];
        pickIdx = unique(pickIdx, 'stable');
        if numel(pickIdx) > nCand
            pickIdx = pickIdx(1:nCand);
        end

        bestScore = -Inf;
        bestRowIdx = -1;

        for k = 1:numel(pickIdx)
            r = rows(pickIdx(k), :);
            fp = fullfile(repoRoot, char(r.file_path));
            [x_proc, fs, prep_info] = preprocess_utterance(fp, cfg);
            if prep_info.vad_info.used_fallback
                continue;
            end
            [feat, feat_info] = extract_mfcc_features(x_proc, fs, cfg);
            [predDigit, ~, conf, ~] = classify_utterance(models, feat);
            if predDigit ~= d
                continue;
            end
            % Require visible silence trimming (at least 0.25s trimmed) and reasonable T (28..85 frames)
            trimmedRemoved = prep_info.vad_info.orig_duration_sec - prep_info.vad_info.trimmed_duration_sec;
            snrDb = prep_info.specsub_info.est_snr_db;
            if ~isfinite(snrDb), snrDb = 15; end
            spkBonus = 0;
            if r.speaker_id == prefSpk, spkBonus = 85; end
            durPenalty = abs(double(r.duration_sec) - 1.55) * 20;
            framePenalty = 0;
            if feat_info.num_frames < 25 || feat_info.num_frames > 90
                framePenalty = 50;
            end
            trimBonus = min(trimmedRemoved, 0.8) * 30;
            candScore = min(conf, 250) + min(snrDb, 35) * 1.5 + spkBonus + trimBonus - durPenalty - framePenalty;
            if candScore > bestScore
                bestScore = candScore;
                bestRowIdx = pickIdx(k);
            end
        end

        if bestRowIdx < 0
            error('Could not find valid test_split sample for digit %d', d);
        end
        bestRow = rows(bestRowIdx, :);
        idxSel = numel(selected) + 1;
        selected(idxSel).id = sprintf('sample_%d', d);
        selected(idxSel).filename = sprintf('sample_%d.wav', d);
        selected(idxSel).sourceRelPath = char(bestRow.file_path);
        selected(idxSel).trueDigit = d;
        selected(idxSel).speakerType = 'clean';
        selected(idxSel).speakerId = char(bestRow.speaker_id);
        fprintf('Selected digit %d -> %s (%s, %.2fs)\\n', d, char(bestRow.file_path), char(bestRow.speaker_id), double(bestRow.duration_sec));
    end

    % ---- 2. Select 1 genuinely noisy SPK07 val_split utterance rescued/improved by specsub+VAD ----
    spk07 = valTbl(valTbl.speaker_id == "SPK07" & valTbl.is_clipped == 0 & ...
                   valTbl.is_near_silent == 0 & valTbl.has_nonfinite == 0 & ...
                   valTbl.duration_sec >= 1.0 & valTbl.duration_sec <= 2.6, :);

    bestNoisyScore = -Inf;
    bestNoisyRowIdx = -1;
    for k = 1:height(spk07)
        r = spk07(k, :);
        d = double(r.digit_label);
        fp = fullfile(repoRoot, char(r.file_path));

        [x_proc, fs, prep_info] = preprocess_utterance(fp, cfg);
        if prep_info.vad_info.used_fallback
            continue;
        end
        [feat, feat_info] = extract_mfcc_features(x_proc, fs, cfg);
        [predDigit, ~, conf, ~] = classify_utterance(models, feat);
        if predDigit ~= d || conf < 15
            continue;
        end
        if feat_info.num_frames < 22 || feat_info.num_frames > 95
            continue;
        end

        % Compare against specsub disabled so users see a real dramatic denoising effect!
        [x_noss, fs_noss, ~] = preprocess_utterance(fp, cfgNoSS);
        [feat_noss, ~] = extract_mfcc_features(x_noss, fs_noss, cfgNoSS);
        [predNoSS, ~, confNoSS, ~] = classify_utterance(models, feat_noss);

        snrDb = prep_info.specsub_info.est_snr_db;
        if ~isfinite(snrDb), snrDb = 20; end
        trimmedRemoved = prep_info.vad_info.orig_duration_sec - prep_info.vad_info.trimmed_duration_sec;

        % Strong bonus if specsub rescues a misclassification (predNoSS ~= d), plus lower SNR (more visible noise)
        rescueBonus = 0;
        if predNoSS ~= d
            rescueBonus = 150;
        end
        marginGain = max(0, conf - confNoSS);
        noiseVisBonus = max(0, 22 - snrDb) * 6;
        trimBonus = min(trimmedRemoved, 1.0) * 20;
        durPenalty = abs(double(r.duration_sec) - 1.7) * 15;

        scoreNoisy = rescueBonus + min(marginGain, 80) + noiseVisBonus + min(conf, 120) * 0.6 + trimBonus - durPenalty;
        if scoreNoisy > bestNoisyScore
            bestNoisyScore = scoreNoisy;
            bestNoisyRowIdx = k;
        end
    end

    if bestNoisyRowIdx < 0
        error('Could not find valid noisy SPK07 val_split sample');
    end
    noisyRow = spk07(bestNoisyRowIdx, :);
    idxSel = numel(selected) + 1;
    selected(idxSel).id = 'sample_noisy_spk07';
    selected(idxSel).filename = 'sample_noisy_spk07.wav';
    selected(idxSel).sourceRelPath = char(noisyRow.file_path);
    selected(idxSel).trueDigit = double(noisyRow.digit_label);
    selected(idxSel).speakerType = 'noisy';
    selected(idxSel).speakerId = char(noisyRow.speaker_id);
    fprintf('Selected noisy SPK07 (digit %d) -> %s (%.2fs)\\n', ...
            double(noisyRow.digit_label), char(noisyRow.file_path), double(noisyRow.duration_sec));

    % ---- 3. Copy exact .wav files to assets/samples/ and run exact MATLAB reference pipeline ----
    results = cell(1, numel(selected));
    refFeatures = cell(1, numel(selected));

    for i = 1:numel(selected)
        srcPath = fullfile(repoRoot, selected(i).sourceRelPath);
        dstPath = fullfile(samplesDir, selected(i).filename);
        copyfile(srcPath, dstPath);

        ainfo = audioinfo(dstPath);
        [x_proc, fs, prep_info] = preprocess_utterance(dstPath, cfg);
        [feat, feat_info] = extract_mfcc_features(x_proc, fs, cfg);
        [predDigit, scores, confidence, dec_info] = classify_utterance(models, feat);

        [x_noss, fs_noss, ~] = preprocess_utterance(dstPath, cfgNoSS);
        [feat_noss, ~] = extract_mfcc_features(x_noss, fs_noss, cfgNoSS);
        [predNoSS, ~, confNoSS, ~] = classify_utterance(models, feat_noss);

        refFeatures{{i}} = feat;

        rec = struct();
        rec.id = selected(i).id;
        rec.filename = selected(i).filename;
        rec.trueDigit = selected(i).trueDigit;
        rec.speakerType = selected(i).speakerType;
        rec.sampleRate = double(ainfo.SampleRate);
        rec.channels = double(ainfo.NumChannels);
        rec.bitsPerSample = double(ainfo.BitsPerSample);
        rec.origSamples = double(prep_info.vad_info.orig_samples);
        rec.origDurationSec = double(prep_info.vad_info.orig_duration_sec);
        rec.specsubEstSnrDb = double(prep_info.specsub_info.est_snr_db);
        rec.specsubNoiseFrames = double(prep_info.specsub_info.noise_frames_used);
        rec.specsubTotalFrames = double(prep_info.specsub_info.num_frames);

        vadRec = struct();
        vadRec.startSample = double(prep_info.vad_info.start_sample);
        vadRec.endSample = double(prep_info.vad_info.end_sample);
        vadRec.startSampleZeroBased = double(prep_info.vad_info.start_sample) - 1;
        vadRec.endSampleExclusive = double(prep_info.vad_info.end_sample);
        vadRec.startFrame = double(prep_info.vad_info.start_frame);
        vadRec.endFrame = double(prep_info.vad_info.end_frame);
        vadRec.numFrames = double(prep_info.vad_info.num_frames);
        vadRec.trimmedSamples = double(prep_info.vad_info.trimmed_samples);
        vadRec.trimmedDurationSec = double(prep_info.vad_info.trimmed_duration_sec);
        vadRec.usedFallback = logical(prep_info.vad_info.used_fallback);
        rec.vad = vadRec;

        rec.featureFramesT = double(feat_info.num_frames);
        rec.featureDim = double(feat_info.feat_dim);
        rec.predictedDigit = double(predDigit);
        rec.correct = logical(predDigit == selected(i).trueDigit);
        rec.scores = double(scores(:))';
        rec.avgScores = double(dec_info.avgScores(:))';
        rec.posteriorProbs = double(dec_info.posteriorProbs(:))';
        rec.confidenceMargin = double(confidence);
        rec.normMargin = double(dec_info.normMargin);

        nossRec = struct();
        nossRec.predictedDigit = double(predNoSS);
        nossRec.correct = logical(predNoSS == selected(i).trueDigit);
        nossRec.confidenceMargin = double(confNoSS);
        rec.withoutSpecsub = nossRec;

        results{{i}} = rec;
    end

    outObj = struct('samples', {{results}});
    jsonStr = jsonencode(outObj);
    fid = fopen(outJsonPath, 'w', 'n', 'UTF-8');
    fwrite(fid, jsonStr, 'char');
    fclose(fid);

    save(outFeatsPath, 'refFeatures', '-v7');
    fprintf('MATLAB export complete: %d samples processed.\\n', numel(selected));
end
"""
        m_script.write_text(matlab_code, encoding="utf-8")

        print("[2/4] Running MATLAB R2024a sample selection & ground-truth reference pipeline ...")
        cmd = [
            str(MATLAB_EXE),
            "-batch",
            f"run('{str(m_script).replace(chr(39), chr(39)*2)}')",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"MATLAB exited with code {proc.returncode}")

        raw_ref = json.loads(out_json.read_text(encoding="utf-8"))
        feats_mat = sio.loadmat(str(out_feats), simplify_cells=True)
        ref_features = feats_mat["refFeatures"]
        return {"raw_ref": raw_ref, "ref_features": ref_features}


def write_manifest_and_reference(raw_ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Format and write samples_manifest.json and matlab_reference.json."""
    print("[3/4] Writing samples_manifest.json and matlab_reference.json ...")
    raw_samples = raw_ref["samples"]
    assert len(raw_samples) == 11, f"Expected 11 samples, got {len(raw_samples)}"

    manifest_items = []
    ref_items = []

    for rec in raw_samples:
        d = int(rec["trueDigit"])
        p_word = PERSIAN_WORDS[d]
        p_digit = PERSIAN_DIGITS[d]
        stype = str(rec["speakerType"])
        badge = "نمونه پرنویز" if stype == "noisy" else "نمونه تمیز"
        display_title = f"{p_digit} — {p_word} ({badge})"

        manifest_items.append(
            {
                "id": str(rec["id"]),
                "filename": str(rec["filename"]),
                "path": f"assets/samples/{rec['filename']}",
                "trueDigit": d,
                "label": f"{['Sefr','Yek','Do','Se','Chahar','Panj','Shesh','Haft','Hasht','Noh'][d]} ({d})",
                "persianWord": p_word,
                "persianDigit": p_digit,
                "speakerType": stype,
                "durationSec": round_scalar(rec["origDurationSec"], 4),
                "numSamples": int(rec["origSamples"]),
                "sampleRate": int(rec["sampleRate"]),
                "channels": int(rec["channels"]),
                "estSnrDb": round_scalar(rec["specsubEstSnrDb"], 2),
                "displayTitle": display_title,
            }
        )

        ref_items.append(
            {
                "id": str(rec["id"]),
                "filename": str(rec["filename"]),
                "trueDigit": d,
                "persianWord": p_word,
                "persianDigit": p_digit,
                "speakerType": stype,
                "predictedDigit": int(rec["predictedDigit"]),
                "correct": bool(rec["correct"]),
                "scores": [round_scalar(x, 6) for x in rec["scores"]],
                "avgScores": [round_scalar(x, 6) for x in rec["avgScores"]],
                "posteriorProbs": [round_scalar(x, 6) for x in rec["posteriorProbs"]],
                "confidenceMargin": round_scalar(rec["confidenceMargin"], 6),
                "normMargin": round_scalar(rec["normMargin"], 6),
                "origSamples": int(rec["origSamples"]),
                "origDurationSec": round_scalar(rec["origDurationSec"], 6),
                "specsubEstSnrDb": round_scalar(rec["specsubEstSnrDb"], 4),
                "vad": {
                    "startSample": int(rec["vad"]["startSample"]),
                    "endSample": int(rec["vad"]["endSample"]),
                    "startSampleZeroBased": int(rec["vad"]["startSampleZeroBased"]),
                    "endSampleExclusive": int(rec["vad"]["endSampleExclusive"]),
                    "startFrame": int(rec["vad"]["startFrame"]),
                    "endFrame": int(rec["vad"]["endFrame"]),
                    "numFrames": int(rec["vad"]["numFrames"]),
                    "trimmedSamples": int(rec["vad"]["trimmedSamples"]),
                    "trimmedDurationSec": round_scalar(rec["vad"]["trimmedDurationSec"], 6),
                    "usedFallback": bool(rec["vad"]["usedFallback"]),
                },
                "featureFramesT": int(rec["featureFramesT"]),
                "featureDim": int(rec["featureDim"]),
                "withoutSpecsub": {
                    "predictedDigit": int(rec["withoutSpecsub"]["predictedDigit"]),
                    "correct": bool(rec["withoutSpecsub"]["correct"]),
                    "confidenceMargin": round_scalar(rec["withoutSpecsub"]["confidenceMargin"], 6),
                },
            }
        )

    manifest_payload = {
        "schemaVersion": "1.0.0",
        "sampleRate": 16000,
        "count": len(manifest_items),
        "samples": manifest_items,
    }
    ref_payload = {
        "schemaVersion": "1.0.0",
        "sourceEngine": "MATLAB R2024a",
        "modelFile": "assets/models/baseline_gmm_hmm.json",
        "count": len(ref_items),
        "correctCount": sum(1 for r in ref_items if r["correct"]),
        "samples": ref_items,
    }

    with open(MANIFEST_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    with open(REF_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(ref_payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"      Wrote {MANIFEST_JSON_PATH} ({MANIFEST_JSON_PATH.stat().st_size / 1024.0:.1f} KB)")
    print(f"      Wrote {REF_JSON_PATH} ({REF_JSON_PATH.stat().st_size / 1024.0:.1f} KB)")
    return manifest_payload, ref_payload


def _logsumexp_1d(arr: np.ndarray) -> float:
    m = np.max(arr)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(arr - m))))


def score_json_model_on_features(model_dict: dict[str, Any], feat: np.ndarray) -> float:
    """Exact log-domain forward algorithm using the exported JSON model (for rounding parity verification)."""
    S = model_dict["numStates"]
    D = model_dict["featDim"]
    T = feat.shape[1]

    log_pi = np.array([-np.inf if v is None else float(v) for v in model_dict["logPi"]], dtype=np.float64)
    log_a = np.array(
        [[-np.inf if v is None else float(v) for v in row] for row in model_dict["logA"]],
        dtype=np.float64,
    )

    log_b = np.empty((S, T), dtype=np.float64)
    const_d = D * np.log(2.0 * np.pi)
    for s in range(S):
        g = model_dict["gmm"][s]
        log_w = np.array(g["logWeights"], dtype=np.float64)  # (K,)
        means = np.array(g["means"], dtype=np.float64)       # (D, K)
        vars_ = np.array(g["vars"], dtype=np.float64)        # (D, K)
        inv_vars = 1.0 / vars_
        log_det = np.sum(np.log(vars_), axis=0)              # (K,)
        # Compute (K, T) component log-likelihoods
        # diff: (D, K, T)
        diff = feat[:, None, :] - means[:, :, None]
        maha = np.sum((diff * diff) * inv_vars[:, :, None], axis=0)  # (K, T)
        comp = log_w[:, None] - 0.5 * (const_d + log_det[:, None] + maha)
        m = np.max(comp, axis=0)
        log_b[s, :] = m + np.log(np.sum(np.exp(comp - m[None, :]), axis=0))

    alpha = log_pi + log_b[:, 0]
    for t in range(1, T):
        next_alpha = np.full(S, -np.inf, dtype=np.float64)
        for j in range(S):
            next_alpha[j] = _logsumexp_1d(alpha + log_a[:, j]) + log_b[j, t]
        alpha = next_alpha
    return _logsumexp_1d(alpha)


def verify_exports(ref_features: list[np.ndarray]) -> None:
    """Verify strict JSON validity, WAV readability, and 6-decimal rounding parity vs MATLAB."""
    print("[4/4] Verifying JSON validity, WAV files, and rounding parity vs MATLAB ...")
    model_json = json.loads(MODEL_JSON_PATH.read_text(encoding="utf-8"))
    manifest_json = json.loads(MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    ref_json = json.loads(REF_JSON_PATH.read_text(encoding="utf-8"))

    assert len(model_json["models"]) == 10
    assert len(manifest_json["samples"]) == 11
    assert len(ref_json["samples"]) == 11
    assert ref_json["correctCount"] == 11, (
        f"Expected 11/11 correct MATLAB predictions, got {ref_json['correctCount']}/11"
    )

    max_ll_diff = 0.0
    for i, (m_item, r_item) in enumerate(zip(manifest_json["samples"], ref_json["samples"])):
        wav_path = SAMPLES_OUT_DIR / m_item["filename"]
        assert wav_path.exists(), f"Missing WAV: {wav_path}"
        sr, data = wavfile.read(str(wav_path))
        assert sr == 16000, f"{m_item['filename']}: expected 16000 Hz, got {sr}"
        assert data.shape[0] == m_item["numSamples"], f"Sample count mismatch on {m_item['filename']}"

        feat = np.asarray(ref_features[i], dtype=np.float64)
        assert feat.shape == (39, r_item["featureFramesT"])
        py_scores = [score_json_model_on_features(m, feat) for m in model_json["models"]]
        py_pred = int(np.argmax(py_scores))
        assert py_pred == r_item["predictedDigit"], (
            f"Rounding changed prediction on {m_item['filename']}: MATLAB={r_item['predictedDigit']} vs JSON={py_pred}"
        )
        diff = float(np.max(np.abs(np.array(py_scores) - np.array(r_item["scores"]))))
        max_ll_diff = max(max_ll_diff, diff)

    print(f"      All 3 JSON files valid, 11/11 WAV files verified (16 kHz PCM).")
    print(f"      11/11 MATLAB predictions == trueDigit AND 11/11 JSON-model predictions match MATLAB!")
    print(f"      Max |logLik_JSON - logLik_MATLAB| across all 110 scores: {max_ll_diff:.6f}")


def main() -> None:
    export_model_json()
    matlab_out = run_matlab_selection_and_reference()
    write_manifest_and_reference(matlab_out["raw_ref"])
    verify_exports(matlab_out["ref_features"])
    print("\nSUCCESS: All web simulator model, sample, and MATLAB reference assets exported & verified.")


if __name__ == "__main__":
    main()
