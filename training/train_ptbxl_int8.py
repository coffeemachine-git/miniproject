"""
PTB-XL Clinical ECG -> Firmware-Matched Causal 250 Hz DSP -> PyTorch QAT INT8 Autoencoder Trainer

Trains the exact 6-layer INT8 DNN Autoencoder deployed on the ESP32-S3:
  300 -> 300 (ReLU) -> 128 (ReLU) -> 32 (ReLU) -> 32 (ReLU) -> 128 (ReLU) -> 300 (Sigmoid)

Key engineering alignments with firmware/esp32s3_ecg_detector/:
  1. Official PTB-XL patient-disjoint folds:
       - Folds 1..8 : Pure Normal (NORM) training set (RR >= 118 samples @ 250 Hz, <= 127 BPM)
       - Fold 9     : Validation & real-INT8 ROC/Youden-J threshold calibration (Normal vs Abnormal)
       - Fold 10    : Untouched held-out clinical test evaluation (overall + per-superclass)
  2. Bit-matched causal 250 Hz IIR biquad DSP (dsp_pipeline.cpp):
       - Downsample 500 Hz -> 250 Hz via resample_poly(1, 2)
       - Causal lfilter: 50 Hz Notch (Q=12) -> 0.5 Hz HPF -> 40 Hz LPF
       - Firmware-matched Pan-Tompkins R-peak detector + 300-point linear R-R normalization [0, 1]
  3. Two-stage PyTorch training: FP32 AdamW -> Symmetric Per-Layer INT8 QAT (STE)
  4. True INT8 inference calibration & optional zero-shot MIT-BIH DS2 cross-dataset evaluation
  5. Direct drop-in export:
       - model_weights.h   (for firmware/esp32s3_ecg_detector/src/detector/model_weights.h)
       - model_weights.json (for testbench/model_weights.json)
       - training_report.json (curves, ROC, histograms, sample beat overlays)
       - Optional 250 Hz mV .csv strips from unseen Fold 10 patients for Phone BLE injection testing
"""

import argparse
import ast
import base64
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import lfilter, resample_poly
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset


FS = 250.0
SEG_LEN = 300
REFRACTORY_SAMPLES = 60  # 240 ms @ 250 Hz
MWI_LEN = 30             # 120 ms @ 250 Hz

# Rhythm / conduction codes that disqualify a record from being "Pure Normal"
ABNORMAL_RHYTHM_CODES = {
    "AFIB", "AFLT", "PVC", "BIGU", "TRIGU", "SVTAC", "SBRAD", "STACH",
    "PACE", "PSVT", "SARRH", "SVARR", "LBBB", "RBBB", "CLBBB", "CRBBB",
}

# De Chazal / AAMI untouched test split for zero-shot cross-dataset validation
MITBIH_DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]
MITBIH_ABNORMAL_SYMS = {"V", "A", "a", "J", "S", "E", "F", "L", "R", "/"}


# ============================================================================
# 1. Firmware-Matched Causal 250 Hz DSP & Pan-Tompkins R-Peak Segmenter
# ============================================================================
def _biquad_notch(fs=250.0, f0=50.0, q=12.0):
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([1.0 / a0, (-2.0 * cosw) / a0, 1.0 / a0], dtype=np.float64)
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_hpf(fs=250.0, fc=0.5, q=0.70710678):
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cosw) / (2.0 * a0), -(1.0 + cosw) / a0, (1.0 + cosw) / (2.0 * a0)], dtype=np.float64)
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


def _biquad_lpf(fs=250.0, fc=40.0, q=0.70710678):
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - cosw) / (2.0 * a0), (1.0 - cosw) / a0, (1.0 - cosw) / (2.0 * a0)], dtype=np.float64)
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0], dtype=np.float64)
    return b, a


_B_NOTCH, _A_NOTCH = _biquad_notch(FS, 50.0, 12.0)
_B_HPF05, _A_HPF05 = _biquad_hpf(FS, 0.5)
_B_LPF40, _A_LPF40 = _biquad_lpf(FS, 40.0)
_B_QRSH, _A_QRSH = _biquad_hpf(FS, 5.0)
_B_QRSL, _A_QRSL = _biquad_lpf(FS, 18.0)
_MWI_KERNEL = np.ones(MWI_LEN, dtype=np.float64) / float(MWI_LEN)


def firmware_dsp_filter(sig_250hz: np.ndarray) -> np.ndarray:
    """Exact causal DF-II biquad chain matching dsp_pipeline.cpp."""
    x = np.asarray(sig_250hz, dtype=np.float64)
    x = lfilter(_B_NOTCH, _A_NOTCH, x)
    x = lfilter(_B_HPF05, _A_HPF05, x)
    x = lfilter(_B_LPF40, _A_LPF40, x)
    return x


def detect_r_peaks_pan_tompkins(filt_mv: np.ndarray) -> list[int]:
    """Firmware-matched Pan-Tompkins adaptive detector + 34-sample backward refinement."""
    qrs = lfilter(_B_QRSL, _A_QRSL, lfilter(_B_QRSH, _A_QRSH, filt_mv))
    deriv = np.empty_like(qrs)
    deriv[0] = qrs[0]
    deriv[1:] = np.diff(qrs)
    sq = deriv * deriv
    mwi = lfilter(_MWI_KERNEL, [1.0], sq)

    mwi_list = mwi.tolist()
    filt_list = filt_mv.tolist()
    n = len(mwi_list)

    spki = 0.08
    npki = 0.005
    in_peak = False
    peak_val = 0.0
    peak_idx = 0
    last_r = -1000
    r_peaks = []

    for idx in range(n):
        m = mwi_list[idx]
        thresh = npki + 0.22 * (spki - npki)
        peak_passed = in_peak and (m < peak_val * 0.65 or (idx - peak_idx) >= 14)

        if m > thresh and not peak_passed and (idx - last_r) > REFRACTORY_SAMPLES:
            if not in_peak:
                in_peak = True
                peak_val = m
                peak_idx = idx
            elif m > peak_val:
                peak_val = m
                peak_idx = idx
        elif in_peak:
            in_peak = False
            spki = 0.125 * peak_val + 0.875 * spki

            best_idx = peak_idx
            best_amp = -1e9
            start_back = max(0, max(last_r + 1, peak_idx - 34))
            for k in range(peak_idx, start_back - 1, -1):
                v = filt_list[k]
                if v > best_amp:
                    best_amp = v
                    best_idx = k

            if (best_idx - last_r) >= REFRACTORY_SAMPLES:
                r_peaks.append(best_idx)
                last_r = best_idx
        else:
            npki = 0.125 * m + 0.875 * npki
            spki = max(npki * 2.2, spki * 0.9992)

    return r_peaks


def extract_rr_segments(
    filt_mv: np.ndarray,
    r_peaks: list[int],
    min_rr: int = 50,
    max_rr: int = 625,
    skip_warmup_samples: int = 250,
) -> list[np.ndarray]:
    """Extract normalized 300-point R-to-R segments matching dsp_pipeline::extractSegment()."""
    segs = []
    if len(r_peaks) < 2:
        return segs

    xp_out = np.linspace(0.0, 1.0, SEG_LEN)
    for i in range(len(r_peaks) - 1):
        s0, s1 = r_peaks[i], r_peaks[i + 1]
        if s0 < skip_warmup_samples:
            continue
        rr = s1 - s0
        if rr < min_rr or rr > max_rr:
            continue

        raw_seg = filt_mv[s0 : s1 + 1]
        lo = float(np.min(raw_seg))
        hi = float(np.max(raw_seg))
        span = hi - lo
        max_abs = max(abs(lo), abs(hi))
        # Beat-level SQA filter: skip flat/disconnected leads and extreme spikes
        if span < 0.15 or max_abs > 4.0:
            continue

        xp_in = np.linspace(0.0, 1.0, len(raw_seg))
        seg300 = np.interp(xp_out, xp_in, raw_seg)
        s_lo, s_hi = float(np.min(seg300)), float(np.max(seg300))
        s_span = max(1e-5, s_hi - s_lo)
        seg300 = ((seg300 - s_lo) / s_span).astype(np.float32)
        segs.append(seg300)

    return segs


# ============================================================================
# 2. PTB-XL Loader (Official Patient-Disjoint Folds 1..8 / 9 / 10)
# ============================================================================
def resolve_ptbxl_root(ptbxl_dir: str) -> Path:
    base = Path(ptbxl_dir)
    if (base / "ptbxl_database.csv").exists():
        return base
    for child in base.iterdir():
        if child.is_dir() and (child / "ptbxl_database.csv").exists():
            return child
    raise FileNotFoundError(
        f"Could not find ptbxl_database.csv inside {base}. "
        "Pass --ptbxl-dir pointing to the extracted PTB-XL folder."
    )


def _load_single_ptbxl_record(task):
    import wfdb

    root_str, rel_path, native_fs, leads, is_pure_norm, fold, group_tag, ecg_id = task
    rec_path = os.path.join(root_str, rel_path)
    if not os.path.exists(rec_path + ".hea"):
        return None

    record = wfdb.rdrecord(rec_path)
    sig_names = list(record.sig_name)
    all_segs = []

    min_rr = 118 if (fold <= 8 and is_pure_norm) else 50  # <= 127 BPM on normal train beats

    for lead_name in leads:
        if lead_name not in sig_names:
            continue
        raw = record.p_signal[:, sig_names.index(lead_name)]
        if np.isnan(raw).any():
            raw = np.nan_to_num(raw, nan=0.0)

        if native_fs == 500:
            sig250 = resample_poly(raw, 1, 2)
        elif native_fs == 100:
            sig250 = resample_poly(raw, 5, 2)
        else:
            sig250 = raw

        filt = firmware_dsp_filter(sig250)
        peaks = detect_r_peaks_pan_tompkins(filt)
        segs = extract_rr_segments(filt, peaks, min_rr=min_rr, max_rr=625, skip_warmup_samples=125)
        all_segs.extend(segs)

    if not all_segs:
        return None
    return (fold, is_pure_norm, group_tag, ecg_id, np.asarray(all_segs, dtype=np.float32))


def load_ptbxl_splits(ptbxl_dir: str, leads: list[str], max_records: int | None, workers: int):
    root = resolve_ptbxl_root(ptbxl_dir)
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    scp_df = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diag_map = scp_df[scp_df.diagnostic == 1.0]["diagnostic_class"].to_dict()

    use_hr = (root / "records500").exists()
    native_fs = 500 if use_hr else 100
    col_name = "filename_hr" if use_hr else "filename_lr"
    print(f"[PTB-XL] Root: {root} | Source rate: {native_fs} Hz -> 250 Hz | Leads: {leads}")

    tasks = []
    for ecg_id, row in df.iterrows():
        scp = ast.literal_eval(row["scp_codes"])
        diag_classes = {diag_map[k] for k in scp.keys() if k in diag_map}
        has_abn_rhythm = any(k in ABNORMAL_RHYTHM_CODES and v >= 50.0 for k, v in scp.items())
        is_pure_norm = (diag_classes == {"NORM"}) and not has_abn_rhythm
        is_abnormal = bool(diag_classes - {"NORM"}) or has_abn_rhythm

        if not is_pure_norm and not is_abnormal:
            continue

        fold = int(row["strat_fold"])
        if fold <= 8 and not is_pure_norm:
            continue  # Unsupervised autoencoder trains strictly on pure normal patients

        if is_pure_norm:
            group_tag = "NORM"
        elif "AFIB" in scp or "AFLT" in scp or has_abn_rhythm:
            group_tag = next((c for c in ("CD", "MI", "STTC", "HYP") if c in diag_classes), "RHYTHM")
        else:
            group_tag = next((c for c in ("MI", "CD", "STTC", "HYP") if c in diag_classes), "OTHER")

        tasks.append((str(root), str(row[col_name]), native_fs, leads, is_pure_norm, fold, group_tag, int(ecg_id)))
        if max_records is not None and len(tasks) >= max_records:
            break

    print(f"[PTB-XL] Processing {len(tasks)} labeled records across Folds 1-10 ({workers} worker(s))...")
    train_norm = []
    val_norm, val_abn = [], []
    test_norm, test_abn = [], []
    test_groups = {}
    fold10_sample_records = {}

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_load_single_ptbxl_record, tasks, chunksize=64))
    else:
        results = [_load_single_ptbxl_record(t) for t in tasks]

    for res in results:
        if res is None:
            continue
        fold, is_norm, group_tag, ecg_id, arr = res
        if fold <= 8:
            train_norm.append(arr)
        elif fold == 9:
            (val_norm if is_norm else val_abn).append(arr)
        else:
            (test_norm if is_norm else test_abn).append(arr)
            test_groups.setdefault(group_tag, []).append(arr)
            if group_tag not in fold10_sample_records:
                # Save first representative record ID per pathology for optional Phone BLE CSV export
                row_meta = df.loc[ecg_id]
                fold10_sample_records[group_tag] = (ecg_id, str(root / str(row_meta[col_name])), native_fs)

    def _cat(lst):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0, SEG_LEN), dtype=np.float32)

    splits = {
        "train_norm": _cat(train_norm),
        "val_norm": _cat(val_norm),
        "val_abn": _cat(val_abn),
        "test_norm": _cat(test_norm),
        "test_abn": _cat(test_abn),
        "test_groups": {k: _cat(v) for k, v in test_groups.items()},
        "fold10_sample_records": fold10_sample_records,
    }
    print(
        f"[PTB-XL] Segments -> Train NORM: {len(splits['train_norm'])} | "
        f"Fold 9 Val (NORM/ABN): {len(splits['val_norm'])}/{len(splits['val_abn'])} | "
        f"Fold 10 Test (NORM/ABN): {len(splits['test_norm'])}/{len(splits['test_abn'])}"
    )
    return splits


# ============================================================================
# 3. PyTorch QAT Autoencoder (Exact Firmware Topology)
# ============================================================================
def fake_quantize_ste(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-layer INT8 Straight-Through Estimator matching model_weights.h."""
    max_abs = torch.clamp(w.detach().abs().max(), min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    w_q = q * scale
    return w + (w_q - w).detach()


class QatLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, name: str, act: str):
        super().__init__(in_features, out_features)
        self.layer_name = name
        self.act_name = act
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quantize_ste(self.weight) if self.qat_enabled else self.weight
        return torch.nn.functional.linear(x, w, self.bias)


class CardioPatchAutoencoder(nn.Module):
    """300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300 (176,016 weights)."""

    def __init__(self):
        super().__init__()
        self.enc1 = QatLinear(300, 300, "enc1", "relu")
        self.enc2 = QatLinear(300, 128, "enc2", "relu")
        self.enc3 = QatLinear(128, 32, "enc3", "relu")
        self.dec1 = QatLinear(32, 32, "dec1", "relu")
        self.dec2 = QatLinear(32, 128, "dec2", "relu")
        self.dec3 = QatLinear(128, 300, "dec3", "sigmoid")
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def set_qat(self, enabled: bool):
        for layer in self.layer_list():
            layer.qat_enabled = enabled

    def layer_list(self) -> list[QatLinear]:
        return [self.enc1, self.enc2, self.enc3, self.dec1, self.dec2, self.dec3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.enc1(x))
        x = self.relu(self.enc2(x))
        x = self.relu(self.enc3(x))
        x = self.relu(self.dec1(x))
        x = self.relu(self.dec2(x))
        return self.sigmoid(self.dec3(x))


class BeatDataset(Dataset):
    def __init__(self, segs: np.ndarray, augment: bool = False, seed: int = 42):
        self.segs = segs
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.segs)

    def __getitem__(self, idx):
        x = self.segs[idx].copy()
        if self.augment:
            shift = int(self.rng.integers(-3, 4))
            if shift != 0:
                x = np.roll(x, shift)
            noise_std = float(self.rng.uniform(0.004, 0.014))
            x = x + self.rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
            lo, hi = float(np.min(x)), float(np.max(x))
            if hi - lo > 1e-5:
                x = (x - lo) / (hi - lo)
        t = torch.from_numpy(x)
        return t, t


# ============================================================================
# 4. True INT8 Quantized Export & Exact Firmware Inference Parity
# ============================================================================
def export_quantized_layers(model: CardioPatchAutoencoder) -> list[dict]:
    q_layers = []
    for layer in model.layer_list():
        w = layer.weight.detach().cpu().numpy().astype(np.float32)  # [outDim, inDim]
        b = layer.bias.detach().cpu().numpy().astype(np.float32)    # [outDim]
        max_abs = max(1e-8, float(np.max(np.abs(w))))
        scale = max_abs / 127.0
        q_w = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        q_layers.append(
            {
                "name": layer.layer_name,
                "inDim": int(layer.in_features),
                "outDim": int(layer.out_features),
                "act": layer.act_name,
                "scale": float(scale),
                "qW": q_w,
                "b": b,
            }
        )
    return q_layers


def infer_int8_numpy(q_layers: list[dict], x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact INT8 forward pass matching Int8Autoencoder::infer() in autoencoder_int8.cpp."""
    cur = x_batch.astype(np.float32)
    for lyr in q_layers:
        w_f = lyr["qW"].astype(np.float32)
        z = (cur @ w_f.T) * np.float32(lyr["scale"]) + lyr["b"]
        if lyr["act"] == "relu":
            cur = np.maximum(0.0, z)
        else:
            z_clip = np.clip(z, -60.0, 60.0)
            cur = 1.0 / (1.0 + np.exp(-z_clip))
    maes = np.mean(np.abs(x_batch.astype(np.float32) - cur), axis=1)
    return cur, maes


def evaluate_int8_split(q_layers: list[dict], norm_segs: np.ndarray, abn_segs: np.ndarray, theta: float) -> dict:
    if len(norm_segs) == 0 or len(abn_segs) == 0:
        return {
            "n_normal": int(len(norm_segs)),
            "n_abnormal": int(len(abn_segs)),
            "theta": float(theta),
            "roc_auc": 0.0,
            "pr_auc": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "false_positive_rate": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "roc_curve": {"fpr": [], "tpr": []},
            "_norm_maes": np.zeros(0, dtype=np.float32),
            "_abn_maes": np.zeros(0, dtype=np.float32),
        }

    _, norm_maes = infer_int8_numpy(q_layers, norm_segs)
    _, abn_maes = infer_int8_numpy(q_layers, abn_segs)

    y_true = np.concatenate([np.zeros(len(norm_maes), dtype=np.int32), np.ones(len(abn_maes), dtype=np.int32)])
    scores = np.concatenate([norm_maes, abn_maes])
    y_pred = (scores > theta).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / max(1, tn + fp)
    sens = tp / max(1, tp + fn)
    fpr_arr, tpr_arr, _ = roc_curve(y_true, scores)

    # Subsample ROC curve to <= 120 points for compact report JSON
    step = max(1, len(fpr_arr) // 120)
    return {
        "n_normal": int(len(norm_maes)),
        "n_abnormal": int(len(abn_maes)),
        "normal_mae_mean": float(np.mean(norm_maes)),
        "normal_mae_std": float(np.std(norm_maes)),
        "abnormal_mae_mean": float(np.mean(abn_maes)),
        "abnormal_mae_std": float(np.std(abn_maes)),
        "theta": float(theta),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / max(1, tn + fp)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": {
            "fpr": [round(float(v), 5) for v in fpr_arr[::step]],
            "tpr": [round(float(v), 5) for v in tpr_arr[::step]],
        },
        "_norm_maes": norm_maes,
        "_abn_maes": abn_maes,
    }


def eval_zero_shot_mitbih_ds2(q_layers: list[dict], mitbih_dir: str, theta: float) -> dict:
    import wfdb

    os.makedirs(mitbih_dir, exist_ok=True)
    norm_segs, abn_segs = [], []

    for rec_id in MITBIH_DS2_RECORDS:
        rec_path = os.path.join(mitbih_dir, rec_id)
        if not os.path.exists(rec_path + ".dat"):
            wfdb.dl_database("mitdb", mitbih_dir, records=[rec_id])

        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")
        sig250 = resample_poly(record.p_signal[:, 0], 25, 36)
        filt = firmware_dsp_filter(sig250)

        scale_250 = 250.0 / float(record.fs)
        samples = (ann.sample * scale_250).astype(int)
        symbols = ann.symbol
        xp_out = np.linspace(0.0, 1.0, SEG_LEN)

        for i in range(len(samples) - 1):
            s0, s1 = int(samples[i]), int(samples[i + 1])
            rr = s1 - s0
            if s0 < 250 or rr < 50 or rr > 625 or s1 >= len(filt):
                continue
            seg = filt[s0 : s1 + 1]
            lo, hi = float(np.min(seg)), float(np.max(seg))
            if hi - lo < 0.15 or max(abs(lo), abs(hi)) > 4.0:
                continue
            seg300 = np.interp(xp_out, np.linspace(0.0, 1.0, len(seg)), seg)
            s_lo, s_hi = float(np.min(seg300)), float(np.max(seg300))
            seg300 = ((seg300 - s_lo) / max(1e-5, s_hi - s_lo)).astype(np.float32)

            if symbols[i] == "N" and symbols[i + 1] == "N":
                norm_segs.append(seg300)
            elif symbols[i] in MITBIH_ABNORMAL_SYMS:
                abn_segs.append(seg300)

    x_n = np.asarray(norm_segs, dtype=np.float32)
    x_a = np.asarray(abn_segs, dtype=np.float32)
    res = evaluate_int8_split(q_layers, x_n, x_a, theta)
    res.pop("_norm_maes", None)
    res.pop("_abn_maes", None)
    return res


# ============================================================================
# 5. Drop-In Exporters (model_weights.h, model_weights.json, CSV strips)
# ============================================================================
def write_artifacts(
    out_dir: Path,
    q_layers: list[dict],
    mu: float,
    sigma: float,
    theta: float,
    history: dict,
    fold9_metrics: dict,
    fold10_metrics: dict,
    group_metrics: dict,
    mitbih_metrics: dict | None,
    sample_overlays: dict,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    total_weights = sum(int(l["qW"].size) for l in q_layers)
    total_biases = sum(int(l["b"].size) for l in q_layers)
    int8_bytes = total_weights + total_biases * 4

    # 1) testbench/model_weights.json
    json_payload = {
        "architecture": "300-300-128-32-32-128-300",
        "quantization": "INT8_SYMMETRIC_PER_LAYER",
        "trainedOn": "PTB-XL (250Hz causal firmware DSP, folds 1-8 NORM, fold 9 cal)",
        "inputLength": SEG_LEN,
        "mu": float(mu),
        "sigma": float(sigma),
        "theta": float(theta),
        "totalWeights": total_weights,
        "totalBiases": total_biases,
        "int8Bytes": int8_bytes,
        "layers": [
            {
                "name": l["name"],
                "inDim": l["inDim"],
                "outDim": l["outDim"],
                "act": l["act"],
                "scale": float(l["scale"]),
                "weightsBase64": base64.b64encode(l["qW"].reshape(-1).tobytes()).decode("ascii"),
                "bias": [round(float(v), 6) for v in l["b"].tolist()],
            }
            for l in q_layers
        ],
    }
    json_path = out_dir / "model_weights.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # 2) firmware/esp32s3_ecg_detector/src/detector/model_weights.h
    lines = [
        "#pragma once",
        "// Auto-generated by training/train_ptbxl_int8.py (PTB-XL QAT INT8)",
        "// ESP32-S3 INT8 Quantized DNN Autoencoder (300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300)",
        f"// Total INT8 weights: {total_weights} bytes (~{int8_bytes / 1024.0:.1f} KB Flash)",
        "#include <stdint.h>",
        "",
        "#ifdef ARDUINO",
        "#include <pgmspace.h>",
        "#else",
        "#ifndef PROGMEM",
        "#define PROGMEM",
        "#endif",
        "#endif",
        "",
        f"static constexpr int AE_INPUT_LEN = {SEG_LEN};",
        f"static constexpr float AE_NORM_MAE_MU = {mu:.7f}f;",
        f"static constexpr float AE_NORM_MAE_SIGMA = {sigma:.7f}f;",
        f"static constexpr float AE_DEFAULT_THETA = {theta:.7f}f;",
        "",
    ]

    for l in q_layers:
        up = l["name"].upper()
        flat_w = l["qW"].reshape(-1).tolist()
        flat_b = l["b"].reshape(-1).tolist()
        lines.append(f"// Layer {l['name']}: {l['inDim']} -> {l['outDim']} ({l['act']})")
        lines.append(f"static constexpr int AE_{up}_IN = {l['inDim']};")
        lines.append(f"static constexpr int AE_{up}_OUT = {l['outDim']};")
        lines.append(f"static constexpr float AE_{up}_SCALE = {l['scale']:.7e}f;")
        lines.append(f"static const int8_t AE_{up}_W[{len(flat_w)}] PROGMEM = {{")
        for i in range(0, len(flat_w), 24):
            chunk = ",".join(str(v) for v in flat_w[i : i + 24])
            lines.append("  " + chunk + ("," if i + 24 < len(flat_w) else ""))
        lines.append("};")
        lines.append(f"static const float AE_{up}_B[{len(flat_b)}] PROGMEM = {{")
        for i in range(0, len(flat_b), 10):
            chunk = ", ".join(f"{v:.6f}f" for v in flat_b[i : i + 10])
            lines.append("  " + chunk + ("," if i + 10 < len(flat_b) else ""))
        lines.append("};")
        lines.append("")

    hdr_path = out_dir / "model_weights.h"
    hdr_path.write_text("\n".join(lines), encoding="utf-8")

    # 3) training_report.json
    report = {
        "history": history,
        "calibration": {"mu": float(mu), "sigma": float(sigma), "theta": float(theta)},
        "fold9_val": fold9_metrics,
        "fold10_test": fold10_metrics,
        "fold10_by_group": group_metrics,
        "mitbih_ds2_zero_shot": mitbih_metrics,
        "sample_overlays": sample_overlays,
    }
    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[Export] Wrote {json_path}")
    print(f"[Export] Wrote {hdr_path}")
    print(f"[Export] Wrote {report_path}")


def export_phone_test_csvs(csv_dir: Path, sample_records: dict):
    import wfdb

    csv_dir.mkdir(parents=True, exist_ok=True)
    for tag, (ecg_id, rec_path, native_fs) in sample_records.items():
        if len(list(csv_dir.glob("*.csv"))) >= 5:
            break
        rec = wfdb.rdrecord(rec_path)
        sig = rec.p_signal[:, rec.sig_name.index("II")]
        if native_fs == 500:
            sig250 = resample_poly(sig, 1, 2)
        elif native_fs == 100:
            sig250 = resample_poly(sig, 5, 2)
        else:
            sig250 = sig
        # Loop 10 s strip 3x (30 s @ 250 Hz) in mV for comfortable Phone BLE CSV testing
        sig30s = np.tile(sig250, 3)
        out_file = csv_dir / f"ptbxl_fold10_{tag.lower()}_id{ecg_id}.csv"
        np.savetxt(out_file, sig30s, fmt="%.5f")
        print(f"[CSV] Exported Phone BLE test strip -> {out_file} ({len(sig30s)} samples @ 250 Hz)")


# ============================================================================
# 6. Main Training Entrypoint
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train PTB-XL INT8 Autoencoder for ESP32-S3 CardioPatch")
    parser.add_argument("--ptbxl-dir", required=True, help="Path to extracted PTB-XL directory")
    parser.add_argument("--out-dir", default="artifacts_ptbxl", help="Output directory for weights & report")
    parser.add_argument("--leads", nargs="+", default=["II"], help="ECG leads to extract (default: II)")
    parser.add_argument("--epochs", type=int, default=25, help="FP32 training epochs")
    parser.add_argument("--qat-epochs", type=int, default=10, help="QAT fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate")
    parser.add_argument("--theta-mode", choices=["roc", "sigma"], default="roc", help="Threshold calibration rule on Fold 9")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on PTB-XL records for quick smoke runs")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)), help="Parallel DSP worker count")
    parser.add_argument("--eval-mitbih", action="store_true", help="Run zero-shot evaluation on MIT-BIH DS2")
    parser.add_argument("--mitbih-dir", default="mitbih_ds2_data", help="Cache dir for MIT-BIH DS2 download")
    parser.add_argument("--export-csv-dir", default=None, help="Optional dir to export Fold 10 250 Hz mV CSVs for Phone BLE")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    splits = load_ptbxl_splits(args.ptbxl_dir, args.leads, args.max_records, args.workers)
    if len(splits["train_norm"]) == 0 or len(splits["val_norm"]) == 0:
        raise RuntimeError("Insufficient PTB-XL beats extracted. Check --ptbxl-dir and lead selection.")

    train_loader = DataLoader(BeatDataset(splits["train_norm"], augment=True, seed=args.seed), batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(BeatDataset(splits["val_norm"], augment=False), batch_size=512, shuffle=False)

    model = CardioPatchAutoencoder().to(device)
    criterion = nn.L1Loss()

    history = {"phase": [], "epoch": [], "train_mae": [], "val_norm_mae": []}
    best_val = float("inf")
    best_state = None

    # Stage 1: FP32 Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.set_qat(False)
        tr_loss, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
            tr_n += len(xb)
        scheduler.step()

        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_loss += float(criterion(model(xb), yb).item()) * len(xb)
                va_n += len(xb)

        tr_mae = tr_loss / max(1, tr_n)
        va_mae = va_loss / max(1, va_n)
        history["phase"].append("FP32")
        history["epoch"].append(epoch)
        history["train_mae"].append(tr_mae)
        history["val_norm_mae"].append(va_mae)
        if va_mae < best_val:
            best_val = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[FP32] Epoch {epoch:02d}/{args.epochs} | Train MAE: {tr_mae:.5f} | Fold-9 NORM MAE: {va_mae:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Stage 2: Quantization-Aware Training (STE Symmetric INT8)
    if args.qat_epochs > 0:
        best_qat_val = float("inf")
        best_qat_state = None
        qat_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.2, weight_decay=1e-5)
        for q_ep in range(1, args.qat_epochs + 1):
            model.train()
            model.set_qat(True)
            tr_loss, tr_n = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                qat_opt.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                qat_opt.step()
                tr_loss += float(loss.item()) * len(xb)
                tr_n += len(xb)

            model.eval()
            va_loss, va_n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    va_loss += float(criterion(model(xb), yb).item()) * len(xb)
                    va_n += len(xb)

            tr_mae = tr_loss / max(1, tr_n)
            va_mae = va_loss / max(1, va_n)
            history["phase"].append("QAT")
            history["epoch"].append(args.epochs + q_ep)
            history["train_mae"].append(tr_mae)
            history["val_norm_mae"].append(va_mae)
            if va_mae < best_qat_val:
                best_qat_val = va_mae
                best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[QAT ] Epoch {q_ep:02d}/{args.qat_epochs} | Train MAE: {tr_mae:.5f} | Fold-9 NORM MAE: {va_mae:.5f}")

        if best_qat_state is not None:
            model.load_state_dict(best_qat_state)

    # Export True INT8 Weights & Calibrate Threshold on Fold 9 Using Actual INT8 Math
    q_layers = export_quantized_layers(model)
    _, val_norm_maes = infer_int8_numpy(q_layers, splits["val_norm"])
    mu = float(np.mean(val_norm_maes))
    sigma = float(np.std(val_norm_maes))

    if args.theta_mode == "roc" and len(splits["val_abn"]) > 0:
        _, val_abn_maes = infer_int8_numpy(q_layers, splits["val_abn"])
        y_val = np.concatenate([np.zeros(len(val_norm_maes)), np.ones(len(val_abn_maes))])
        s_val = np.concatenate([val_norm_maes, val_abn_maes])
        fpr, tpr, thresholds = roc_curve(y_val, s_val)
        youden_idx = int(np.argmax(tpr - fpr))
        theta = float(thresholds[youden_idx])
    else:
        theta = mu + sigma

    print(f"\n[INT8 Calibration on Fold 9] mu={mu:.5f} | sigma={sigma:.5f} | theta({args.theta_mode})={theta:.5f}")

    fold9_full = evaluate_int8_split(q_layers, splits["val_norm"], splits["val_abn"], theta)
    fold9_full.pop("_norm_maes", None)
    fold9_full.pop("_abn_maes", None)

    fold10_full = evaluate_int8_split(q_layers, splits["test_norm"], splits["test_abn"], theta)
    test_norm_maes = fold10_full.pop("_norm_maes")
    test_abn_maes = fold10_full.pop("_abn_maes")

    # Compact histogram bins for training_report.json
    if len(test_norm_maes) > 0 and len(test_abn_maes) > 0:
        max_hist = float(max(np.percentile(test_abn_maes, 99), theta * 2.5, 0.15))
        bins = np.linspace(0.0, max_hist, 41)
        h_norm, _ = np.histogram(test_norm_maes, bins=bins)
        h_abn, _ = np.histogram(test_abn_maes, bins=bins)
        fold10_full["mae_histogram"] = {
            "bin_edges": [round(float(b), 5) for b in bins.tolist()],
            "normal_counts": [int(c) for c in h_norm.tolist()],
            "abnormal_counts": [int(c) for c in h_abn.tolist()],
        }

    print("\n=== Fold 10 (Unseen Patients) True INT8 Evaluation ===")
    print(
        f"ROC-AUC: {fold10_full['roc_auc']:.4f} | PR-AUC: {fold10_full['pr_auc']:.4f} | "
        f"Sens: {fold10_full['sensitivity']:.3f} | Spec: {fold10_full['specificity']:.3f} | "
        f"F1: {fold10_full['f1']:.3f}"
    )

    group_metrics = {}
    for gname, garr in sorted(splits["test_groups"].items()):
        _, gmaes = infer_int8_numpy(q_layers, garr)
        flagged = float(np.mean(gmaes > theta))
        group_metrics[gname] = {
            "count": int(len(gmaes)),
            "mae_mean": float(np.mean(gmaes)),
            "mae_std": float(np.std(gmaes)),
            "flagged_pct": round(flagged * 100.0, 2),
        }
        print(f"  Group {gname:<8} | Beats: {len(gmaes):5d} | MAE: {np.mean(gmaes):.5f} | Flagged (>theta): {flagged*100:5.1f}%")

    mitbih_metrics = None
    if args.eval_mitbih:
        print("\n=== Zero-Shot External Benchmark: MIT-BIH DS2 (22 Unseen Patients, 360->250 Hz) ===")
        mitbih_metrics = eval_zero_shot_mitbih_ds2(q_layers, args.mitbih_dir, theta)
        print(
            f"MIT-BIH DS2 -> Beats (N/Abn): {mitbih_metrics['n_normal']}/{mitbih_metrics['n_abnormal']} | "
            f"ROC-AUC: {mitbih_metrics['roc_auc']:.4f} | Sens: {mitbih_metrics['sensitivity']:.3f} | "
            f"Spec: {mitbih_metrics['specificity']:.3f}"
        )

    # Sample overlays for Colab plotting
    sample_overlays = {}
    if len(splits["test_norm"]) > 0:
        recon_n, mae_n = infer_int8_numpy(q_layers, splits["test_norm"][:1])
        sample_overlays["normal"] = {
            "input": [round(float(v), 4) for v in splits["test_norm"][0].tolist()],
            "recon": [round(float(v), 4) for v in recon_n[0].tolist()],
            "mae": float(mae_n[0]),
        }
    if len(splits["test_abn"]) > 0:
        recon_a, mae_a = infer_int8_numpy(q_layers, splits["test_abn"][:1])
        sample_overlays["abnormal"] = {
            "input": [round(float(v), 4) for v in splits["test_abn"][0].tolist()],
            "recon": [round(float(v), 4) for v in recon_a[0].tolist()],
            "mae": float(mae_a[0]),
        }

    out_dir = Path(args.out_dir)
    write_artifacts(
        out_dir=out_dir,
        q_layers=q_layers,
        mu=mu,
        sigma=sigma,
        theta=theta,
        history=history,
        fold9_metrics=fold9_full,
        fold10_metrics=fold10_full,
        group_metrics=group_metrics,
        mitbih_metrics=mitbih_metrics,
        sample_overlays=sample_overlays,
    )

    if args.export_csv_dir:
        export_phone_test_csvs(Path(args.export_csv_dir), splits["fold10_sample_records"])

    print(f"\nCompleted in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
