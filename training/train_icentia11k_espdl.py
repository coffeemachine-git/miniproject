"""
Icentia11k Single-Lead Wearable Chest Patch (Native 250 Hz) -> ESP-DL v3 1D-CNN Autoencoder Trainer

Streams 250 Hz continuous chest-patch ECG windows directly from PhysioNet (`icentia11k-continuous-ecg`)
via `wfdb` without downloading the full multi-hundred-GB archive (< 60 MB cached `.npz` on Google Drive),
runs firmware-matched causal 250 Hz DSP, trains `CardioPatchConv1dAutoencoder`, quantizes to `.espdl` via
ESP-PPQ (`espdl_quantize_torch`), and exports:
  1. cardiopatch_ecg_cnn_s3.espdl      (Native ESP-DL v3 FlatBuffer binary)
  2. espdl_model_config.h              (C++ Flash array + calibrated threshold for ESP32-S3)
  3. training_report_icentia_espdl.json
  4. Held-out unseen test patient 250 Hz mV .csv strips for Phone -> ESP32 BLE testing
"""

import argparse
import inspect
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ptbxl_espdl import (  # noqa: E402
    CardioPatchConv1dAutoencoder,
    Conv1dBeatDataset,
    eval_espdl_mitbih_ds2,
    evaluate_espdl_split,
    export_espdl_header,
    infer_espdl_executor,
)
from train_ptbxl_int8 import FS, SEG_LEN, firmware_dsp_filter  # noqa: E402


BEAT_SYMBOLS = {"N", "S", "V", "Q"}


# ============================================================================
# 1. Remote PhysioNet Streaming Loader for Icentia11k (Native 250 Hz)
# ============================================================================
def _extract_patient_icentia(args_tuple):
    import wfdb

    pid, seg_ids, window_samples, max_norm, max_abn, split_name = args_tuple
    dir_prefix = f"p{pid // 1000:02d}"
    pat_str = f"p{pid:05d}"

    norm_list = []
    abn_by_group = {"V": [], "S": [], "AFIB": []}
    raw_strips = {}  # group -> 1D float32 mV array (<= 30s)

    xp_out = np.linspace(0.0, 1.0, SEG_LEN)
    min_rr = 118 if split_name == "train" else 50  # <= 127 BPM for train NORM

    for seg_id in seg_ids:
        if len(norm_list) >= max_norm and all(len(v) >= max_abn for v in abn_by_group.values()):
            break

        rec_name = f"{dir_prefix}/{pat_str}/{pat_str}_s{seg_id:02d}"
        try:
            rec = wfdb.rdrecord(
                rec_name,
                pn_dir="icentia11k-continuous-ecg",
                sampfrom=0,
                sampto=window_samples,
            )
            ann = wfdb.rdann(
                rec_name,
                "atr",
                pn_dir="icentia11k-continuous-ecg",
                sampfrom=0,
                sampto=window_samples,
                shift_samps=True,
            )
        except Exception:
            continue

        sig = np.nan_to_num(rec.p_signal[:, 0], nan=0.0)
        if len(sig) < 1000:
            continue

        filt = firmware_dsp_filter(sig)

        # Walk beat + rhythm annotations separately so '+' rhythm markers don't break R-R intervals
        active_rhythm = "N"
        beats = []
        aux_notes = ann.aux_note if ann.aux_note is not None else [""] * len(ann.sample)
        for smp, sym, note in zip(ann.sample, ann.symbol, aux_notes):
            note_s = (note or "").strip().upper()
            if note_s.startswith("("):
                active_rhythm = note_s[1:].strip() or "N"
            elif note_s == ")":
                active_rhythm = "N"
            if sym in BEAT_SYMBOLS:
                beats.append((int(smp), sym, active_rhythm))

        if len(beats) < 3:
            continue

        for i in range(len(beats) - 1):
            s0, sym0, rhy0 = beats[i]
            s1, sym1, _ = beats[i + 1]
            rr = s1 - s0
            if s0 < 250 or s1 >= len(filt) or rr > 625:
                continue

            is_afib = ("AFIB" in rhy0) or ("AFL" in rhy0)
            is_norm = (sym0 == "N") and (sym1 == "N") and (not is_afib) and (rhy0 in ("N", "NSR", ""))

            if is_norm:
                if rr < min_rr or len(norm_list) >= max_norm:
                    continue
                grp = "NORM"
            elif is_afib:
                if rr < 50 or len(abn_by_group["AFIB"]) >= max_abn:
                    continue
                grp = "AFIB"
            elif sym0 == "V":
                if rr < 50 or len(abn_by_group["V"]) >= max_abn:
                    continue
                grp = "V"
            elif sym0 == "S":
                if rr < 50 or len(abn_by_group["S"]) >= max_abn:
                    continue
                grp = "S"
            else:
                continue

            seg = filt[s0 : s1 + 1]
            lo, hi = float(np.min(seg)), float(np.max(seg))
            if (hi - lo) < 0.15 or max(abs(lo), abs(hi)) > 4.0:
                continue

            seg300 = np.interp(xp_out, np.linspace(0.0, 1.0, len(seg)), seg)
            s_lo, s_hi = float(np.min(seg300)), float(np.max(seg300))
            seg300 = ((seg300 - s_lo) / max(1e-5, s_hi - s_lo)).astype(np.float32)

            if grp == "NORM":
                norm_list.append(seg300)
            else:
                abn_by_group[grp].append(seg300)

            if split_name == "test" and grp not in raw_strips:
                strip_start = max(0, s0 - int(5 * FS))
                strip_end = min(len(sig), strip_start + int(30 * FS))
                if (strip_end - strip_start) >= int(10 * FS):
                    raw_strips[grp] = sig[strip_start:strip_end].astype(np.float32)

    return {
        "pid": pid,
        "split": split_name,
        "norm": np.asarray(norm_list, dtype=np.float32) if norm_list else np.zeros((0, SEG_LEN), dtype=np.float32),
        "V": np.asarray(abn_by_group["V"], dtype=np.float32) if abn_by_group["V"] else np.zeros((0, SEG_LEN), dtype=np.float32),
        "S": np.asarray(abn_by_group["S"], dtype=np.float32) if abn_by_group["S"] else np.zeros((0, SEG_LEN), dtype=np.float32),
        "AFIB": np.asarray(abn_by_group["AFIB"], dtype=np.float32) if abn_by_group["AFIB"] else np.zeros((0, SEG_LEN), dtype=np.float32),
        "raw_strips": raw_strips,
    }


def load_icentia11k_splits(
    num_patients: int,
    segments_per_patient: int,
    window_sec: int,
    max_norm_per_patient: int,
    max_abn_per_patient: int,
    workers: int,
    cache_file: Path | None,
    force_refresh: bool,
    seed: int,
):
    if cache_file is not None and cache_file.exists() and not force_refresh:
        print(f"[Icentia11k] Loading cached beat dataset -> {cache_file}")
        data = np.load(cache_file, allow_pickle=False)
        test_groups = {}
        for grp in ("V", "S", "AFIB", "NORM"):
            key = f"test_grp_{grp}"
            if key in data and len(data[key]) > 0:
                test_groups[grp] = data[key]
        raw_strips = {}
        for grp in ("NORM", "V", "S", "AFIB"):
            key = f"strip_{grp}"
            if key in data and len(data[key]) > 0:
                raw_strips[grp] = data[key]
        splits = {
            "train_norm": data["train_norm"],
            "val_norm": data["val_norm"],
            "val_abn": data["val_abn"],
            "test_norm": data["test_norm"],
            "test_abn": data["test_abn"],
            "test_groups": test_groups,
            "raw_strips": raw_strips,
        }
        print(
            f"[Icentia11k] Cached Beats -> Train NORM: {len(splits['train_norm'])} | "
            f"Val (NORM/ABN): {len(splits['val_norm'])}/{len(splits['val_abn'])} | "
            f"Test (NORM/ABN): {len(splits['test_norm'])}/{len(splits['test_abn'])}"
        )
        return splits

    rng = np.random.default_rng(seed)
    all_pids = rng.choice(11000, size=min(11000, num_patients), replace=False).tolist()
    n_train = int(round(0.70 * len(all_pids)))
    n_val = int(round(0.15 * len(all_pids)))
    train_pids = all_pids[:n_train]
    val_pids = all_pids[n_train : n_train + n_val]
    test_pids = all_pids[n_train + n_val :]

    seg_candidates = [0, 5, 10, 15, 20, 1, 2, 3][: max(1, segments_per_patient)]
    window_samples = int(window_sec * FS)

    tasks = (
        [(pid, seg_candidates, window_samples, max_norm_per_patient, max_abn_per_patient, "train") for pid in train_pids]
        + [(pid, seg_candidates, window_samples, max_norm_per_patient, max_abn_per_patient, "val") for pid in val_pids]
        + [(pid, seg_candidates, window_samples, max_norm_per_patient, max_abn_per_patient, "test") for pid in test_pids]
    )

    print(
        f"[Icentia11k] Streaming {len(tasks)} patients (Train/Val/Test = "
        f"{len(train_pids)}/{len(val_pids)}/{len(test_pids)}), {segments_per_patient} segs/patient, "
        f"{window_sec}s @ 250 Hz ({workers} threads)..."
    )

    train_norm = []
    val_norm, val_abn = [], []
    test_norm, test_abn = [], []
    test_groups = {"NORM": [], "V": [], "S": [], "AFIB": []}
    raw_strips = {}

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_extract_patient_icentia, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [Stream] {done}/{len(tasks)} patients processed...")

            sp = res["split"]
            if sp == "train":
                if len(res["norm"]) > 0:
                    train_norm.append(res["norm"])
            elif sp == "val":
                if len(res["norm"]) > 0:
                    val_norm.append(res["norm"])
                for g in ("V", "S", "AFIB"):
                    if len(res[g]) > 0:
                        val_abn.append(res[g])
            else:
                if len(res["norm"]) > 0:
                    test_norm.append(res["norm"])
                    test_groups["NORM"].append(res["norm"])
                for g in ("V", "S", "AFIB"):
                    if len(res[g]) > 0:
                        test_abn.append(res[g])
                        test_groups[g].append(res[g])
                for g, strip in res["raw_strips"].items():
                    if g not in raw_strips:
                        raw_strips[g] = strip

    def _cat(lst):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0, SEG_LEN), dtype=np.float32)

    splits = {
        "train_norm": _cat(train_norm),
        "val_norm": _cat(val_norm),
        "val_abn": _cat(val_abn),
        "test_norm": _cat(test_norm),
        "test_abn": _cat(test_abn),
        "test_groups": {k: _cat(v) for k, v in test_groups.items() if len(v) > 0},
        "raw_strips": raw_strips,
    }

    print(
        f"[Icentia11k] Extracted -> Train NORM: {len(splits['train_norm'])} | "
        f"Val (NORM/ABN): {len(splits['val_norm'])}/{len(splits['val_abn'])} | "
        f"Test (NORM/ABN): {len(splits['test_norm'])}/{len(splits['test_abn'])}"
    )

    if cache_file is not None and len(splits["train_norm"]) > 0:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "train_norm": splits["train_norm"],
            "val_norm": splits["val_norm"],
            "val_abn": splits["val_abn"],
            "test_norm": splits["test_norm"],
            "test_abn": splits["test_abn"],
        }
        for g, arr in splits["test_groups"].items():
            save_dict[f"test_grp_{g}"] = arr
        for g, strip in splits["raw_strips"].items():
            save_dict[f"strip_{g}"] = strip
        np.savez_compressed(cache_file, **save_dict)
        print(f"[Icentia11k] Saved cache ({cache_file.stat().st_size / (1024 * 1024):.1f} MB) -> {cache_file}")

    return splits


def export_icentia_csvs(csv_dir: Path, raw_strips: dict):
    csv_dir.mkdir(parents=True, exist_ok=True)
    name_map = {"NORM": "norm", "V": "pvc", "S": "pac", "AFIB": "afib"}
    for grp, strip in raw_strips.items():
        slug = name_map.get(grp, grp.lower())
        out_path = csv_dir / f"icentia_test_{slug}_250hz.csv"
        np.savetxt(out_path, strip, fmt="%.5f")
        print(f"[CSV] Exported Phone BLE test strip -> {out_path} ({len(strip)} samples @ 250 Hz)")


# ============================================================================
# 2. Main Training & ESP-PPQ Quantization Entrypoint
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train Icentia11k 1D-CNN Autoencoder and export .espdl via ESP-PPQ")
    parser.add_argument("--out-dir", default="artifacts_icentia_espdl", help="Output directory (point to Google Drive in Colab)")
    parser.add_argument("--cache-file", default=None, help="Optional .npz cache path (defaults to <out-dir>/icentia11k_cache.npz)")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore existing cache and re-stream from PhysioNet")
    parser.add_argument("--num-patients", type=int, default=200, help="Number of Icentia11k patients to stream (70/15/15 split)")
    parser.add_argument("--segments-per-patient", type=int, default=2, help="Segments per patient to stream")
    parser.add_argument("--window-sec", type=int, default=180, help="Seconds per segment to stream @ 250 Hz")
    parser.add_argument("--max-norm-per-patient", type=int, default=160, help="Cap normal beats per patient")
    parser.add_argument("--max-abn-per-patient", type=int, default=120, help="Cap abnormal beats per class per patient")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent PhysioNet HTTP streaming threads")
    parser.add_argument("--epochs", type=int, default=30, help="FP32 training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial AdamW learning rate")
    parser.add_argument("--quant-type", choices=["w8a8", "w8a16", "w16a16"], default="w8a8", help="ESP-PPQ quantization scheme")
    parser.add_argument("--calib-batches", type=int, default=64, help="Calibration batches (32 samples/batch)")
    parser.add_argument("--theta-mode", choices=["roc", "sigma"], default="roc", help="Threshold calibration rule on Validation")
    parser.add_argument("--eval-mitbih", action="store_true", help="Zero-shot cross-dataset evaluation on MIT-BIH DS2")
    parser.add_argument("--mitbih-dir", default="mitbih_ds2_data", help="MIT-BIH DS2 download cache dir")
    parser.add_argument("--export-csv-dir", default=None, help="Optional dir for unseen 250 Hz mV CSVs")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from esp_ppq import TorchExecutor
    from esp_ppq.api import espdl_quantize_torch

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_file) if args.cache_file else (out_dir / "icentia11k_cache.npz")

    train_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Training on {train_device} | Quantization target: esp32s3 ({args.quant_type})")

    splits = load_icentia11k_splits(
        num_patients=args.num_patients,
        segments_per_patient=args.segments_per_patient,
        window_sec=args.window_sec,
        max_norm_per_patient=args.max_norm_per_patient,
        max_abn_per_patient=args.max_abn_per_patient,
        workers=args.workers,
        cache_file=cache_path,
        force_refresh=args.force_refresh,
        seed=args.seed,
    )

    if len(splits["train_norm"]) == 0 or len(splits["val_norm"]) == 0:
        raise RuntimeError("Insufficient Icentia11k beats extracted. Check internet connectivity to PhysioNet.")

    train_loader = DataLoader(Conv1dBeatDataset(splits["train_norm"], augment=True, seed=args.seed), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Conv1dBeatDataset(splits["val_norm"], augment=False), batch_size=512, shuffle=False)

    model = CardioPatchConv1dAutoencoder().to(train_device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] CardioPatchConv1dAutoencoder parameters: {param_count:,}")

    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    history = {"epoch": [], "train_mae": [], "val_norm_mae": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(train_device), yb.to(train_device)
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
                xb, yb = xb.to(train_device), yb.to(train_device)
                va_loss += float(criterion(model(xb), yb).item()) * len(xb)
                va_n += len(xb)

        tr_mae = tr_loss / max(1, tr_n)
        va_mae = va_loss / max(1, va_n)
        history["epoch"].append(epoch)
        history["train_mae"].append(tr_mae)
        history["val_norm_mae"].append(va_mae)

        if va_mae < best_val:
            best_val = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[FP32] Epoch {epoch:02d}/{args.epochs} | Train MAE: {tr_mae:.5f} | Val NORM MAE: {va_mae:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model_cpu = model.cpu().eval()

    # Deterministic mixed Validation Normal + Abnormal calibration set
    rng = np.random.default_rng(args.seed)
    n_cal_n = min(1024, len(splits["val_norm"]))
    cal_parts = [splits["val_norm"][rng.choice(len(splits["val_norm"]), size=n_cal_n, replace=False)]]
    if len(splits["val_abn"]) > 0:
        n_cal_a = min(1024, len(splits["val_abn"]))
        cal_parts.append(splits["val_abn"][rng.choice(len(splits["val_abn"]), size=n_cal_a, replace=False)])
    cal_tensor = torch.from_numpy(np.concatenate(cal_parts, axis=0)).unsqueeze(1)
    calib_loader = DataLoader(TensorDataset(cal_tensor), batch_size=32, shuffle=False)
    calib_steps = min(args.calib_batches, max(1, len(calib_loader)))

    espdl_path = out_dir / "cardiopatch_ecg_cnn_s3.espdl"
    ppq_device = "cuda" if torch.cuda.is_available() else "cpu"

    def collate_fn(batch):
        return batch[0].to(ppq_device)

    quant_kwargs = dict(
        model=model_cpu,
        espdl_export_file=str(espdl_path),
        calib_dataloader=calib_loader,
        calib_steps=calib_steps,
        input_shape=[1, 1, SEG_LEN],
        target="esp32s3",
        collate_fn=collate_fn,
        device=ppq_device,
        error_report=True,
        verbose=1,
    )
    sig_params = inspect.signature(espdl_quantize_torch).parameters
    if "quant_type" in sig_params:
        quant_kwargs["quant_type"] = args.quant_type
    elif "num_of_bits" in sig_params:
        quant_kwargs["num_of_bits"] = 16 if args.quant_type == "w16a16" else 8

    print(f"\n[ESP-PPQ] Quantizing and exporting -> {espdl_path} (steps={calib_steps})")
    quant_graph = espdl_quantize_torch(**quant_kwargs)
    print(f"[ESP-PPQ] Exported {espdl_path} ({espdl_path.stat().st_size / 1024.0:.1f} KB)")

    executor = TorchExecutor(graph=quant_graph, device=ppq_device)

    # Calibrate theta on Validation patients using actual quantized execution
    _, val_norm_maes = infer_espdl_executor(executor, splits["val_norm"], device=ppq_device)
    mu = float(np.mean(val_norm_maes))
    sigma = float(np.std(val_norm_maes))

    if args.theta_mode == "roc" and len(splits["val_abn"]) > 0:
        _, val_abn_maes = infer_espdl_executor(executor, splits["val_abn"], device=ppq_device)
        y_val = np.concatenate([np.zeros(len(val_norm_maes)), np.ones(len(val_abn_maes))])
        s_val = np.concatenate([val_norm_maes, val_abn_maes])
        fpr, tpr, thresholds = roc_curve(y_val, s_val)
        theta = float(thresholds[int(np.argmax(tpr - fpr))])
    else:
        theta = mu + sigma

    print(f"\n[ESP-DL Calibration on Val] mu={mu:.5f} | sigma={sigma:.5f} | theta({args.theta_mode})={theta:.5f}")

    val_metrics = evaluate_espdl_split(executor, splits["val_norm"], splits["val_abn"], theta, device=ppq_device)
    val_metrics.pop("_norm_maes", None)
    val_metrics.pop("_abn_maes", None)

    test_metrics = evaluate_espdl_split(executor, splits["test_norm"], splits["test_abn"], theta, device=ppq_device)
    test_norm_maes = test_metrics.pop("_norm_maes")
    test_abn_maes = test_metrics.pop("_abn_maes")

    if len(test_norm_maes) > 0 and len(test_abn_maes) > 0:
        max_hist = float(max(np.percentile(test_abn_maes, 99), theta * 2.5, 0.15))
        bins = np.linspace(0.0, max_hist, 41)
        h_norm, _ = np.histogram(test_norm_maes, bins=bins)
        h_abn, _ = np.histogram(test_abn_maes, bins=bins)
        test_metrics["mae_histogram"] = {
            "bin_edges": [round(float(b), 5) for b in bins.tolist()],
            "normal_counts": [int(c) for c in h_norm.tolist()],
            "abnormal_counts": [int(c) for c in h_abn.tolist()],
        }

    print("\n=== Held-Out Test Patients (Icentia11k) Quantized ESP-DL Evaluation ===")
    print(
        f"ROC-AUC: {test_metrics['roc_auc']:.4f} | PR-AUC: {test_metrics['pr_auc']:.4f} | "
        f"Sens: {test_metrics['sensitivity']:.3f} | Spec: {test_metrics['specificity']:.3f} | "
        f"F1: {test_metrics['f1']:.3f}"
    )

    group_metrics = {}
    for gname, garr in sorted(splits["test_groups"].items()):
        _, gmaes = infer_espdl_executor(executor, garr, device=ppq_device)
        flagged = float(np.mean(gmaes > theta))
        group_metrics[gname] = {
            "count": int(len(gmaes)),
            "mae_mean": float(np.mean(gmaes)),
            "mae_std": float(np.std(gmaes)),
            "flagged_pct": round(flagged * 100.0, 2),
        }
        print(f"  Group {gname:<6} | Beats: {len(gmaes):5d} | MAE: {np.mean(gmaes):.5f} | Flagged (>theta): {flagged*100:5.1f}%")

    mitbih_metrics = None
    if args.eval_mitbih:
        print("\n=== Zero-Shot External Benchmark: MIT-BIH DS2 (22 Unseen Patients, 360->250 Hz) ===")
        mitbih_metrics = eval_espdl_mitbih_ds2(executor, args.mitbih_dir, theta, device=ppq_device)
        print(
            f"MIT-BIH DS2 -> Beats (N/Abn): {mitbih_metrics['n_normal']}/{mitbih_metrics['n_abnormal']} | "
            f"ROC-AUC: {mitbih_metrics['roc_auc']:.4f} | Sens: {mitbih_metrics['sensitivity']:.3f} | "
            f"Spec: {mitbih_metrics['specificity']:.3f}"
        )

    sample_overlays = {}
    if len(splits["test_norm"]) > 0:
        recon_n, mae_n = infer_espdl_executor(executor, splits["test_norm"][:1], device=ppq_device)
        sample_overlays["normal"] = {
            "input": [round(float(v), 4) for v in splits["test_norm"][0].tolist()],
            "recon": [round(float(v), 4) for v in recon_n[0].tolist()],
            "mae": float(mae_n[0]),
        }
    if len(splits["test_abn"]) > 0:
        recon_a, mae_a = infer_espdl_executor(executor, splits["test_abn"][:1], device=ppq_device)
        sample_overlays["abnormal"] = {
            "input": [round(float(v), 4) for v in splits["test_abn"][0].tolist()],
            "recon": [round(float(v), 4) for v in recon_a[0].tolist()],
            "mae": float(mae_a[0]),
        }

    header_path = out_dir / "espdl_model_config.h"
    export_espdl_header(espdl_path, header_path, mu, sigma, theta, args.quant_type)

    report_path = out_dir / "training_report_icentia_espdl.json"
    report_path.write_text(
        json.dumps(
            {
                "dataset": f"Icentia11k ({args.num_patients} patients, {args.segments_per_patient}x{args.window_sec}s @ 250 Hz)",
                "model": "CardioPatchConv1dAutoencoder (ESP-DL v3)",
                "quant_type": args.quant_type,
                "param_count": param_count,
                "espdl_bytes": espdl_path.stat().st_size,
                "history": history,
                "calibration": {"mu": mu, "sigma": sigma, "theta": theta},
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "test_by_group": group_metrics,
                "mitbih_ds2_zero_shot": mitbih_metrics,
                "sample_overlays": sample_overlays,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.export_csv_dir and splits["raw_strips"]:
        export_icentia_csvs(Path(args.export_csv_dir), splits["raw_strips"])

    print(f"\n[Export] {espdl_path}")
    print(f"[Export] {header_path}")
    print(f"[Export] {report_path}")
    print(f"Completed in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
