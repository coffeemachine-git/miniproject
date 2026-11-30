"""
PTB-XL Clinical ECG -> Firmware-Matched Causal 250 Hz DSP -> ESP-DL v3 1D-CNN Autoencoder Trainer

Trains a compact Depthwise/1D-CNN Autoencoder tailored for Espressif ESP-DL v3 (PIE SIMD)
on the ESP32-S3, quantizes it with ESP-PPQ (`espdl_quantize_torch`), evaluates true quantized
accuracy via `esp_ppq.TorchExecutor`, and exports:
  1. cardiopatch_ecg_cnn_s3.espdl  (Native ESP-DL v3 FlatBuffer binary)
  2. espdl_model_config.h          (C++ header with calibrated threshold + aligned byte array)
  3. training_report_espdl.json    (Loss curves, ROC, MAE histogram, Fold 10 & MIT-BIH DS2 metrics)
  4. Optional Fold 10 250 Hz mV .csv strips for Phone -> ESP32 BLE CSV testing
"""

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ptbxl_int8 import (  # noqa: E402
    MITBIH_ABNORMAL_SYMS,
    MITBIH_DS2_RECORDS,
    SEG_LEN,
    export_phone_test_csvs,
    firmware_dsp_filter,
    load_ptbxl_splits,
)


# ============================================================================
# 1. ESP-DL Friendly 1D-CNN Autoencoder ([B, 1, 300] -> [B, 1, 300])
# ============================================================================
class CardioPatchConv1dAutoencoder(nn.Module):
    """
    Lightweight 1D-CNN Autoencoder using only ESP-DL PIE-accelerated ops:
      Conv1d + ReLU + Upsample(nearest) + Sigmoid
    Bottleneck: [B, 2, 25] = 50 latent features (6x compression of 300-sample beat).
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),   # -> [B, 16, 150]
            nn.ReLU(),
            nn.Conv1d(16, 24, kernel_size=5, stride=3, padding=2),  # -> [B, 24, 50]
            nn.ReLU(),
            nn.Conv1d(24, 16, kernel_size=5, stride=2, padding=2),  # -> [B, 16, 25]
            nn.ReLU(),
            nn.Conv1d(16, 2, kernel_size=3, stride=1, padding=1),   # -> [B, 2, 25]
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, stride=1, padding=1),   # -> [B, 16, 25]
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),            # -> [B, 16, 50]
            nn.Conv1d(16, 24, kernel_size=5, stride=1, padding=2),  # -> [B, 24, 50]
            nn.ReLU(),
            nn.Upsample(scale_factor=3, mode="nearest"),            # -> [B, 24, 150]
            nn.Conv1d(24, 16, kernel_size=5, stride=1, padding=2),  # -> [B, 16, 150]
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),            # -> [B, 16, 300]
            nn.Conv1d(16, 1, kernel_size=7, stride=1, padding=3),   # -> [B, 1, 300]
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class Conv1dBeatDataset(Dataset):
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
        t = torch.from_numpy(x).unsqueeze(0)  # [1, 300]
        return t, t


# ============================================================================
# 2. Quantized ESP-PPQ Executor Inference & Evaluation
# ============================================================================
def infer_espdl_executor(executor, segs: np.ndarray, device: str, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    if len(segs) == 0:
        return np.zeros((0, SEG_LEN), dtype=np.float32), np.zeros(0, dtype=np.float32)

    recons = []
    maes = []
    with torch.no_grad():
        for start in range(0, len(segs), batch_size):
            batch_np = segs[start : start + batch_size]
            xb = torch.from_numpy(batch_np).unsqueeze(1).to(device)  # [B, 1, 300]
            out = executor(xb)
            if isinstance(out, (list, tuple)):
                out = out[0]
            out_np = out.detach().cpu().numpy().squeeze(1).astype(np.float32)
            recons.append(out_np)
            maes.append(np.mean(np.abs(batch_np - out_np), axis=1))

    return np.concatenate(recons, axis=0), np.concatenate(maes, axis=0)


def evaluate_espdl_split(executor, norm_segs: np.ndarray, abn_segs: np.ndarray, theta: float, device: str) -> dict:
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

    _, norm_maes = infer_espdl_executor(executor, norm_segs, device=device)
    _, abn_maes = infer_espdl_executor(executor, abn_segs, device=device)

    y_true = np.concatenate([np.zeros(len(norm_maes), dtype=np.int32), np.ones(len(abn_maes), dtype=np.int32)])
    scores = np.concatenate([norm_maes, abn_maes])
    y_pred = (scores > theta).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / max(1, tn + fp)
    sens = tp / max(1, tp + fn)
    fpr_arr, tpr_arr, _ = roc_curve(y_true, scores)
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


def eval_espdl_mitbih_ds2(executor, mitbih_dir: str, theta: float, device: str) -> dict:
    import wfdb

    os.makedirs(mitbih_dir, exist_ok=True)
    norm_segs, abn_segs = [], []
    xp_out = np.linspace(0.0, 1.0, SEG_LEN)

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
    res = evaluate_espdl_split(executor, x_n, x_a, theta, device=device)
    res.pop("_norm_maes", None)
    res.pop("_abn_maes", None)
    return res


# ============================================================================
# 3. C++ Embedded .espdl Header & Report Exporter
# ============================================================================
def export_espdl_header(espdl_path: Path, header_path: Path, mu: float, sigma: float, theta: float, quant_type: str):
    data = espdl_path.read_bytes()
    lines = [
        "#pragma once",
        "// Auto-generated by training/train_ptbxl_espdl.py (ESP-DL v3 + ESP-PPQ)",
        f"// Model: 1D-CNN Autoencoder ([1, 1, 300] -> [1, 1, 300]), quant={quant_type}",
        f"// Size: {len(data)} bytes ({len(data) / 1024.0:.1f} KB)",
        "#include <stdint.h>",
        "",
        f"static constexpr int   ESPDL_INPUT_LEN      = {SEG_LEN};",
        f"static constexpr float ESPDL_NORM_MAE_MU    = {mu:.7f}f;",
        f"static constexpr float ESPDL_NORM_MAE_SIGMA = {sigma:.7f}f;",
        f"static constexpr float ESPDL_DEFAULT_THETA  = {theta:.7f}f;",
        f"static constexpr unsigned int cardiopatch_ecg_cnn_s3_espdl_len = {len(data)};",
        "",
        "alignas(16) const uint8_t cardiopatch_ecg_cnn_s3_espdl[] = {",
    ]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append("  " + chunk + ("," if i + 16 < len(data) else ""))
    lines.append("};")
    lines.append("")
    header_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# 4. Main Training & ESP-PPQ Quantization Entrypoint
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train PTB-XL 1D-CNN Autoencoder and export .espdl via ESP-PPQ")
    parser.add_argument("--ptbxl-dir", required=True, help="Path to extracted PTB-XL directory")
    parser.add_argument("--out-dir", default="artifacts_espdl", help="Output directory")
    parser.add_argument("--leads", nargs="+", default=["II"], help="ECG leads to extract (default: II)")
    parser.add_argument("--epochs", type=int, default=30, help="FP32 training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial AdamW learning rate")
    parser.add_argument("--quant-type", choices=["w8a8", "w8a16", "w16a16"], default="w8a8", help="ESP-PPQ quantization scheme")
    parser.add_argument("--calib-batches", type=int, default=64, help="Calibration batches (32 samples/batch)")
    parser.add_argument("--theta-mode", choices=["roc", "sigma"], default="roc", help="Threshold calibration rule on Fold 9")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on PTB-XL records for quick smoke tests")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)), help="Parallel DSP workers")
    parser.add_argument("--eval-mitbih", action="store_true", help="Zero-shot evaluation on MIT-BIH DS2")
    parser.add_argument("--mitbih-dir", default="mitbih_ds2_data", help="MIT-BIH cache directory")
    parser.add_argument("--export-csv-dir", default=None, help="Optional dir for Fold 10 250 Hz mV CSVs")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from esp_ppq import TorchExecutor
    from esp_ppq.api import espdl_quantize_torch

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Training on {train_device} | Quantization target: esp32s3 ({args.quant_type})")

    splits = load_ptbxl_splits(args.ptbxl_dir, args.leads, args.max_records, args.workers)
    if len(splits["train_norm"]) == 0 or len(splits["val_norm"]) == 0:
        raise RuntimeError("Insufficient PTB-XL beats extracted. Check --ptbxl-dir and lead selection.")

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
            print(f"[FP32] Epoch {epoch:02d}/{args.epochs} | Train MAE: {tr_mae:.5f} | Fold-9 NORM MAE: {va_mae:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model_cpu = model.cpu().eval()

    # Build deterministic mixed calibration set (Fold 9 Normal + Abnormal) so activation scales cover ectopy
    rng = np.random.default_rng(args.seed)
    n_cal_half = min(1024, len(splits["val_norm"]))
    idx_n = rng.choice(len(splits["val_norm"]), size=n_cal_half, replace=False)
    cal_parts = [splits["val_norm"][idx_n]]
    if len(splits["val_abn"]) > 0:
        a_cal_n = min(1024, len(splits["val_abn"]))
        idx_a = rng.choice(len(splits["val_abn"]), size=a_cal_n, replace=False)
        cal_parts.append(splits["val_abn"][idx_a])
    cal_arr = np.concatenate(cal_parts, axis=0)
    cal_tensor = torch.from_numpy(cal_arr).unsqueeze(1)  # [N, 1, 300]
    calib_loader = DataLoader(TensorDataset(cal_tensor), batch_size=32, shuffle=False)
    calib_steps = min(args.calib_batches, max(1, len(calib_loader)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    # Calibrate theta on Fold 9 using quantized ESP-DL execution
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

    print(f"\n[ESP-DL Calibration on Fold 9] mu={mu:.5f} | sigma={sigma:.5f} | theta({args.theta_mode})={theta:.5f}")

    fold9_metrics = evaluate_espdl_split(executor, splits["val_norm"], splits["val_abn"], theta, device=ppq_device)
    fold9_metrics.pop("_norm_maes", None)
    fold9_metrics.pop("_abn_maes", None)

    fold10_metrics = evaluate_espdl_split(executor, splits["test_norm"], splits["test_abn"], theta, device=ppq_device)
    test_norm_maes = fold10_metrics.pop("_norm_maes")
    test_abn_maes = fold10_metrics.pop("_abn_maes")

    if len(test_norm_maes) > 0 and len(test_abn_maes) > 0:
        max_hist = float(max(np.percentile(test_abn_maes, 99), theta * 2.5, 0.15))
        bins = np.linspace(0.0, max_hist, 41)
        h_norm, _ = np.histogram(test_norm_maes, bins=bins)
        h_abn, _ = np.histogram(test_abn_maes, bins=bins)
        fold10_metrics["mae_histogram"] = {
            "bin_edges": [round(float(b), 5) for b in bins.tolist()],
            "normal_counts": [int(c) for c in h_norm.tolist()],
            "abnormal_counts": [int(c) for c in h_abn.tolist()],
        }

    print("\n=== Fold 10 (Unseen Patients) Quantized ESP-DL Evaluation ===")
    print(
        f"ROC-AUC: {fold10_metrics['roc_auc']:.4f} | PR-AUC: {fold10_metrics['pr_auc']:.4f} | "
        f"Sens: {fold10_metrics['sensitivity']:.3f} | Spec: {fold10_metrics['specificity']:.3f} | "
        f"F1: {fold10_metrics['f1']:.3f}"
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
        print(f"  Group {gname:<8} | Beats: {len(gmaes):5d} | MAE: {np.mean(gmaes):.5f} | Flagged (>theta): {flagged*100:5.1f}%")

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

    report_path = out_dir / "training_report_espdl.json"
    report_path.write_text(
        json.dumps(
            {
                "model": "CardioPatchConv1dAutoencoder (ESP-DL v3)",
                "quant_type": args.quant_type,
                "param_count": param_count,
                "espdl_bytes": espdl_path.stat().st_size,
                "history": history,
                "calibration": {"mu": mu, "sigma": sigma, "theta": theta},
                "fold9_val": fold9_metrics,
                "fold10_test": fold10_metrics,
                "fold10_by_group": group_metrics,
                "mitbih_ds2_zero_shot": mitbih_metrics,
                "sample_overlays": sample_overlays,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.export_csv_dir:
        export_phone_test_csvs(Path(args.export_csv_dir), splits["fold10_sample_records"])

    print(f"\n[Export] {espdl_path}")
    print(f"[Export] {header_path}")
    print(f"[Export] {report_path}")
    print(f"Completed in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
