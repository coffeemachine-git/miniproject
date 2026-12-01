# TinyML ECG Model Training & Deployment Guide (ESP32-S3)

This guide explains how to train, quantize, calibrate, and validate a clinical-grade **INT8 TinyML** ECG anomaly detection or arrhythmia classification model using modern, large-scale public databases (PhysioNet), and deploy it cleanly onto the **ESP32-S3** in [`firmware/esp32s3_ecg_detector/`](firmware/esp32s3_ecg_detector/platformio.ini).

---

## 1. Choosing Reputable Modern ECG Databases (PhysioNet)

Historically, tutorials default to the 1970s **MIT-BIH Arrhythmia Database (`mitdb`)**. For a real 2026 wearable chest patch, modern large-cohort PhysioNet datasets generalize far better.

```powershell
pip install wfdb pandas numpy scipy scikit-learn tensorflow tensorflow-model-optimization
```

### Modern Primary Training Databases

| Database | Year | Scale & Rate | Hardware Match | Best Role in CardioPatch |
| :--- | :---: | :--- | :--- | :--- |
| **[Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/)** (`icentia11k-continuous-ecg`) | 2020 | **11,000 patients**, ~2.7 B beats @ **`250 Hz`** | **Single-lead ambulatory chest patch** (CardioSTAT) | **#1 primary training set.** Native `250 Hz`, real chest-patch morphology, beat-level (`N`, `PAC`, `PVC`) + rhythm (`NSR`, `AFib`, `AFlutter`) labels. Download a **100–500 patient subset** rather than the full multi-hundred-GB archive. |
| **[PTB-XL](https://physionet.org/content/ptb-xl/)** (`ptb-xl`) | 2020 | **21,799 ECGs**, **18,885 patients** @ `500 Hz` / `100 Hz` | Clinical 12-lead (extract **Lead II** or **V2**) | **Best lightweight download (~1.7 GB).** Clean official 10-fold patient-disjoint splits; ideal for training an autoencoder's normal (`NORM`) baseline across thousands of unique hearts. |
| **[Chapman-Shaoxing + Ningbo](https://physionet.org/content/ecg-arrhythmia/)** (`ecg-arrhythmia`) | 2022 | **45,152 patients**, 10 s 12-lead @ `500 Hz` | Clinical 12-lead | Huge rhythm & arrhythmia diversity (60+ SNOMED-CT labels) for multi-class pre-training. |
| **[PhysioNet/CinC 2017](https://physionet.org/content/challenge-2017/)** (`challenge-2017`) | 2017 | **8,528 recordings** (9–60 s) @ `300 Hz` | **Single-lead wearable/handheld** (AliveCor) | Real noisy single-lead recordings labeled `Normal`, `AFib`, `Other`, and `Noisy`. |
| **[MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/)** (`mimic-iv-ecg`) | 2023 | **800,035 ECGs**, **161,352 patients** @ `500 Hz` | Clinical 12-lead (ICU/ED) | Largest open clinical ECG corpus for large-scale representation learning. |
| **[BUT QDB](https://physionet.org/content/butqdb/)** (`butqdb`) | 2020 | Continuous single-lead @ `1000 Hz` | **Wearable chest ECG** | Labeled specifically for **3-class Signal Quality Assessment (SQA)** under real daily movement. |

### Why MIT-BIH (`mitdb`) Alone Is Not Enough (and How to Use It Properly)

- **Only 47 unique patients** (48 half-hour records from 1975–1979; records `201` and `202` come from the same subject) recorded on analog Del Mar Avionics magnetic tape cassettes.
- **Severe patient concentration:** Several arrhythmia classes come mostly from 1–3 individuals, so models trained solely on `mitdb` tend to memorize patient-specific QRS shapes rather than generalizable pathology.
- **Proper role today:** Treat **MIT-BIH (`DS2`)** as the **"MNIST of ECG"**—an **unseen zero-shot external benchmark** to verify that a model trained on **Icentia11k** or **PTB-XL** still detects classic arrhythmias without overfitting. Pair it with **`nstdb`** (MIT-BIH Noise Stress Test: `bw`, `ma`, `em`) for realistic motion/EMG noise augmentation and **`incartdb`** (75 records @ `257 Hz`) for additional cross-dataset testing.

### Quick Loaders for Recommended Datasets

#### Option A — Pull a Manageable Subset of Icentia11k (Native `250 Hz` Chest Patch)
```python
import wfdb

# Download just a small patient subset (e.g. first 50 segments from p00000..p00049)
# instead of pulling the full multi-hundred-GB archive:
records = [f"p00/p000{i:02d}/p000{i:02d}_s00" for i in range(20)]
for rec in records:
    rec_dir, rec_name = rec.rsplit("/", 1)
    wfdb.dl_database("icentia11k-continuous-ecg", f"icentia_sub/{rec_dir}", records=[rec_name])

sig = wfdb.rdrecord("icentia_sub/p00/p00000/p00000_s00")  # Already 250 Hz!
ann = wfdb.rdann("icentia_sub/p00/p00000/p00000_s00", "atr")
```

#### Option B — Load PTB-XL Lead II (Exact `2:1` Decimation `500 Hz → 250 Hz`)
```python
import pandas as pd
import wfdb
from scipy.signal import decimate

# Download PTB-XL metadata + 500 Hz records (~1.7 GB total for full dataset)
meta = pd.read_csv("ptbxl/ptbxl_database.csv", index_col="ecg_id")
# Official patient-disjoint folds: folds 1-8 train, fold 9 val, fold 10 held-out test
train_meta = meta[meta.strat_fold <= 8]

rec = wfdb.rdrecord("ptbxl/" + train_meta.iloc[0].filename_hr)
lead_ii_500hz = rec.p_signal[:, rec.sig_name.index("II")]
lead_ii_250hz = decimate(lead_ii_500hz, 2, zero_phase=False)  # 500 Hz -> 250 Hz
```

---

## 2. Why `250 Hz` Instead of `360 Hz` on the ESP32-S3?

Even though `mitdb` is sampled at `360 Hz`, keeping CardioPatch at **`250 Hz`** is the right engineering choice for a battery-powered BLE wearable:

1. **Zero Clinical Loss:** Diagnostic ambulatory ECG lives inside **`0.5–40 Hz`** (matching `lpf40_` in [`dsp_pipeline.cpp`](firmware/esp32s3_ecg_detector/src/detector/dsp_pipeline.cpp)). By Nyquist, `250 Hz` resolves up to `125 Hz` (>3× the cutoff), and every beat is resampled to a fixed **`300`-point** vector before inference anyway. (`360 Hz` was chosen in the 1970s only as a clean multiple of 60 Hz US mains.)
2. **Exact Integer Timing:** `1,000,000 / 250 = 4000 µs` exact sample tick (`ECG_SAMPLE_PERIOD_US` in [`ecg_config.h`](firmware/esp32s3_ecg_detector/src/detector/ecg_config.h)) and `25` samples = an exact `100 ms` (`10 Hz`) BLE burst. `360 Hz` yields `2777.78 µs`, causing integer timer drift against the phone injector.
3. **44% Lower BLE & CPU Load:** `360 / 250 = 1.44×` more samples/sec would add 44% more BLE radio notifications and Core 0 DSP work with no accuracy gain.
4. **Native Alignment:** `250 Hz` matches **Icentia11k (`250 Hz`)** and **MIT-BIH AFib (`250 Hz`)** natively, divides **PTB-XL / Chapman / MIMIC-IV (`500 Hz`)** cleanly by `2`, and has an exact `5` samples/cycle at `50 Hz` mains. Only legacy `mitdb` (`360 Hz`) needs `scipy.signal.resample_poly(sig, 25, 36)` once offline during preprocessing.

---

## 3. Choosing the Best Runtime & Architecture for ESP32-S3

The **ESP32-S3** (dual-core Xtensa LX7 @ 240 MHz) includes **PIE vector/SIMD instructions** that accelerate INT8 convolutions and dense MACs by **4–10×** when using Espressif-optimized kernels.

### Inference Runtime Comparison

| Runtime | Toolchain Flow | RAM / Flash Overhead | Best Use Case |
| :--- | :--- | :--- | :--- |
| **ESP-DL (`espressif/esp-dl`)** | PyTorch → ONNX → `esp-ppq` (INT8/INT16) → `.espdl` | Lowest latency on S3 via PIE SIMD; moderate C++ integration | Switching to a **1D-CNN** or **1D-Conv Autoencoder** for maximum throughput |
| **LiteRT Micro / TFLite Micro + `esp-nn`** (`espressif/esp-tflite-micro`) | Keras/TF (or PyTorch via `ai-edge-torch`) → INT8 `.tflite` → C array | ~40–80 KB static tensor arena SRAM + runtime | Standard portable `.tflite` deployment with `esp-nn` PIE acceleration |
| **Direct C++ INT8 Engine** ([`autoencoder_int8.cpp`](firmware/esp32s3_ecg_detector/src/detector/autoencoder_int8.cpp)) | Node.js or Python QAT → [`model_weights.h`](firmware/esp32s3_ecg_detector/src/detector/model_weights.h) + [`model_weights.json`](testbench/model_weights.json) | **~2.4 KB SRAM**, **~175.5 KB `PROGMEM` Flash**, zero framework dependencies | Drop-in retraining for the existing CardioPatch firmware with no runtime changes |

### Model Architecture Trade-Offs

- **Dense Autoencoder (Current Firmware: `300 → 300 → 128 → 32 → 32 → 128 → 300`):**
  - Trained **only on normal beats (`N`)**; anomalies produce elevated reconstruction MAE (`> θ`).
  - Great for detecting *unseen* pathologies, but fully connected layers are sensitive to slight R-peak alignment jitter (`±2–4` samples).
- **Depthwise-Separable 1D-CNN (Recommended Upgrade for Classification or Conv-AE):**
  - A compact 1D-CNN (either a 1D-Conv Autoencoder or a supervised **5-class AAMI beat classifier**: `N`, `S`, `V`, `F`, `Q`) typically compresses to **20–45 KB INT8**, runs in **<3–5 ms** on ESP32-S3 with `esp-nn`/`esp-dl`, and is far more invariant to R-peak timing jitter and baseline shifts.

---

## 4. Step-by-Step Training Pipeline (and Critical Fixes Over Baseline)

The repository includes a baseline script at [`training/train_mitbih_tflite.py`](training/train_mitbih_tflite.py). To make a trained model perform reliably on real AD8232/ESP32-S3 hardware, follow these five steps:

### Step 1: Enforce Strict Patient-Disjoint Splits

Never split beats randomly or sequentially across mixed recordings—beats from the same patient will leak into both train and test.

- **PTB-XL:** Use the official `strat_fold` column (`1–8` train, `9` validation, `10` test).
- **Icentia11k:** Split strictly by **patient ID directory** (e.g., 70% train patients / 15% val patients / 15% test patients).
- **MIT-BIH External Benchmark (De Chazal / AAMI split, excluding paced `102, 104, 107, 217`):**
  - `DS1` (22 patients): `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`
  - `DS2` (22 held-out patients): `100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`
- **5-Class AAMI Superclass Mapping (for classifiers):**
  - `N`: `N, L, R, e, j` | `S`: `A, a, J, S` | `V`: `V, E` | `F`: `F` | `Q`: `/, f, Q`

---

### Step 2: Match Firmware Causal 250 Hz DSP Bit-for-Bit

[`training/train_mitbih_tflite.py`](training/train_mitbih_tflite.py) currently filters at `360 Hz` with **zero-phase** `scipy.signal.filtfilt(0.5–50 Hz)`. However, the ESP32-S3 firmware ([`dsp_pipeline.cpp`](firmware/esp32s3_ecg_detector/src/detector/dsp_pipeline.cpp)) runs at **`250 Hz`** with **causal** Direct Form II biquads (`50 Hz` notch $Q=12$ → `0.5 Hz` HPF → `40 Hz` LPF). Because causal IIR filters introduce phase lag that asymmetrically skews the QRS complex and ST/T wave, training on zero-phase `filtfilt` waveforms creates a train/inference mismatch!

**Match the firmware preprocessing exactly in Python:**
1. Resample each PhysioNet recording to **`250 Hz`** (`decimate(..., 2)` for `500 Hz`, `resample_poly(sig, 25, 36)` for `360 Hz`, native for `Icentia11k` / `afdb`).
2. Apply **causal** `scipy.signal.lfilter` using the exact bilinear-transform biquad coefficients from [`dsp_pipeline.cpp`](firmware/esp32s3_ecg_detector/src/detector/dsp_pipeline.cpp):

```python
import math
import numpy as np
from scipy.signal import lfilter

def biquad_notch(fs=250.0, f0=50.0, q=12.0):
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([1.0 / a0, (-2.0 * cosw) / a0, 1.0 / a0])
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0])
    return b, a

def biquad_hpf(fs=250.0, fc=0.5, q=0.70710678):
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 + cosw) / (2.0 * a0), -(1.0 + cosw) / a0, (1.0 + cosw) / (2.0 * a0)])
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0])
    return b, a

def biquad_lpf(fs=250.0, fc=40.0, q=0.70710678):
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - cosw) / (2.0 * a0), (1.0 - cosw) / a0, (1.0 - cosw) / (2.0 * a0)])
    a = np.array([1.0, (-2.0 * cosw) / a0, (1.0 - alpha) / a0])
    return b, a

def firmware_dsp_filter(sig_250hz):
    b_n, a_n = biquad_notch(250.0, 50.0, 12.0)
    b_h, a_h = biquad_hpf(250.0, 0.5)
    b_l, a_l = biquad_lpf(250.0, 40.0)
    x = lfilter(b_n, a_n, sig_250hz)
    x = lfilter(b_h, a_h, x)
    x = lfilter(b_l, a_l, x)
    return x
```

3. Segment R-to-R intervals (`50–625` samples at `250 Hz`), linearly resample (`np.interp`) to **`300` points**, and min-max normalize to **`[0.0, 1.0]`** (matching `extractSegment()` in [`dsp_pipeline.cpp`](firmware/esp32s3_ecg_detector/src/detector/dsp_pipeline.cpp)).
4. **Add AD8232 domain-shift augmentation (train set only):**
   - Random R-peak shift (`±3` samples) to mimic Pan-Tompkins peak-refinement jitter.
   - Mix mild `nstdb` (`ma`/`bw`) noise at `12–24 dB` SNR so real chest-pad movement does not trigger false positives.

---

### Step 3: Quantization-Aware Training (QAT) & INT8 Export

1. **Train FP32 baseline first** (e.g., 25–30 epochs with Adam + early stopping on your validation patients).
2. **Fine-tune with QAT** (10 epochs at `3e-4` learning rate) so weights adapt to 8-bit discretization before export.
3. **Representative Dataset Calibration:**
   - Include **both** normal and abnormal beats in `rep_dataset()` when converting to `.tflite` INT8 (`OpsSet.TFLITE_BUILTINS_INT8`). If you calibrate only on normal beats, high-amplitude ectopic beats (PVCs/VTach) can clip internal activations.
4. **Choose Export Target:**
   - **Drop-in for current firmware:** Quantize each layer symmetrically (`scale = max(|W|) / 127`, `qW = round(W / scale) ∈ [-127, 127]`) and generate [`model_weights.h`](firmware/esp32s3_ecg_detector/src/detector/model_weights.h) + [`model_weights.json`](testbench/model_weights.json) (use [`training/train_int8_autoencoder.mjs`](training/train_int8_autoencoder.mjs) as the exact schema template).
   - **TFLite Micro / ESP-DL:** Export `.tflite` / `.espdl` and serialize as `alignas(16) const unsigned char ...[]`.

---

### Step 4: Calibrate & Benchmark on the *Actual* INT8 Model

Never tune your threshold $\theta$ using the Keras float/fake-quantized graph alone (as [`train_mitbih_tflite.py`](training/train_mitbih_tflite.py) currently does with `qat_model.predict()`). Always:

1. Run inference with the **actual exported INT8 model** (`tf.lite.Interpreter` for `.tflite`, `esp-ppq` executor for `.espdl`, or `testbench/run_benchmarks.mjs` for `model_weights.json`).
2. Compute **ROC / Precision-Recall** curves across validation patients (normal vs abnormal beats) to select the operating threshold $\theta$ that balances sensitivity against false alarms per hour.
3. Freeze $\theta$ and evaluate **once** on your unseen test patients (e.g., held-out **Icentia11k / PTB-XL fold 10** plus zero-shot **MIT-BIH `DS2`**), reporting:
   - Per-class **Sensitivity, Specificity, Precision, Macro-F1**
   - **False Alarm Rate** (normal beats incorrectly routed to `RETAIN`)
   - **On-device Inference Latency (ms)** and **Peak SRAM / Flash**

---

### Step 5: Hardware-in-the-Loop Validation on ESP32-S3 via Phone BLE

After flashing your retrained weights to the ESP32-S3 (`pio run -e esp32s3_patch -t upload`):

1. Export 30–60 second strips from unseen test patients (e.g., held-out `Icentia11k` or `MIT-BIH DS2`, at `250 Hz`, scaled in **mV**, 1 value per line) as `.csv` files.
2. Open the CardioPatch mobile web app, pair over BLE to **`CardioPatch-S3`**, go to **Device → Phone → ESP32 Test Data (BLE) → CSV File**, and load a `.csv` strip.
3. Tap **Start Streaming → ESP32** and monitor the **Live** tab, **Alerts** tab, and USB Serial (`115200` baud) to confirm on-chip MAE, Core 1 inference latency, and `RETAIN` / `DEFER` / `SUPPRESS` decisions match your offline Python INT8 evaluation.

---

## 5. Run Phase 3 Training Now (Google Colab or Local CLI)

The ready-to-run **PTB-XL QAT INT8 trainer** ([`training/train_ptbxl_int8.py`](training/train_ptbxl_int8.py)) implements the entire pipeline above—official `strat_fold` patient splits (Folds 1–8 / 9 / 10), firmware-matched causal 250 Hz biquads, PyTorch FP32 → symmetric INT8 QAT, Fold 9 ROC calibration, zero-shot MIT-BIH `DS2` validation, and direct export to `model_weights.h`, `model_weights.json`, and Fold 10 Phone BLE `.csv` strips.

### Option A — One-Click Training on Google Colab (Recommended, Free T4 GPU)

Choose either dataset/backend:
- **Icentia11k (250 Hz Chest Patch, Streaming + Google Drive Cache) → ESP-DL v3 1D-CNN (Closest Match to CardioPatch):**
  - [Launch `CardioPatch_Icentia11k_ESPDL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb) (file: [`training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb`](training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb))
  - Streams a patient-disjoint subset (`200` patients by default, configurable) directly from PhysioNet via `wfdb` (no 250+ GB download needed) and saves the compact `.npz` beat cache + `.espdl` / `espdl_model_config.h` / `.csv` artifacts to your Google Drive.
- **PTB-XL (~1.7 GB Download) → ESP-DL v3 1D-CNN Autoencoder (PIE SIMD accelerated, `.espdl` + `espdl_model_config.h`):**
  - [Launch `CardioPatch_PTBXL_ESPDL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_PTBXL_ESPDL_Colab.ipynb) (file: [`training/CardioPatch_PTBXL_ESPDL_Colab.ipynb`](training/CardioPatch_PTBXL_ESPDL_Colab.ipynb))
  - Uses [`training/train_ptbxl_espdl.py`](training/train_ptbxl_espdl.py) + `esp-ppq` (`espdl_quantize_torch`) to quantize a compact 1D-CNN autoencoder for `target="esp32s3"`.
  - Deploy (either ESP-DL notebook): copy `espdl_model_config.h` → [`firmware/esp32s3_ecg_detector/src/detector/espdl_model_config.h`](firmware/esp32s3_ecg_detector/src/detector/), clone `espressif/esp-dl` into `firmware/esp32s3_ecg_detector/components/esp-dl`, and flash `pio run -e esp32s3_espdl -t upload`.
- **Direct C++ INT8 Dense Autoencoder (`model_weights.h` + `model_weights.json`, zero extra components):**
  - [Launch `CardioPatch_PTBXL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_PTBXL_Colab.ipynb) (file: [`training/CardioPatch_PTBXL_Colab.ipynb`](training/CardioPatch_PTBXL_Colab.ipynb))
  - Deploy: copy `model_weights.h` → [`firmware/esp32s3_ecg_detector/src/detector/model_weights.h`](firmware/esp32s3_ecg_detector/src/detector/model_weights.h) and `model_weights.json` → [`testbench/model_weights.json`](testbench/model_weights.json), then run `node testbench/run_benchmarks.mjs` and `pio run -e esp32s3_patch -t upload`.

### Option B — Local Python CLI
```powershell
pip install torch wfdb scipy scikit-learn pandas onnx onnxscript
pip install git+https://github.com/espressif/esp-ppq.git

# ESP-DL 1D-CNN (.espdl + espdl_model_config.h):
python training/train_ptbxl_espdl.py `
  --ptbxl-dir path/to/ptb-xl-1.0.3 `
  --out-dir artifacts_espdl `
  --quant-type w8a8 `
  --eval-mitbih `
  --export-csv-dir artifacts_espdl/phone_test_csvs

# OR Direct C++ Dense INT8 (model_weights.h + model_weights.json):
python training/train_ptbxl_int8.py `
  --ptbxl-dir path/to/ptb-xl-1.0.3 `
  --out-dir artifacts_ptbxl `
  --eval-mitbih `
  --export-csv-dir artifacts_ptbxl/phone_test_csvs
```
