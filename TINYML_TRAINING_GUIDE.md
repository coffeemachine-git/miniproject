# TinyML ECG Model Training & Deployment Guide (ESP32-S3)

This guide explains how to train, quantize, calibrate, and validate a clinical-grade **INT8 TinyML** ECG anomaly detection or arrhythmia classification model using reputable public databases (PhysioNet), and deploy it cleanly onto the **ESP32-S3** in [`firmware/esp32s3_ecg_detector/`](firmware/esp32s3_ecg_detector/platformio.ini).

---

## 1. Reputable Public ECG Databases (PhysioNet)

All of the datasets below are peer-reviewed, open-access on [PhysioNet](https://physionet.org/), and programmatically downloadable in Python with the official `wfdb` package:

```powershell
pip install wfdb numpy scipy scikit-learn tensorflow tensorflow-model-optimization
```

| Database | PhysioNet ID | Scale & Sample Rate | Best Role in Training & Evaluation |
| :--- | :---: | :--- | :--- |
| **MIT-BIH Arrhythmia** | `mitdb` | 48 half-hour recordings (47 patients) @ `360 Hz`, beat-by-beat cardiologist annotations | Core arrhythmia benchmark (`N`, `V`/PVC, `A`/APB, `L`/`R` BBB, etc.) and AAMI inter-patient split |
| **MIT-BIH Atrial Fibrillation** | `afdb` | 25 long-term (10 hr) recordings @ `250 Hz` | Rhythm-level AFib training & validation (already matches CardioPatch `250 Hz`) |
| **MIT-BIH Normal Sinus Rhythm** | `nsrdb` | 18 long-term healthy recordings @ `128 Hz` | Expanding healthy morphology diversity for unsupervised autoencoders (reduces false alarms) |
| **MIT-BIH Noise Stress Test** | `nstdb` | Real `bw` (baseline wander), `ma` (muscle EMG), `em` (electrode motion) @ `360 Hz` | Injecting realistic ambulatory artifacts during training & validating the SQA gate |
| **PTB-XL** | `ptb-xl` | 21,799 12-lead 10 s ECGs (18,885 patients) @ `500 Hz` | Large-scale patient generalization (extract **Lead II** or **V2** to approximate chest-patch vectors) |
| **INCART 12-Lead Arrhythmia** | `incartdb` | 75 half-hour recordings @ `257 Hz` | External cross-dataset test set to verify zero overfitting to MIT-BIH |

Quick download test in Python:
```python
import wfdb
wfdb.dl_database("mitdb", "mitbih_data", records=["100"])
record = wfdb.rdrecord("mitbih_data/100")
ann = wfdb.rdann("mitbih_data/100", "atr")
```

---

## 2. Choosing the Best Runtime & Architecture for ESP32-S3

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

## 3. Step-by-Step Training Pipeline (and Critical Fixes Over Baseline)

Your repository already contains a baseline script at [`training/train_mitbih_tflite.py`](training/train_mitbih_tflite.py). To make a trained model perform reliably on real AD8232/ESP32-S3 hardware (rather than only on MIT-BIH test splits), follow these five steps:

### Step 1: Enforce Strict Inter-Patient Splitting (De Chazal / AAMI Standard)

Never split beats randomly or sequentially across mixed recordings—beats from the same patient will leak into both train and test, artificially inflating accuracy. Use the standard **AAMI inter-patient split** on `mitdb` (excluding the 4 paced records `102`, `104`, `107`, `217`):

- **`DS1` (Train + Validation — 22 patients):**
  ```python
  DS1_RECORDS = [
      "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
      "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"
  ]
  ```
- **`DS2` (Untouched Held-Out Test — 22 unseen patients):**
  ```python
  DS2_RECORDS = [
      "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
      "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"
  ]
  ```

For supervised classification, map MIT-BIH symbols to the **5 AAMI superclasses**:
- **`N` (Normal):** `N`, `L`, `R`, `e`, `j`
- **`S` (Supraventricular ectopic):** `A`, `a`, `J`, `S`
- **`V` (Ventricular ectopic):** `V`, `E`
- **`F` (Fusion):** `F`
- **`Q` (Unknown / unclassifiable):** `/`, `f`, `Q`

*(Note: [`training/train_mitbih_tflite.py`](training/train_mitbih_tflite.py) currently splits `x_norm` 80/20 sequentially rather than by patient ID—replace that with `DS1` vs `DS2` before publishing or deploying clinical numbers.)*

---

### Step 2: Match Firmware Causal 250 Hz DSP Bit-for-Bit

Currently [`training/train_mitbih_tflite.py`](training/train_mitbih_tflite.py) filters at `360 Hz` with **zero-phase** `scipy.signal.filtfilt(0.5–50 Hz)`. However, the ESP32-S3 firmware ([`dsp_pipeline.cpp`](firmware/esp32s3_ecg_detector/src/detector/dsp_pipeline.cpp)) runs at **`250 Hz`** with **causal** Direct Form II biquads (`50 Hz` notch $Q=12$ → `0.5 Hz` HPF → `40 Hz` LPF). Because causal IIR filters introduce phase lag that asymmetrically skews the QRS complex and ST/T wave, training on zero-phase `filtfilt` waveforms creates a train/inference mismatch!

**Match the firmware preprocessing exactly in Python:**
1. Resample each PhysioNet recording from its native rate (`360 Hz` in `mitdb`, `500 Hz` in `ptb-xl`) to **`250 Hz`** using `scipy.signal.resample_poly`.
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

1. **Train FP32 baseline first** (e.g., 25–30 epochs with Adam + early stopping on `DS1` validation patients).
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
2. Compute **ROC / Precision-Recall** curves across `DS1` validation patients (normal vs abnormal beats) to select the operating threshold $\theta$ that balances sensitivity against false alarms per hour.
3. Freeze $\theta$ and evaluate **once** on the untouched **`DS2`** patients, reporting:
   - Per-class **Sensitivity, Specificity, Precision, Macro-F1**
   - **False Alarm Rate** (normal beats incorrectly routed to `RETAIN`)
   - **On-device Inference Latency (ms)** and **Peak SRAM / Flash**

---

### Step 5: Hardware-in-the-Loop Validation on ESP32-S3 via Phone BLE

After flashing your retrained weights to the ESP32-S3 (`pio run -e esp32s3_patch -t upload`):

1. Export 30–60 second strips from unseen **`DS2`** test records (resampled to `250 Hz`, scaled in **mV**, 1 value per line) as `.csv` files.
2. Open the CardioPatch mobile web app, pair over BLE to **`CardioPatch-S3`**, go to **Device → Phone → ESP32 Test Data (BLE) → CSV File**, and load a `DS2` `.csv` strip.
3. Tap **Start Streaming → ESP32** and monitor the **Live** tab, **Alerts** tab, and USB Serial (`115200` baud) to confirm on-chip MAE, Core 1 inference latency, and `RETAIN` / `DEFER` / `SUPPRESS` decisions match your offline Python INT8 evaluation.
