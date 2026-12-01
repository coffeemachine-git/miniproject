# CardioPatch — Wearable ESP32 ECG Monitor & On-Device TinyML Anomaly Detector

**CardioPatch** is an end-to-end wearable single-lead chest ECG monitoring and arrhythmia detection system built around an **ESP32 / ESP32-S3** microcontroller, **BLE 5.0 binary GATT telemetry**, an **on-device INT8-quantized DNN autoencoder**, a **Signal Quality Assessment (SQA) gate**, **3-way statistical alarm triage**, a **mobile Web Bluetooth companion app**, and a **hardware-free Node.js test bench**.

Because you often want to flash and validate real on-device ESP32 firmware before wiring analog electrodes, the firmware and mobile web app also support **Phone → ESP32 BLE ECG Injection (BLE Hardware-in-the-Loop)**: your phone streams 250 Hz synthetic rhythms or custom CSV ECG waveforms directly into the ESP32 over BLE, and the ESP32 executes its full real-time DSP, SQA, Pan-Tompkins, TinyML/template anomaly detection, and triage pipeline on-chip before notifying the results back to your phone.

---

## 1. System Architecture & Operating Modes

```text
  PHYSICAL WEARABLE MODE (AD8232 / MAX30003)              PHONE -> ESP32 BLE TEST MODE (NO SENSOR NEEDED)
  ------------------------------------------              ------------------------------------------------
  Ag/AgCl Chest Pads -> AD8232 AFE (3.3V)                 Phone Web App (web/index.html -> Device Tab)
        | (Analog 0-3.3V + LO+/LO-)                             | 10-rhythm EcgSynthesizer OR 250 Hz CSV
        v                                                       | BLE Write: Opcode 0x05 (select BLE source)
  GPIO4 / GPIO34 (12-bit SAR ADC @ 250 Hz)                      | BLE Write: Opcode 0x06 (25-sample bursts @ 10 Hz)
        \___________________________________________     _______/
                                                    \   /
                                                     v v
                  +-----------------------------------------------------------------------+
                  |                      ESP32 / ESP32-S3 FIRMWARE                        |
                  |                                                                       |
                  |  Core 0: 250 Hz Acquisition & DSP (4000 us exact tick)                |
                  |   1. Scale 12-bit ADC -> mV: (adc - 2048) / 600.0                     |
                  |   2. Cascaded DF-II Biquads: 50 Hz Notch (Q=12) -> 0.5-40 Hz Bandpass |
                  |   3. SQA Gate (0-100): LO+/LO-, rail saturation, HF (>38Hz), LF (<0.6)|
                  |   4. Pan-Tompkins QRS Detector (5-18 Hz BP, diff^2, 120 ms MWI)       |
                  |   5. Linear R-to-R Resampler & Min-Max Normalization -> [0, 1]        |
                  |                                                                       |
                  |  Core 1 (S3): TinyML Inference & 3-Way Triage                         |
                  |   6. INT8 DNN Autoencoder (300->300->128->32->32->128->300, ~9 ms)     |
                  |      [Arduino test sketch uses an adaptive 150-pt normal template]    |
                  |   7. Reconstruction MAE vs tunable threshold theta -> 11 classes      |
                  |   8. 3-Way Statistical Triage: RETAIN / DEFER / SUPPRESS              |
                  +-----------------------------------+-----------------------------------+
                                                      |
                        BLE GATT Notifications (Service 6e400001-b5a3-f393-e0a9-e50e24dcca9e)
                        - 0x01: 250 Hz filtered ECG bursts (10 Hz, 25 samples/pkt)
                        - 0x02: Vital Telemetry summary (2 Hz, 32 bytes)
                        - 0x03: Per-beat Diagnostic + 150-pt Input/Recon overlay (316 bytes)
                                                      |
                                                      v
                                    Phone Web App (Chrome / Edge / Bluefy)
                             Live ECG Scope | Autoencoder Overlay | Alerts | PDF Export
```

### Repository Map

| Path | Purpose |
| :--- | :--- |
| [firmware/esp32s3_ecg_detector/](firmware/esp32s3_ecg_detector/platformio.ini) | Production PlatformIO dual-core FreeRTOS firmware for **ESP32-S3** using **NimBLE** and the **176 KB INT8 DNN autoencoder** |
| [esp32_test_sketch/CardioPatch_ESP32_Test/](esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino) | Zero-dependency **Arduino IDE** sketch for **ESP32 DevKit V1, ESP32-S3, or ESP32-C3** using built-in Bluedroid BLE and adaptive beat-template MAE |
| [web/](web/index.html) | Mobile-first Web Bluetooth companion PWA (`protocol.js`, `transport.js`, `ecg_synthesizer.js`, `app.js`, `charts.js`, `pdf_report.js`) |
| [testbench/](testbench/server.mjs) | Zero-dependency Node.js HTTP + RFC 6455 WebSocket server, hardware-free `/workbench` console, bit-matched JS detector (`esp32_detector_sim.mjs`), and `run_benchmarks.mjs` |
| [training/](training/train_icentia11k_espdl.py) | TinyML trainers ([`train_icentia11k_espdl.py`](training/train_icentia11k_espdl.py) + [`CardioPatch_Icentia11k_ESPDL_Colab.ipynb`](training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb) for streaming Icentia11k + Google Drive; [`train_ptbxl_espdl.py`](training/train_ptbxl_espdl.py) & [`train_ptbxl_int8.py`](training/train_ptbxl_int8.py) for PTB-XL) |
| [TINYML_TRAINING_GUIDE.md](TINYML_TRAINING_GUIDE.md) | Guide to training ESP32-S3 TinyML models on modern PhysioNet databases (`Icentia11k`, `PTB-XL`, `CinC 2017`, `BUT QDB`, plus `MIT-BIH DS2` zero-shot benchmarking) with causal 250 Hz DSP |
| [HARDWARE_BOM.md](HARDWARE_BOM.md) | ~$10–$18 hardware BOM, AD8232 3.3V wiring pinouts, electrode placement, and electrical safety warnings |

---

## 2. Firmware Variants Comparison

Choose the firmware that matches your board and toolchain:

| Feature | Track A: Arduino Test Sketch | Track B: PlatformIO ESP32-S3 Firmware |
| :--- | :--- | :--- |
| **Source File** | [`CardioPatch_ESP32_Test.ino`](esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino) | [`firmware/esp32s3_ecg_detector/`](firmware/esp32s3_ecg_detector/platformio.ini) |
| **Supported MCUs** | ESP32 DevKit V1, ESP32-S3, ESP32-C3 | ESP32-S3 (`esp32-s3-devkitc-1`, 16 MB Flash, OPI PSRAM) |
| **IDE / Toolchain** | Arduino IDE (zero extra libraries) | PlatformIO (`NimBLE-Arduino ^1.4.2`) |
| **BLE Advertising Name** | `CardioPatch` | `CardioPatch-S3` |
| **Task Scheduling** | Single-loop 250 Hz `micros()` scheduler | Dual-core FreeRTOS: Core 0 (`dsp_core0`, prio 5) + Core 1 (`tinyml_core1`, prio 4) via `xQueueSend` |
| **Anomaly Model** | Adaptive 150-point baseline template learned on first 6 clean beats (`gTheta = 0.085`) | Pre-trained **INT8 DNN Autoencoder** (`176,016` INT8 weights in `PROGMEM`, `activeTheta_ = 0.0517`) |
| **Phone BLE Injection (`0x05`/`0x06`)** | Supported (`simMode = 4`, 512-sample spinlock ring buffer) | Supported (`INPUT_BLE_INJECT`, 512-sample spinlock ring buffer) |
| **PC Serial Injection** | Built-in `s` (NSR), `p` (PVC), `t` (VTach), `r` (ADC) keys | `esp32s3_hil_serial` build env (`-DSIM_SERIAL_INPUT=1`, integer samples over USB Serial) |

---

## 3. Technical Deep Dive

### 3.1 Signal Acquisition & Cascaded IIR Conditioning (`dsp_pipeline.cpp`)
- **Sampling Cadence:** Exact `250 Hz` (`ECG_SAMPLE_PERIOD_US = 4000` µs) using `esp_timer_get_time()` + `vTaskDelay` / `taskYIELD()` on Core 0 (or `micros()` in the Arduino sketch).
- **ADC Scaling:** 12-bit unipolar SAR ADC (`0–4095` at `ADC_11db` attenuation) centered at mid-rail (`ADC_MID_RAIL = 2048.0`) with `ADC_LSB_PER_MV = 600.0` LSB/mV:
  $$V_{\text{raw}}(\text{mV}) = \frac{\text{ADC}_{12\text{bit}} - 2048}{600}$$
- **Direct Form II Transposed Biquads (`BiquadFilter`):**
  1. **50 Hz Mains Notch:** $f_0 = 50\text{ Hz}$, $Q = 12.0$ (suppresses 50 Hz power-line interference).
  2. **0.5 Hz High-Pass:** Butterworth $Q = 0.7071$ (removes respiratory baseline wander and DC offset).
  3. **40 Hz Low-Pass:** Butterworth $Q = 0.7071$ (attenuates high-frequency EMG and switching noise).
- Filtered samples are stored in a `1024`-sample (`ECG_RING_SIZE`, ~4.1 s) power-of-2 circular buffer (`filtRing_`).

### 3.2 Signal Quality Assessment (SQA) Gate
Before any beat is trusted for anomaly detection, `updateSqa()` computes an asymmetric-EMA energy profile and outputs a `0–100` quality score:
- **Hardware Lead-Off:** Monitors `PIN_LEAD_OFF_PLUS` (`LO+`) and `PIN_LEAD_OFF_MINUS` (`LO-`), or the simulated `leadOff` flag in BLE injection packet `0x06`. Sustained lead-off (`leadOffSamples_ > 40`) forces `SQA_LEAD_OFF` (`score = 0`).
- **Rail Saturation:** Flags samples near ADC rails (`adc <= 40 || adc >= 4055 || |notchedMv| > 2.4 mV`).
- **Out-of-Band Noise Ratios:** Compares high-frequency energy (`>38 Hz` HPF) and low-frequency drift (`<0.6 Hz` LPF) RMS against the `0.5–40 Hz` ECG RMS (`hfRatio > 0.45`, `lfRatio > 1.35`, `sigRms < 0.04`, or `sigRms > 0.85` penalize the score).
- **Gating Threshold:** `sqaScore < 58` sets `SQA_NOISY`; `extractSegment()` also marks `segmentCorrupted = true` on extreme per-beat spikes (`segMaxAbs > 2.35 mV` or `segMeanDiff > 0.28` below 145 BPM). Corrupted segments bypass autoencoder inference and are triaged as `TRIAGE_SUPPRESS` (`RHYTHM_ARTIFACT`).

### 3.3 Pan-Tompkins R-Peak Detection & R-to-R Resampling
- **QRS Conditioning:** `5–18 Hz` bandpass (`qrsHpf_`, `qrsLpf_`) $\rightarrow$ first derivative $\rightarrow$ squaring $\rightarrow$ `30`-sample (`120 ms`) Moving Window Integration (`mwi`).
- **Adaptive Thresholding:** Maintains signal and noise peak estimators (`spki_`, `npki_`) with `threshold = npki_ + 0.22 * (spki_ - npki_)` and a `60`-sample (`240 ms`) refractory period (`REFRACTORY_SAMPLES`).
- **R-Peak Refinement:** Once an MWI peak completes, scans up to `34` samples back in `filtRing_` for the exact filtered voltage maximum.
- **Fixed-Length Beat Normalization:** Valid R-to-R intervals (`50–625` samples, i.e., `24–300 BPM`) are linearly resampled to **`ECG_SEGMENT_LEN = 300`** points and min-max normalized to **`[0.0, 1.0]`** inside `RrSegmentMsg`, then sent via FreeRTOS queue `gSegmentQueue` (depth 4) from Core 0 to Core 1.

### 3.4 On-Device INT8 Quantized DNN Autoencoder (`autoencoder_int8.cpp`)
On the ESP32-S3 (`Core 1`), each clean 300-sample beat passes through a symmetric 6-layer dense autoencoder trained with Quantization-Aware Training (`training/train_int8_autoencoder.mjs`):
- **Topology:** `300 → 300 (ReLU) → 128 (ReLU) → 32 (ReLU) → 32 (ReLU) → 128 (ReLU) → 300 (Sigmoid)`
- **Memory Footprint:** **`176,016` INT8 weights** stored in `PROGMEM` (~**175.5 KB Flash**) + two static 300-float ping-pong scratch buffers (`bufA_`, `bufB_`, **2.4 KB SRAM**).
- **Inner Loop:** `denseInt8()` unrolls MACs by 4 for the Xtensa LX7 FPU/SIMD pipeline, applies per-layer dequantization `scale` + `float` bias, and evaluates ReLU or Sigmoid.
- **Anomaly Score:** Mean Absolute Error between normalized input $x$ and reconstruction $\hat{x}$:
  $$\text{MAE} = \frac{1}{300} \sum_{i=0}^{299} |x_i - \hat{x}_i|$$
  Beats with $\text{MAE} > \theta$ (`activeTheta_ = 0.0517` default, tunable from `0.015` to `0.140` live via BLE) are flagged as morphological anomalies.

### 3.5 Multi-Class Pathology Mapping & 3-Way Statistical Triage (`alarm_triage.cpp`)
Combining `MAE > θ`, median-of-5 heart rate (`hrBpm`), RR coefficient of variation (`rrCv`), prematurity (`rrMs < 0.80 * meanRr`), QRS width (`qrsWideCount >= 14`), ST elevation (`stMean - baseMean > 0.12`), and T-wave inversion, `AlarmTriageEngine` classifies each beat into one of **11 classes** (`NSR`, `PVC`, `BIGEMINY`, `AFIB`, `VTACH`, `BRADY`, `TACHY`, `APB`, `LBBB`, `ST_DEV`, `ARTIFACT`) and routes it to one of **4 triage states**:
- **`TRIAGE_NORMAL (0)`:** Normal sinus beat.
- **`TRIAGE_RETAIN (3)`:** Immediate critical alert (`VTACH`, `AFIB`, `BIGEMINY`, repeated `BRADY`, or ≥3 anomalies in last 6 beats with `MAE > 1.35θ`). Drives `PIN_STATUS_LED` `HIGH` and always sends BLE packets even in Low-Power mode.
- **`TRIAGE_DEFER (2)`:** Borderline/ectopic event (`≥2` recent anomalies or `MAE > 1.15θ`) queued in the mobile app's **Alerts** tab for user `Confirm` / `Ignore` review.
- **`TRIAGE_SUPPRESS (1)`:** Isolated borderline blip or SQA-rejected motion/lead-off artifact — suppressed from alarming.

---

## 4. BLE 5.0 Binary GATT Protocol Reference

Both firmwares and `web/js/protocol.js` implement the identical custom GATT service (MTU requested up to `512` bytes):

- **Service UUID:** `6e400001-b5a3-f393-e0a9-e50e24dcca9e`
- **`CHAR_ECG_UUID` (`NOTIFY`):** `6e400002-b5a3-f393-e0a9-e50e24dcca9e`
- **`CHAR_TEL_UUID` (`NOTIFY`):** `6e400003-b5a3-f393-e0a9-e50e24dcca9e`
- **`CHAR_DIAG_UUID` (`NOTIFY`):** `6e400004-b5a3-f393-e0a9-e50e24dcca9e`
- **`CHAR_CMD_UUID` (`WRITE | WRITE_NR`):** `6e400005-b5a3-f393-e0a9-e50e24dcca9e`

### Device → Phone Notifications (Little-Endian)

| Packet | Characteristic | Size | Rate | Payload Layout |
| :--- | :--- | :---: | :---: | :--- |
| **`0x01` ECG Burst** | `CHAR_ECG` | `6 + 2N` B (`56` B for `N=25`) | `10 Hz` (Live) / Retain-only (Low Power) | `[0]=0x01`, `[1]=count`, `[2..5]=u32 startSampleIdx`, `[6..]=i16[count]` filtered ECG in **µV** |
| **`0x02` Telemetry** | `CHAR_TEL` | `32` B | `2 Hz` | `[0]=0x02`, `[1]=sqaStatus`, `[2]=sqaScore`, `[3]=batteryPct`, `[4..5]=u16 hrBpm×10`, `[8..9]=u16 lastRrMs`, `[10..11]=u16 rmssdMs`, `[15]=powerMode`, `[16..17]=u16 inferLatUs`, `[18..19]=u16 mae×10000`, `[20..21]=u16 theta×10000`, `[22]=triageState`, `[23]=rhythmClass`, `[24..25]=u16 rPeakUv`, `[26..31]=u16 retain/defer/suppress` |
| **`0x03` Beat Diag** | `CHAR_DIAG` | `316` B | Per beat (Live) / Events + every 5th (Low Power) | `[0]=0x03`, `[1]=triage`, `[2]=rhythm`, `[3]=sqaScore`, `[4..5]=beatId`, `[6..7]=rrMs`, `[8..9]=mae×10000`, `[10..11]=theta×10000`, `[12..13]=latUs`, `[14..15]=hr×10`, `[16..165]=u8[150] input150`, `[166..315]=u8[150] recon150` |

### Phone → ESP32 Commands (`CHAR_CMD_UUID`)

| Opcode | Length | Payload Format | Effect on ESP32 |
| :---: | :---: | :--- | :--- |
| **`0x01`** | `2` B | `[0x01, mode]` (`1`=Live Stream, `0`=Event Burst Low Power) | Switches BLE streaming power mode |
| **`0x02`** | `3` B | `[0x02, u16_lo, u16_hi]` (`theta * 10000`) | Updates anomaly threshold $\theta$ live |
| **`0x04`** | `1` B | `[0x04]` | Resets Retain/Defer/Suppress triage counters |
| **`0x05`** | `2` B | `[0x05, source]` (`0`=Hardware ADC, `1`=Phone BLE Injection) | Switches ESP32 sample source, clears injection ring buffer, and resets DSP/template state |
| **`0x06`** | `3 + 2N` B | `[0x06, flags, count, u16_0_lo, u16_0_hi, ...]` (`flags & 1` = simulated `leadOff`, `count` $\le 25$) | Pushes 12-bit ADC samples (`0–4095`, `2048 = 0 mV`, `600 LSB/mV`) into the ESP32 512-sample BLE injection ring buffer |

> **MTU Auto-Fallback:** `web/js/transport.js` sends `25`-sample bursts (`53` bytes) by default and automatically drops to `8`-sample chunks (`19` bytes) if a phone/BLE stack rejects payloads above the 20-byte ATT minimum.

---

## 5. Step-by-Step Guide: Flash ESP32 & Test Detection With Phone-Injected Data

Follow these steps to flash an ESP32 and feed ECG waveforms into it **from your phone over BLE** — **no AD8232 sensor or electrodes required**.

### Prerequisites
- **Hardware:** Any supported ESP32 board (**ESP32 DevKit V1**, **ESP32-C3**, or **ESP32-S3**) + a **USB data cable** (not charge-only).
- **Computer:** Windows/macOS/Linux with **Node.js** (v18+ recommended) and either **Arduino IDE 2.x** (Track A) or **PlatformIO** (Track B).
- **Phone:**
  - **Android:** **Google Chrome** or **Microsoft Edge** (supports Web Bluetooth natively), with **Bluetooth** and **Location** enabled.
  - **iPhone / iPad:** Install **Bluefy – Web BLE Browser** from the App Store (Safari does not expose `navigator.bluetooth`).

---

### Step 1: Flash the Firmware to Your ESP32

Choose **Track A** (fastest, works on any ESP32) or **Track B** (ESP32-S3 with the INT8 DNN autoencoder).

#### Track A — Arduino IDE (ESP32 DevKit V1 / ESP32-S3 / ESP32-C3)
1. Install **Arduino IDE** and open **File → Preferences → Additional Boards Manager URLs**, then add:
   ```text
   https://espressif.github.io/arduino-esp32/package_esp32_index.json
   ```
2. Open **Tools → Board → Boards Manager**, search for **`esp32`** by Espressif Systems, and install it (no external libraries are needed).
3. Open [`esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino`](esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino).
4. Under **Tools**, select your board and COM port:
   - Standard ESP32: **ESP32 Dev Module**
   - ESP32-S3: **ESP32S3 Dev Module** *(set **USB CDC On Boot: Enabled** if connecting to the native USB-OTG/JTAG port)*
   - ESP32-C3: **ESP32C3 Dev Module**
5. Click **Upload**.
6. Open **Tools → Serial Monitor** at **`115200` baud** and press the ESP32 **EN / RST** button. You should see:
   ```text
   CardioPatch Ready. Advertising BLE as 'CardioPatch'.
   Serial commands: [r] Real AD8232  [s] Sim NSR  [p] Sim PVC  [t] Sim VTach
   ```

#### Track B — PlatformIO (ESP32-S3 + INT8 TinyML)
1. Ensure PlatformIO CLI (or the VS Code PlatformIO IDE extension) is installed.
2. Connect your ESP32-S3 via USB and upload **either** firmware environment:
   - **Option B1 — ESP-DL v3 1D-CNN Autoencoder (Recommended, PIE SIMD accelerated, `19.8 KB` PTB-XL model pre-installed in [`espdl_model_config.h`](firmware/esp32s3_ecg_detector/src/detector/espdl_model_config.h)):**
     ```powershell
     git clone --depth 1 https://github.com/espressif/esp-dl.git firmware/esp32s3_ecg_detector/components/esp-dl
     cd firmware/esp32s3_ecg_detector
     pio run -e esp32s3_espdl -t upload
     ```
   - **Option B2 — Direct C++ INT8 Dense Autoencoder (`model_weights.h`, zero extra components):**
     ```powershell
     cd firmware/esp32s3_ecg_detector
     pio run -e esp32s3_patch -t upload
     ```
   *(If your board uses a non-OPI 8 MB flash chip rather than 16 MB `qio_opi`, adjust `board_build.flash_size` / `board_build.arduino.memory_type` in [`platformio.ini`](firmware/esp32s3_ecg_detector/platformio.ini) to match your module.)*
3. Open the serial monitor at `115200` baud:
   ```powershell
   pio device monitor -b 115200
   ```
   You should see:
   ```text
   [CardioPatch-S3] Dual-Core ESP32-S3 ECG Detector Ready (BLE 5.0 + INT8 TinyML)
   ```

---

### Step 2: Open the Web App on Your Phone (Web Bluetooth Secure Context)

Web Bluetooth (`navigator.bluetooth`) requires a **Secure Context** — browsers allow it on **`https://...`** or **`http://localhost`**, and **block** it on plain `http://192.168.x.x:8080`. Pick **one** of these three ways to open the web app on your phone:

1. **Option 1 — USB Debugging + `adb reverse` (Android, easiest local setup):**
   - On your PC, start the local server:
     ```powershell
     node testbench/server.mjs
     ```
   - Connect your Android phone to the PC with USB Debugging enabled and run:
     ```powershell
     adb reverse tcp:8080 tcp:8080
     ```
   - On your phone's Chrome, open **`http://localhost:8080/`**. Because `localhost` is a Secure Context, Web Bluetooth works over plain HTTP!
2. **Option 2 — HTTPS Tunnel or Static HTTPS Hosting (Android & iOS Bluefy):**
   - **Tunnel:** Run `node testbench/server.mjs` and expose port `8080` over HTTPS (e.g., `cloudflared tunnel --url http://localhost:8080` or `ngrok http 8080`), then open the `https://...` URL on your phone.
   - **Static Hosting:** Deploy the self-contained [`web/`](web/index.html) folder to GitHub Pages, Netlify, or Cloudflare Pages (all files in `web/` have zero backend dependencies for BLE mode).
3. **Option 3 — LAN Flag (Android Chrome local Wi-Fi testing):**
   - Start `node testbench/server.mjs` (prints your PC's LAN IP, e.g., `http://192.168.1.50:8080/`).
   - On Android Chrome, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<YOUR_PC_LAN_IP>:8080`, set to **Enabled**, and relaunch Chrome.

---

### Step 3: Pair Your Phone to the ESP32 Over BLE

1. Ensure **Bluetooth** (and **Location** on Android) is turned on on your phone.
2. Unplug or leave any AD8232 disconnected (not needed for this test). Power the ESP32 via USB or LiPo battery.
3. In the CardioPatch web app on your phone, tap the **Device** tab (bottom-right sliders icon).
4. Under **Connection**, tap **`Pair BLE`**.
5. In the browser's Bluetooth device picker, select **`CardioPatch`** (Arduino sketch) or **`CardioPatch-S3`** (PlatformIO firmware) and tap **Pair**.
6. Verify the top status bar turns green and shows **`BLE`** (and your ESP32 Serial Monitor logs `[BLE] Connected` / BLE connected status).

---

### Step 4: Stream ECG Data From Your Phone & Verify On-Device Detection

Stay on the **Device** tab. Directly under **Connection**, locate the **Phone → ESP32 Test Data (BLE)** card (its status pill should now say `Hardware ADC` in amber).

#### A. Test with the Built-In 10-Rhythm Synthesizer
1. Ensure **`Synthesizer`** is selected and the dropdown is set to **`Normal Sinus (72 BPM)`**.
2. Tap **`Start Streaming → ESP32`**.
   - Your phone sends command `0x05` (switch to `BLE_INJ`) followed by `250 Hz` 12-bit ADC sample bursts (`0x06`) over BLE.
   - Your ESP32 Serial Monitor should immediately log `SRC=BLE_INJ` (and `HR=72 BPM`).
   - *Important for Track A (Arduino sketch):* Keep **`Normal Sinus`** running for **~6–8 seconds** so the sketch learns its clean 6-beat baseline template (`normTemplate`). (Track B's INT8 autoencoder already has pre-trained weights in Flash.)
3. Switch to the **Live** tab (bottom-left) to watch the ESP32-filtered ECG waveform, live Heart Rate (`~72 BPM`), HRV, R-R interval, Signal Quality (`~98%`), and the **Autoencoder** input vs. reconstruction overlay (`Normal` green pill, low MAE).
4. Return to the **Device** tab (while keeping streaming active!) and trigger test pathologies to verify on-device ESP32 detection:
   - **`VTach (174 BPM)`:**
     - **Expected on ESP32:** Pan-Tompkins tracks ~174 BPM, MAE spikes above $\theta$, `AlarmTriageEngine` classifies `VTach` + `TRIAGE_RETAIN`, and the ESP32's **on-board LED (`PIN_LED` / `PIN_STATUS_LED`) turns ON**.
     - **Expected on Phone:** Red **`Critical — Ventricular Tachycardia / VTach`** banner appears at the top, **Alerts** badge increments, and `Retain` counter increases on the **Alerts** tab.
   - **`PVC (76 BPM)` or `Bigeminy (82 BPM)`:**
     - **Expected:** Ectopic wide beats produce MAE spikes above $\theta$ on the Autoencoder overlay, firing **`Defer`** (PVC) or **`Retain`** (Bigeminy) events with **`Confirm` / `Ignore`** buttons on the **Alerts** tab.
   - **`AFib (108 BPM)` or `Bradycardia (42 BPM)`:**
     - **Expected:** Irregular R-R variance (`AFib`) or `<50 BPM` rate (`Brady`) triggers `RETAIN` alerts.
   - **`Motion Burst (3.5s)`** or **`50 Hz Hum`** buttons:
     - **Motion Burst:** SQA score drops below `58` (`Check Patch` amber banner), inference is gated off, and false alarms are routed to **`Suppress`** instead of `Retain`.
     - **50 Hz Hum:** The ESP32's `50 Hz` Q=12 notch filter strips the mains hum cleanly so `SQA` remains `Clean` and no false alarms fire.
   - **`Lead-Off` toggle:**
     - Sets bit `0` of packet `0x06` flags, driving the ESP32 into `SQA_LEAD_OFF` (`sqaScore = 0%`), displaying **`Lead Off`** and **`Electrode disconnected`** on the phone.
5. Tap **`Stop Streaming (Return to ADC)`** when done — the phone sends `0x05 0x00` and the ESP32 reverts to reading its physical ADC pin.

#### B. Test with Built-In Clinical PTB-XL Strips or Your Own 250 Hz CSV
1. On the **Device** tab inside **Phone → ESP32 Test Data (BLE)**, select **`CSV File`**.
2. Either pick one of the **5 pre-loaded unseen PTB-XL Fold 10 clinical strips** (`Normal Sinus ID 57`, `Myocardial Infarction ID 723`, `Conduction Disturbance ID 65`, `ST/T Change ID 167`, `Hypertrophy ID 1219` from [`web/samples/`](web/samples/ptbxl_fold10_norm_id57.csv)) and tap **`Load Clinical Strip`**, **or** tap **Choose custom 250 Hz CSV** for your own `.csv`/`.txt` file:
   - **Supported formats:** 1-column (`sample`) or 2-column (`time_or_index,value`), optional header/comment (`#`) lines, comma/semicolon/whitespace delimiters.
   - **Auto-detected units:** Values in `0..4095` with max `> 20` are sent directly as 12-bit ADC integers; smaller values (e.g., `-1.5` to `+2.0`) are treated as **mV** and scaled via `round(2048 + mv * 600)`.
3. Tap **`Start Streaming → ESP32`** — the phone loops your CSV continuously at `250 Hz` into the ESP32's detector pipeline.

---

### Step 5: Transitioning to Real Chest Electrodes (AD8232)

Once phone-injected testing passes, disconnect USB power, wire an **AD8232** at **3.3V only** per [HARDWARE_BOM.md](HARDWARE_BOM.md), power the ESP32 from a **3.7V LiPo battery**, pair over BLE (`Pair BLE`), and leave BLE injection stopped (`Hardware ADC` mode).

> **Electrical Safety Warning:** Never connect a USB cable or wall charger to the ESP32 while ECG electrodes are attached to a human body. Always run on an isolated LiPo battery when wearing physical electrodes. This is an educational/research prototype, not a cleared medical device.

---

## 6. Hardware-Free Test Bench, Benchmarks & Training

### Hardware-Free Workbench & Mobile Preview
Run the Node.js simulator server (zero `npm install` needed):
```powershell
node testbench/server.mjs
```
- **Workbench Console + Phone Preview:** `http://localhost:8080/workbench`
- **Standalone Mobile Web App:** `http://localhost:8080/`
- **JSON Status API:** `http://localhost:8080/api/status`

### Automated Validation & Parity Benchmarks
Runs the bit-matched JS detector (`testbench/esp32_detector_sim.mjs`) across all 10 cardiac rhythms, 50 Hz notch immunity, motion burst SQA suppression, lead-off detection, and C++ ↔ JSON weight parity:
```powershell
node testbench/run_benchmarks.mjs
```

### PC USB-Serial Hardware-in-the-Loop (ESP32-S3)
To inject 250 Hz newline-delimited 12-bit integers (`0–4095`) over USB Serial instead of phone BLE:
```powershell
cd firmware/esp32s3_ecg_detector
pio run -e esp32s3_hil_serial -t upload
```

### Trained ESP-DL v3 Clinical Benchmark Results (`w8a8` 1D-CNN)
The trained model installed in [`espdl_model_config.h`](firmware/esp32s3_ecg_detector/src/detector/espdl_model_config.h) (`CardioPatchConv1dAutoencoder`, `8,211` params, `20,320` bytes / `19.8 KB` `.espdl`, report at [`training/reports/training_report_espdl.json`](training/reports/training_report_espdl.json)) was trained on **PTB-XL Folds 1–8** (pure `NORM`), calibrated on **Fold 9** (`mu = 0.0100`, `sigma = 0.0026`, `theta = 0.0115`), and evaluated on unseen patients:

| Evaluation Set (Unseen Patients) | Scope | Key Measured Metrics (`w8a8` Quantized) |
| :--- | :--- | :--- |
| **PTB-XL Fold 10** (Overall) | `1,212` Normal / `1,299` Abnormal beats | `PR-AUC = 0.701`, `ROC-AUC = 0.637`, `Spec = 73.1%`, `Sens = 46.0%` at `θ = 0.0115` |
| **PTB-XL Fold 10** (`RHYTHM` / `MI` / `CD`) | Sub-group breakdown | `RHYTHM` flagged **`92.0%`** (`MAE 0.0320`), `MI` **`63.5%`** (`0.0171`), `CD` **`49.8%`** (`0.0191`) vs `NORM` (`0.0103`) |
| **MIT-BIH `DS2` (Zero-Shot Cross-Dataset)** | `32,166` Normal / `12,944` Abnormal beats across 22 unseen patients (`360→250 Hz`) | **`ROC-AUC = 0.7904`**, `Sensitivity = 99.0%` (`12,813 / 12,944`) at `θ = 0.0115` (tunable live via slider) |

### Retraining the INT8 Autoencoder Weights
- **ESP-DL v3 1D-CNN Autoencoder on Google Colab (PIE SIMD Accelerated, Recommended):**
  - **Icentia11k (250 Hz Chest Patch, Streaming + Google Drive Cache):** Open [`training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_Icentia11k_ESPDL_Colab.ipynb) — streams directly from PhysioNet without needing 250 GB disk and saves weights + cache to your Google Drive.
  - **PTB-XL (~1.7 GB):** Open [`training/CardioPatch_PTBXL_ESPDL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_PTBXL_ESPDL_Colab.ipynb) (already pre-trained and installed in the repo).
  - Deploy updated `.espdl` exports: replace [`firmware/esp32s3_ecg_detector/src/detector/espdl_model_config.h`](firmware/esp32s3_ecg_detector/src/detector/espdl_model_config.h), clone `espressif/esp-dl` into `firmware/esp32s3_ecg_detector/components/esp-dl`, and flash:
  ```powershell
  cd firmware/esp32s3_ecg_detector
  pio run -e esp32s3_espdl -t upload
  ```
- **Direct C++ INT8 Dense Autoencoder on Google Colab (No Extra ESP-IDF Components):**
  - Open [`training/CardioPatch_PTBXL_Colab.ipynb`](https://colab.research.google.com/github/coffeemachine-git/miniproject/blob/main/training/CardioPatch_PTBXL_Colab.ipynb) directly in Google Colab, or run locally:
  ```powershell
  python training/train_ptbxl_int8.py --ptbxl-dir path/to/ptbxl --out-dir artifacts_ptbxl --eval-mitbih --export-csv-dir artifacts_ptbxl/phone_test_csvs
  ```
- **Synthetic Pre-training (zero dependencies, regenerates both `testbench/model_weights.json` and `firmware/esp32s3_ecg_detector/src/detector/model_weights.h`):**
  ```powershell
  node training/train_int8_autoencoder.mjs
  ```
- **MIT-BIH Arrhythmia Database + TensorFlow QAT Export (`.tflite` + C array):**
  ```powershell
  python training/train_mitbih_tflite.py
  ```
- **Full Clinical Training & Runtime Guide:** See [TINYML_TRAINING_GUIDE.md](TINYML_TRAINING_GUIDE.md) for modern PhysioNet dataset selection (`Icentia11k`, `PTB-XL`, `Chapman-Shaoxing`, `CinC 2017`, `MIT-BIH DS2` benchmarking), why the patch uses `250 Hz`, ESP-DL vs. TFLite Micro (`esp-nn`), patient-disjoint splitting, causal 250 Hz DSP alignment, and Phone BLE CSV validation.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Pair BLE` says Web Bluetooth is unsupported or missing | Opened via plain `http://<LAN-IP>:8080` or iOS Safari | Use `adb reverse tcp:8080 tcp:8080` + `http://localhost:8080/`, HTTPS hosting/tunnel, or **Bluefy** on iOS |
| `CardioPatch` / `CardioPatch-S3` not found in scan | Location off on Android, or already paired to another tab/phone | Enable Android Location permission, close other BLE connections, press **EN/RST** on the ESP32 |
| No Serial output on ESP32-S3 | Native USB CDC disabled | Ensure `-DARDUINO_USB_CDC_ON_BOOT=1` (PlatformIO) or **USB CDC On Boot: Enabled** (Arduino IDE) |
| Arduino sketch flags `NSR` as `PVC` at start of streaming | Learned template before clean NSR arrived | Stream `Normal Sinus` for ~6–8s right after tapping `Start Streaming`, or stop/start to reset `templateBeats` |
| Phone browser drops BLE bursts on older Android BLE stack | 20-byte default ATT MTU | `transport.js` automatically falls back from `25`-sample (`53` B) to `8`-sample (`19` B) chunks on write error |
